#include "strata/core/native_head.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <hip/hip_runtime_api.h>
#include <climits>
#include <cstring>
#include <exception>

namespace strata::core {

NativeHead::~NativeHead() { unload(); }

void NativeHead::unload() {
    if (scratch_) (void) hipFree(scratch_);
    if (weights_) {
        kernels::native_q8_0_packed_unregister(weights_);
        if (split_) (void) hipFree(split_);
        (void) hipFree(weights_);
    }
    split_ = nullptr;
    split_copy_ = nullptr;
    scratch_ = weights_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
}

bool NativeHead::prepare(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, Prepared& out, std::string& err) {
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const auto* tensor = model.find("output.weight", &at);
        if (!tensor || !kernels::native_mmvq_supported(tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != static_cast<uint64_t>(n_in) || tensor->shape[1] != static_cast<uint64_t>(n_out)) {
            err = "native head: expected a supported output.weight with the canonical head dimensions";
            return false;
        }
        const auto bytes = kernels::native_mmvq_weight_bytes(tensor->type, n_in, n_out);
        if (!model.in_bounds(*tensor, at) || strata::tensor_payload_bytes(*tensor) != bytes) {
            err = "native head: truncated or inconsistent output.weight payload";
            return false;
        }
        const auto* raw = model.shard(at).tensor_data(*tensor);
        platform::advise_willneed(raw, bytes);
        Prepared result{std::vector<uint8_t>(raw, raw + bytes), {}, static_cast<int>(n_in),
                        static_cast<int>(n_out), static_cast<int>(tensor->type)};
        if (result.type == 8 && kernels::native_q8_0_packed_eligible(n_in, n_out)) {
            result.split.resize(bytes);
            kernels::native_q8_0_pack_host(raw, result.split.data(), n_in, n_out);
        }
        out = std::move(result);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::upload(const Prepared& image, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    auto status = hipMalloc(&weights_, image.rows.size());
    if (status == hipSuccess) status = hipMalloc(&scratch_, kernels::native_q8_1_bytes(image.n_in, 1));
    if (status == hipSuccess) status = hipMemcpy(weights_, image.rows.data(), image.rows.size(), hipMemcpyHostToDevice);
    if (status != hipSuccess) {
        unload();
        err = std::string("native head upload: ") + hipGetErrorString(status);
        return false;
    }
    bytes_ = image.rows.size();
    n_in_ = image.n_in;
    n_out_ = image.n_out;
    type_ = image.type;
    if (!image.split.empty()) {
        status = hipMalloc(&split_, image.split.size());
        if (status == hipSuccess) status = hipMemcpy(split_, image.split.data(), image.split.size(), hipMemcpyHostToDevice);
        if (status == hipSuccess) {
            kernels::native_q8_0_packed_register(weights_, split_, n_in_, n_out_);
            split_copy_ = static_cast<const int8_t*>(split_);
        } else {
            (void) hipGetLastError();
            if (split_) (void) hipFree(split_);
            split_ = nullptr;
        }
    }
    return true;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    Prepared prepared;
    return prepare(shards, n_in, n_out, prepared, err) && upload(prepared, err);
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const auto status = hipPeekAtLastError();
    if (status != hipSuccess) {
        err = std::string("native head launch: ") + hipGetErrorString(status);
        return false;
    }
    return true;
}

NativeEmbed::~NativeEmbed() { if (host_) (void) host_->unpin(); }

bool NativeEmbed::prepare(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, Prepared& out, std::string& err) {
    if (n_embd <= 0 || n_vocab <= 0 || n_embd > INT_MAX || n_vocab > INT_MAX || n_embd % 256) {
        err = "native embedding requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const auto* tensor = model.find("token_embd.weight", &at);
        if (!tensor || tensor->shape.size() != 2 || tensor->shape[0] != static_cast<uint64_t>(n_embd) ||
            tensor->shape[1] != static_cast<uint64_t>(n_vocab) || !kernels::embed_type_supported(tensor->type)) {
            err = "native embedding: unsupported token_embd.weight type or dimensions";
            return false;
        }
        const size_t row = kernels::iq_row_bytes(tensor->type, n_embd);
        const uint64_t bytes = row * static_cast<uint64_t>(n_vocab);
        if (!model.in_bounds(*tensor, at) || strata::tensor_payload_bytes(*tensor) != bytes) {
            err = "native embedding: truncated or inconsistent payload";
            return false;
        }
        const auto* raw = model.shard(at).tensor_data(*tensor);
        platform::advise_willneed(raw, bytes);
        auto storage = std::make_unique<PinnedArena>(bytes, false);
        if (!storage->valid()) { err = storage->note(); return false; }
        std::memcpy(storage->data(), raw, bytes);
        out = {std::move(storage), row, bytes, n_embd, static_cast<int>(tensor->type)};
        return true;
    } catch (const std::exception& error) {
        err = std::string("native embedding: ") + error.what();
        return false;
    }
}

bool NativeEmbed::bind(Prepared& table, std::string& err) {
    if (host_ || !table.data) { err = "invalid native embedding binding"; return false; }
    if (!table.data->pin()) { err = table.data->note(); return false; }
    void* device = nullptr;
    const auto status = hipHostGetDevicePointer(&device, table.data->data(), 0);
    if (status != hipSuccess) {
        (void) table.data->unpin();
        err = std::string("native embedding alias: ") + hipGetErrorString(status);
        return false;
    }
    host_ = table.data.get();
    dev_ = device;
    row_ = table.row;
    bytes_ = table.bytes;
    n_embd_ = table.n_embd;
    type_ = table.type;
    return true;
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (host_) { err = "native embedding is already loaded"; return false; }
    return prepare(shards, n_embd, n_vocab, owned_, err) && bind(owned_, err);
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    kernels::iq_dequant_f32(type_, static_cast<const uint8_t*>(dev_) + token * row_, n_embd_, out, stream);
}

}  // namespace strata::core

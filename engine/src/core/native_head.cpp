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
        kernels::native_q8_0_sm60_release(weights_);
        (void) hipFree(weights_);
    }
    split_copy_ = nullptr;
    scratch_ = weights_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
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
        void* weights = nullptr;
        void* scratch = nullptr;
        auto status = hipMalloc(&weights, bytes);
        if (status == hipSuccess) status = hipMalloc(&scratch, kernels::native_q8_1_bytes(n_in, 1));
        if (status == hipSuccess) status = hipMemcpy(weights, raw, bytes, hipMemcpyHostToDevice);
        if (status != hipSuccess) {
            if (scratch) (void) hipFree(scratch);
            if (weights) (void) hipFree(weights);
            err = std::string("native head upload: ") + hipGetErrorString(status);
            return false;
        }
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = n_in;
        n_out_ = n_out;
        type_ = tensor->type;
        // gfx906 also uses this lossless split-Q8 layout. Its historical sm60
        // name does not make it a CUDA-only representation.
        if (type_ == 8 && kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head"))
            kernels::native_q8_0_packed_lookup(weights_, &split_copy_, nullptr, nullptr, nullptr);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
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

NativeEmbed::~NativeEmbed() { if (host_) (void) hipHostFree(host_); }

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (host_) { err = "native embedding is already loaded"; return false; }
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
        void* host = nullptr;
        void* device = nullptr;
        auto status = hipHostMalloc(&host, bytes, hipHostMallocMapped);
        if (status == hipSuccess) status = hipHostGetDevicePointer(&device, host, 0);
        if (status != hipSuccess) {
            if (host) (void) hipHostFree(host);
            err = std::string("native embedding allocation: ") + hipGetErrorString(status);
            return false;
        }
        std::memcpy(host, raw, bytes);
        host_ = host;
        dev_ = device;
        row_ = row;
        bytes_ = bytes;
        n_embd_ = n_embd;
        type_ = tensor->type;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native embedding: ") + error.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    kernels::iq_dequant_f32(type_, static_cast<const uint8_t*>(dev_) + token * row_, n_embd_, out, stream);
}

}  // namespace strata::core

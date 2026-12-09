#include "dflash2.hpp"

#include "strata/core/native_head.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace strata::runtime {

namespace {
std::vector<int32_t> read_vocab(const std::string& path, int64_t vocab_size) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(int32_t) || bytes > vocab_size * int64_t(sizeof(int32_t)))
        throw std::runtime_error("invalid DFlash2 vocabulary file size: " + path);
    std::vector<int32_t> ids(static_cast<size_t>(bytes) / sizeof(int32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(ids.data()), bytes) ||
        std::any_of(ids.begin(), ids.end(), [=](int32_t id) { return id < 0 || id >= vocab_size; }))
        throw std::runtime_error("invalid DFlash2 vocabulary: " + path);
    return ids;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::unique_ptr<core::DeviceArena> subset_q4_head(const core::NativeHead& head, int64_t cols,
                                                  const std::vector<int32_t>& vocab) {
    constexpr auto q4 = static_cast<int>(quant::Type::Q4_0);
    const auto src_stride = head.row_bytes(), dst_stride = quant::row_bytes(q4, cols);
    if (!dst_stride || !src_stride) throw std::runtime_error("invalid DFlash2 head layout");
    auto result = std::make_unique<core::DeviceArena>(vocab.size()*dst_stride);
    constexpr size_t batch = 4096;
    core::DeviceArena ids(batch*sizeof(int32_t));
    core::DeviceArena rows(batch*src_stride);
    std::vector<uint8_t> src(batch*src_stride), dst(batch*dst_stride);
    std::vector<float> row(cols);
    const auto type = static_cast<quant::Type>(head.type());
    for (size_t begin = 0; begin < vocab.size(); begin += batch) {
        const auto count = std::min(batch, vocab.size()-begin);
        check(cudaMemcpy(ids.base(), vocab.data()+begin, count*sizeof(int32_t), cudaMemcpyHostToDevice), "upload DFlash2 vocabulary");
        auto* out = static_cast<uint8_t*>(result->base()) + begin*dst_stride;
        if (head.type() == q4) {
            kernels::gather_rows(static_cast<const uint8_t*>(head.weights()), src_stride,
                                 static_cast<const int32_t*>(ids.base()), count, out, nullptr);
            check(cudaDeviceSynchronize(), "gather DFlash2 head");
            continue;
        }
        kernels::gather_rows(static_cast<const uint8_t*>(head.weights()), src_stride,
                             static_cast<const int32_t*>(ids.base()), count, static_cast<uint8_t*>(rows.base()), nullptr);
        check(cudaMemcpy(src.data(), rows.base(), count*src_stride, cudaMemcpyDeviceToHost), "read DFlash2 head rows");
        for (size_t i = 0; i < count; ++i) {
            if (!quant::dequant_row(type, src.data()+i*src_stride, row.data(), cols))
                throw std::runtime_error("unsupported target head format for the DFlash2 Q4_0 head");
            quant::quantize_q4_0_ref(row.data(), dst.data()+i*dst_stride, cols);
        }
        check(cudaMemcpy(out, dst.data(), count*dst_stride, cudaMemcpyHostToDevice), "upload DFlash2 Q4_0 head");
    }
    return result;
}
}  // namespace

Dflash2Decoder::Dflash2Decoder(const std::string& pack, const std::string& vocab_path,
                               const model::qwen4::ModelView& model, bool block_input)
    : block_input_(block_input) {
    std::string err;
    draft_.disable_recovery_log();
    if (!draft_.load(pack, 0, err)) throw std::runtime_error(err);
    const auto& g = model.geometry;
    const auto style = block_input ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    const auto& requested = draft_.tap_layers();
    layers_ = core::tap_plan::stage_layers(requested, style, 0, g.n_layers, g.n_layers);
    if (layers_.empty() || layers_.size() != requested.size() || draft_.n_embd() != g.n_embd)
        throw std::runtime_error("DFlash2 target taps do not match the loaded model");
    const auto* embed = &model.embed;
    const auto vocab = vocab_path.empty() ? std::vector<int32_t>{} : read_vocab(vocab_path, g.n_vocab);
    if (!vocab.empty()) {
        subset_head_ = subset_q4_head(model.head, g.n_embd, vocab);
        std::fprintf(stderr, "DFlash2: %zu-token Q4_0 draft head\n", vocab.size());
    }
    diagnostics::TraceOperators trace(model.trace_operators, "draft-bind");
    diagnostics::operator_dispatch("dflash2 taps=%zu style=%s input=f32 draft-weights=planar-q4/q8 activations=int8/f32-scale accum=i32/f32 attention=gfx906-fdot2/f32 head-type=%d vocabulary=%s context=epoch-tagged-ring window<=8 graph=joined-two-stream confidence=unchanged",
                                   layers_.size(), block_input ? "block-input" : "output",
                                   subset_head_ ? static_cast<int>(quant::Type::Q4_0) : model.head.type(),
                                   subset_head_ ? "subset-q4_0" : "full");
    if (!draft_.bind_raw([embed](const int32_t* ids, int n, float* out, cudaStream_t stream) {
            embed->gather_dev(ids, n, out, stream);
        }, subset_head_ ? subset_head_->base() : model.head.weights(),
        subset_head_ ? static_cast<int>(quant::Type::Q4_0) : model.head.type(), g.n_vocab, vocab, err))
        throw std::runtime_error(err);
}

void Dflash2Decoder::prepare(int max_width) {
    const auto max_drafts = max_width - 1;
    draft_.set_max_drafts(max_drafts);
    if (prepared_width_ != max_width) {
        std::string err;
        if (!draft_.prepare(draft_.landing(), err)) throw std::runtime_error(err);
        prepared_width_ = max_width;
    }
}

void Dflash2Decoder::clear_context() {
    draft_.reset();
    context_first_ = context_end_ = 0;
}

void Dflash2Decoder::note_context(int64_t first, int64_t rows) {
    if (first != context_end_) context_first_ = first;
    context_end_ = first + rows;
}

std::vector<uint8_t> Dflash2Decoder::save_context(int64_t end) {
    std::vector<uint8_t> image;
    std::string err;
    if (has_context(end) && !draft_.save_context_image(image, context_first_, end, err)) throw std::runtime_error(err);
    return image;
}

void Dflash2Decoder::load_context(std::span<const uint8_t> image, int64_t end) {
    if (image.empty()) { clear_context(); return; }
    std::string err;
    if (!draft_.restore_context_image(image, end, context_first_, err)) throw std::runtime_error(err);
    context_end_ = end;
}

void Dflash2Decoder::context(const float* taps, int64_t rows, int64_t first) {
    std::string err;
    if (!draft_.context(taps, rows, first, err)) throw std::runtime_error(err);
    note_context(first, rows);
}

int Dflash2Decoder::propose(int32_t* rows, int cap, int count, int64_t first, double confidence) {
    std::string err;
    if (cap <= 1) return 1;
    std::array<float, core::Dflash2Drafter::kDrafts> probabilities;
    std::array<int32_t, core::Dflash2Drafter::kDrafts> drafts;
    if (!draft_.draft(draft_.landing(), count, first, rows[0], drafts.data(), probabilities.data(), err))
        throw std::runtime_error(err);
    note_context(first, count);
    std::copy_n(drafts.begin(), cap-1, rows+1);
    spec::WindowRuleIn rule;
    rule.draft_on = rule.df2_active = true;
    rule.start = rule.cap = cap;
    rule.draft_conf = confidence;
    rule.dprob = probabilities.data();
    return spec::choose_window(rule);
}

}  // namespace strata::runtime

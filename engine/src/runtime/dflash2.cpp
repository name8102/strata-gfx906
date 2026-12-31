#include "dflash2.hpp"

#include "strata/core/native_head.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/dflash2_layout.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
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

std::vector<uint8_t> subset_q4_head(const core::NativeHead::Prepared& head, const std::vector<int32_t>& vocab) {
    constexpr auto q4 = static_cast<int>(quant::Type::Q4_0);
    const auto src_stride = head.rows.size() / head.n_out;
    const auto dst_stride = quant::row_bytes(q4, head.n_in);
    if (!dst_stride || !src_stride) throw std::runtime_error("invalid DFlash2 head layout");
    const bool tiled = head.n_in == kernels::df2_head_dim;
    std::vector<uint8_t> result((tiled ? kernels::df2_head_rows(vocab.size()) : vocab.size()) * dst_stride);
    std::vector<uint8_t> packed(dst_stride);
    std::vector<float> row(head.n_in);
    const auto type = static_cast<quant::Type>(head.type);
    for (size_t i = 0; i < vocab.size(); ++i) {
        const auto* src = head.rows.data() + vocab[i] * src_stride;
        if (head.type != q4) {
            if (!quant::dequant_row(type, src, row.data(), head.n_in))
                throw std::runtime_error("unsupported target head format for the DFlash2 Q4_0 head");
            quant::quantize_q4_0_ref(row.data(), packed.data(), head.n_in);
            src = packed.data();
        }
        if (tiled) kernels::df2_head_pack_row(result.data(), vocab.size(), i, src);
        else std::memcpy(result.data() + i * dst_stride, src, dst_stride);
    }
    return result;
}
}  // namespace

Dflash2Decoder::Dflash2Decoder(const std::string& pack, const std::string& vocab_path,
                               const model::qwen4::ModelView& model, bool block_input,
                               const core::NativeHead::Prepared& target_head, Prepared& prepared)
    : block_input_(block_input) {
    std::string err;
    draft_.disable_recovery_log();
    if (!draft_.load(pack, 0, err, &prepared.draft)) throw std::runtime_error(err);
    const auto& g = model.geometry;
    const auto style = block_input ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    const auto& requested = draft_.tap_layers();
    layers_ = core::tap_plan::stage_layers(requested, style, 0, g.n_layers, g.n_layers);
    if (layers_.empty() || layers_.size() != requested.size() || draft_.n_embd() != g.n_embd)
        throw std::runtime_error("DFlash2 target taps do not match the loaded model");
    const auto* embed = &model.embed;
    if (!vocab_path.empty() && prepared.subset_head.empty()) {
        prepared.vocab = read_vocab(vocab_path, g.n_vocab);
        prepared.subset_head = subset_q4_head(target_head, prepared.vocab);
    }
    const auto& vocab = prepared.vocab;
    if (!vocab.empty()) {
        subset_head_ = std::make_unique<core::DeviceArena>(prepared.subset_head.size());
        check(cudaMemcpy(subset_head_->base(), prepared.subset_head.data(), prepared.subset_head.size(), cudaMemcpyHostToDevice),
              "upload DFlash2 Q4_0 head");
        std::fprintf(stderr, "DFlash2: %zu-token Q4_0 draft head\n", vocab.size());
    }
    const bool tiled = subset_head_ && g.n_embd == kernels::df2_head_dim;
    diagnostics::TraceOperators trace(model.trace_operators, "draft-bind");
    diagnostics::operator_dispatch("dflash2 taps=%zu style=%s input=f32 draft-weights=planar-q4/q8 activations=int8/f32-scale accum=i32/f32 attention=gfx906-fdot2/f32 head-type=%d vocabulary=%s context=epoch-tagged-ring window<=8 graph=joined-two-stream confidence=unchanged",
                                   layers_.size(), block_input ? "block-input" : "output",
                                   subset_head_ ? static_cast<int>(quant::Type::Q4_0) : model.head.type(),
                                   tiled ? "wave64-q4_0" : subset_head_ ? "subset-q4_0" : "full");
    if (!draft_.bind_raw([embed](const int32_t* ids, int n, float* out, cudaStream_t stream) {
            embed->gather_dev(ids, n, out, stream);
        }, subset_head_ ? subset_head_->base() : model.head.weights(),
        subset_head_ ? static_cast<int>(quant::Type::Q4_0) : model.head.type(), g.n_vocab, vocab, err, tiled))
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
    save_context(end, image);
    return image;
}

void Dflash2Decoder::save_context(int64_t end, std::vector<uint8_t>& image) {
    if (!has_context(end)) { image.clear(); return; }
    std::string err;
    if (!draft_.save_context_image(image, context_first_, end, err)) throw std::runtime_error(err);
}

void Dflash2Decoder::load_context(std::span<const uint8_t> image, int64_t end) {
    if (image.empty()) { clear_context(); return; }
    std::string err;
    if (!draft_.restore_context_image(image, end, context_first_, err)) throw std::runtime_error(err);
    context_end_ = end;
}

void Dflash2Decoder::save_lane_context(int64_t end, LaneContext& image) {
    if (!has_context(end)) { image.clear(); return; }
    std::string err;
    if (!draft_.save_lane_context(image, context_first_, end, err)) throw std::runtime_error(err);
}

void Dflash2Decoder::load_lane_context(const LaneContext& image, int64_t end) {
    if (image.empty()) { clear_context(); return; }
    std::string err;
    if (!draft_.restore_lane_context(image, end, context_first_, err)) throw std::runtime_error(err);
    context_end_ = end;
}

void Dflash2Decoder::context(const float* taps, int64_t rows, int64_t first) {
    std::string err;
    if (!draft_.context(taps, rows, first, err)) throw std::runtime_error(err);
    note_context(first, rows);
}

int Dflash2Decoder::propose(int32_t* rows, int cap, int count, int64_t first, spec::DraftWindow& policy,
                             std::optional<double> confidence, const float* taps) {
    std::string err;
    if (cap <= 1) return 1;
    if (taps != draft_.landing())
        check(cudaMemcpy(draft_.landing(), taps, count*layers_.size()*draft_.n_embd()*sizeof(float), cudaMemcpyDeviceToDevice),
              "stage draft input for active request");
    auto& probabilities = policy.probabilities;
    static_assert(core::Dflash2Drafter::kDrafts == spec::DraftWindow::max_drafts);
    std::array<int32_t, core::Dflash2Drafter::kDrafts> drafts;
    if (!draft_.draft(draft_.landing(), count, first, rows[0], drafts.data(), probabilities.data(), err))
        throw std::runtime_error(err);
    note_context(first, count);
    std::copy_n(drafts.begin(), cap-1, rows+1);
    if (!confidence) return policy.choose(cap);
    spec::WindowRuleIn rule;
    rule.draft_on = rule.df2_active = true;
    rule.start = rule.cap = cap;
    rule.draft_conf = *confidence;
    rule.dprob = probabilities.data();
    return spec::choose_window(rule);
}

}  // namespace strata::runtime

#include "dflash2.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace strata::runtime {

Dflash2Decoder::Dflash2Decoder(const std::string& pack, const model::qwen4::ModelView& model, bool block_input)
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
    if (!draft_.bind_raw([embed](const int32_t* ids, int n, float* out, cudaStream_t stream) {
            embed->gather_dev(ids, n, out, stream);
        }, model.head.weights(), model.head.type(), g.n_vocab, {}, err)) throw std::runtime_error(err);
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

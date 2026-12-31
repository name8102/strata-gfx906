#pragma once

#include "strata/core/device.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/native_head.hpp"
#include "strata/model/qwen4/taps.hpp"
#include "strata/spec/draft_window.hpp"

#include <memory>
#include <optional>

namespace strata::model::qwen4 { struct ModelView; }

namespace strata::runtime {

class Dflash2Decoder {
public:
    struct Prepared {
        core::Dflash2Drafter::Prepared draft;
        std::vector<int32_t> vocab;
        std::vector<uint8_t> subset_head;
    };
    Dflash2Decoder(const std::string& pack, const std::string& vocab_path, const model::qwen4::ModelView& model,
                   bool block_input, const core::NativeHead::Prepared& target_head, Prepared& prepared);

    void prepare(int max_width);
    void clear_context();
    void load_context(std::span<const uint8_t> image, int64_t end);
    std::vector<uint8_t> save_context(int64_t end);
    void save_context(int64_t end, std::vector<uint8_t>& image);
    using LaneContext = core::Dflash2Drafter::LaneContext;
    void save_lane_context(int64_t end, LaneContext& image);
    void load_lane_context(const LaneContext& image, int64_t end);
    size_t context_image_limit() const { return draft_.context_image_limit(); }
    bool has_context(int64_t end) const { return end > 0 && context_end_ == end; }
    int64_t context_end() const { return context_end_; }
    model::qwen4::TargetTaps taps(float* buffer) const { return {layers_, buffer, block_input_}; }
    model::qwen4::TargetTaps window_taps() const { return taps(draft_.landing()); }
    void context(const float* taps, int64_t rows, int64_t first);
    int propose(int32_t* rows, int cap, int count, int64_t first, spec::DraftWindow& policy,
                std::optional<double> confidence, const float* taps);
    // Leave room for the most recent prompt token, which is run as a Window.
    static constexpr int prefill_rows = core::Dflash2Drafter::kRing2048 - 1;

private:
    std::unique_ptr<core::DeviceArena> subset_head_;
    core::Dflash2Drafter draft_;
    std::vector<int> layers_;
    bool block_input_;
    void note_context(int64_t first, int64_t rows);
    int prepared_width_ = 0;
    int64_t context_first_ = 0, context_end_ = 0;
};

}  // namespace strata::runtime

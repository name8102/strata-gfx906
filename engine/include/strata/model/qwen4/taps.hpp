#pragma once

#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <span>

namespace strata::model::qwen4 {

// Tap slots follow the drafter pack order; layer IDs are already mapped to
// the target stage (the next layer for block-input taps).
struct TargetTaps {
    std::span<const int> layers;
    float* rows = nullptr;
    bool block_input = true;

    void capture(int layer, bool input, const float* source, int64_t width, int hc, int count, void* stream) const {
        if (input != block_input || !rows || count <= 0) return;
        const auto slot = std::find(layers.begin(), layers.end(), layer);
        if (slot == layers.end()) return;
        kernels::df2_tap_rows(source, rows + (slot-layers.begin())*width, layers.size()*width, width, hc, count, stream);
    }
};

}  // namespace strata::model::qwen4

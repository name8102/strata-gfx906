#pragma once

#include "strata/core/geometry.hpp"

namespace strata::core { class WeightTable; }
namespace strata::model::qwen4 {

struct HeadWeights {
    const float* norm;
    const uint16_t* down;
    const uint16_t* up;
};

HeadWeights bind_head(const core::WeightTable& weights);
uint64_t prefill_head_scratch_bytes(const core::ModelGeometry& geometry);
void prefill_head_mix(const HeadWeights& weights, const core::ModelGeometry& geometry, const float* residual,
                      void* scratch, float* mixed, float* inject, void* stream);
void window_head_mix(const HeadWeights& weights, const core::ModelGeometry& geometry, const float* residual,
                     float* scratch, float* low, float* scales, float* mixed, int width, void* stream);

}  // namespace strata::model::qwen4

#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/model/qwen4/weights.hpp"
#include "strata/state/resident_sequence.hpp"

namespace strata::model::qwen4 {

// One row of the target Window. The executor owns all of these spans and
// uploads positions once per window. No field aliases committed state.
struct WindowRow {
    float *residual, *mixed, *norm_scratch, *low, *scales, *inject, *output;
    float *wide_a, *wide_b, *wide_c, *value_a, *value_b, *gate, *beta;
    float *index_k, *index_q, *scores, *shared, *parts;
    uint8_t *activation, *shared_activation, *expert_scratch;
    int32_t *steps, *positions, *keep, *selected, *ids, *plan;
    float *route_weights, *attn_scratch;
    int64_t selection_capacity;
};

struct WindowExperts {
    const int32_t* slots;
    const uint8_t* cache_base;
    const unsigned long long* slot_offsets;
    int gu_type;
    int down_type;
};

void window_gdn(const LayerWeights& weights, const core::ModelGeometry& geometry, float* recurrence, float* convolution,
                WindowRow& row, void* stream);
void window_qsa(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t context,
                const state::ResidentQsa& state, const kernels::RopeScaling& rope, WindowRow& row, void* stream);
void window_moe(const LayerWeights& weights, const core::ModelGeometry& geometry, const WindowExperts& experts,
                WindowRow& row, void* stream);
void window_ple(const kernels::PleWeights& weights, const core::ModelGeometry& geometry,
                const float* embedding, float* history, WindowRow& row, void* stream);

}  // namespace strata::model::qwen4

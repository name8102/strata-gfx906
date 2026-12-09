#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/model/qwen4/weights.hpp"
#include "strata/ops/moe.hpp"
#include "strata/state/resident_sequence.hpp"

namespace strata::model::qwen4 {

inline constexpr int kWindowWidth = 8;

// Compact token-major spans. The executor rebinds GDN replay inputs by layer.
struct WindowRows {
    float *residual, *mixed, *norm_scratch, *low, *scales, *inject, *output;
    float *wide_a, *wide_b, *wide_c, *value_a, *value_b, *gate, *beta;
    float *index_k, *index_q, *scores, *shared, *parts;
    uint8_t *activation, *shared_activation, *expert_scratch;
    int32_t *steps, *q_positions, *k_positions, *index_positions, *keep, *selected, *ids, *plan, *topk_scratch;
    float *route_weights, *attn_scratch;
    int64_t selection_capacity;
    int width = 1;
};

void window_gdn(const LayerWeights& weights, const core::ModelGeometry& geometry, float* recurrence, float* convolution,
                WindowRows& rows, bool self_commit, void* stream);
void window_gdn_commit(const LayerWeights& weights, const core::ModelGeometry& geometry, float* recurrence,
                       float* convolution, WindowRows& rows, void* stream);
void window_qsa(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t context,
                const state::ResidentQsa& state, const kernels::RopeScaling& rope, WindowRows& rows,
                bool long_select, void* stream);
void window_router_scores(const LayerWeights& weights, const core::ModelGeometry& geometry,
                          WindowRows& rows, void* stream);
void window_moe(const LayerWeights& weights, const core::ModelGeometry& geometry, const ops::ExpertWeights& layout,
                ops::ExpertBatch batch, WindowRows& rows, void* stream);
void window_ple(const kernels::PleWeights& weights, const core::ModelGeometry& geometry,
                const float* embedding, float* history, float* snapshots, WindowRows& rows, void* stream);
const float* window_index_norm(const LayerWeights& weights);

}  // namespace strata::model::qwen4

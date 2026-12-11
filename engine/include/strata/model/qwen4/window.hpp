#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/model/qwen4/weights.hpp"
#include "strata/ops/moe.hpp"
#include "strata/state/resident_sequence.hpp"

#include <span>

namespace strata::model::qwen4 {

inline constexpr int kWindowWidth = 8;
struct ModelView;

// Compact token-major spans; pitches are logical widths, never workspace capacity.
// Projection activations are Q8_1; residual, HC intermediates, index keys/queries,
// Q/K/V and GDN gate/beta are FP32. Selected IDs are meaningful only up to
// steps[t][kStepWidth]; KV bytes beyond the committed prefix are not state.
// The executor rebinds GDN replay inputs by layer.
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

// Verify retains only recurrence inputs, raw index keys and post-row PLE history.
// The executor owns these buffers through commit (including a zero-prefix reject).
// Each GDN/QSA layer reserves kWindowWidth compact rows, independent of live width.
// GDN state is FP32 [state-row][value-head][state-column]; convolution history is
// FP32 [channel][3]. PLE snapshots are FP32 [token][hc-channel][9], oldest first.
// Replay needs the pre-window state, live steps/positions, layer weights, raw QKV,
// convolved QKV, gate/beta and raw index keys. Padding and rejected KV are excluded.
struct WindowReplay {
    float *qkv, *convolved, *gate, *beta, *index_keys, *ple_snapshots;
    int32_t *positions, *ple_keep;

    WindowRows gdn_rows(WindowRows rows, int64_t layer, const core::ModelGeometry& geometry) const;
    // Only the four layer-strided GDN inputs are packed. Keep this lane's
    // raw index keys, PLE snapshots and accepted-prefix controls.
    void bind_gdn_slice(const WindowReplay& packed, int first, int count, const core::ModelGeometry& geometry);
};

void window_logits(const ModelView& model, WindowRows& rows, ops::F32Output logits, void* stream);

void window_commit(const ModelView& model, state::ResidentSequence& sequence,
                   const WindowReplay& replay, WindowRows rows, void* stream);

// Consecutive row ranges in the packed projections. Only self-committing
// singletons pass a device keep pointer; verification never updates state.
struct WindowGdnLane {
    float *recurrence, *convolution;
    const int32_t* keep;
    int width;
};
void window_gdn(const LayerWeights& weights, const core::ModelGeometry& geometry, WindowRows& rows,
                std::span<const WindowGdnLane> lanes, void* stream);
void window_gdn_commit(const LayerWeights& weights, const core::ModelGeometry& geometry, float* recurrence,
                       float* convolution, WindowRows& rows, void* stream);
void window_qsa(const LayerWeights& weights, const core::ModelGeometry& geometry, int64_t context,
                const state::ResidentQsa& state, const kernels::RopeScaling& rope, WindowRows& rows,
                int64_t score_rows, void* stream);
void window_router_scores(const LayerWeights& weights, const core::ModelGeometry& geometry,
                          WindowRows& rows, void* stream);
void window_moe(const LayerWeights& weights, const core::ModelGeometry& geometry, const ops::ExpertWeights& layout,
                ops::ExpertBatch batch, WindowRows& rows, void* stream);
void window_ple(const kernels::PleWeights& weights, const core::ModelGeometry& geometry,
                const float* embedding, float* history, float* snapshots, WindowRows& rows, void* stream);

}  // namespace strata::model::qwen4

#pragma once

#include "strata/core/layer.hpp"
#include "strata/state/sequence.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// Bindings still shared with the composed layer helpers. A checkpoint reads only SequenceState.
struct SessionState : SequenceState {
    MoEBuffers moe;
    void* moe_arena = nullptr;
    BlockBuffers block;
    void* block_arena = nullptr;
    int64_t k = 10;
    int32_t ple_token = -1;
    PleRun ple;
};

/// Bytes for a whole session at `max_cells` of context.  Every layer's state is sized at once, because P2.T10
/// requires ZERO token-path allocations - a `cudaMalloc` that happened on the first token of a longer sequence
/// would satisfy every test here and fail that one.
///
/// [layer_lo, layer_hi) carves only that range's per-layer state (a split stage runs a slice of the model);
/// the default full range is byte-identical to the old whole-model carve.  Pure arithmetic - safe to call for
/// a candidate range before anything is allocated, which is how the layer-split search prices a placement.
uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo = 0,
                       int64_t layer_hi = -1);
/// Carves `base` (DEVICE memory) into `s`.  Returns the bytes used.  Same range convention as `session_bytes`.
uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo = 0, int64_t layer_hi = -1);
/// Before the memory `session_init` carved is freed: forgets what points into it from outside the session (the
/// rope kernels' registered angle table, #280), so a later session never rotates by freed memory.
void session_release(SessionState& s);
/// Zeroes every layer's state - the residual to `R_init`, everything else to zero, so a fresh sequence starts
/// from the reference's own `zeros()`.
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream);

}  // namespace strata::core

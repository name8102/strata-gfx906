#pragma once

#include <cstdint>

namespace strata::core {

struct QsaState;

// Only the state needed to continue at a committed prefix. Scratch and the
// currently staged token do not belong in a checkpoint.
struct SequenceState {
    int64_t max_cells = 0;
    float* gdn_state = nullptr;  // FP32 recurrence followed by convolution history per GDN layer
    QsaState* qsa_states = nullptr;
    void* qsa_state_arena = nullptr;

    int64_t layer_lo = 0, layer_hi = 0;
    int64_t qsa_ord0 = 0, qsa_alloc = 0;
    int64_t gdn_ord0 = 0, gdn_alloc = 0;
    int qsa_primary() const { return (int) qsa_ord0; }

    int32_t ple_prev[2] = {-1, -1};  // last two committed tokens, oldest first
    float* ple_hist = nullptr;       // normalized convolution rows, row-fastest
};

}  // namespace strata::core

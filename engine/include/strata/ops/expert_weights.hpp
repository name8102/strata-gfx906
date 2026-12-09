#pragma once

#include "strata/ops/matrix.hpp"

namespace strata::ops {

// One blob: compact GGUF Gate[ff, embedding], Up[ff, embedding], then
// Down[embedding, ff]. Gate and Up use the same block format in this pack.
struct ExpertWeights {
    int gu_type = -1, d_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t tail_off = 0; // NVFP4's optional per-matrix scales.
    bool decode_window = false; // Backend launch argument, set on the Window copy.
};

struct BoundExpertWeights {
    ExpertWeights layout;
    bool tiled_i8;
};

}  // namespace strata::ops

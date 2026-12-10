#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// Workstation Prefill attention on paged INT8 K/V for GQA8 with 256 dimensions.
/// `steps` gives the number of valid IDs per query. No attention scratch is required.
void qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels

#pragma once

namespace strata::kernels::detail {

// ggml SCALE includes its +0 bias. Preserve the operation, including signed zero.
__device__ __forceinline__ float scale_zero_bias(float x, float scale) {
    return __fmaf_rn(scale, x, 0.0f);
}

__device__ __forceinline__ float gr_post_weight(float inject, float scale) {
    const float sigmoid = 1.0f / (1.0f + expf(-scale_zero_bias(inject, scale)));
    return scale_zero_bias(sigmoid, 2.0f);
}

}  // namespace strata::kernels::detail

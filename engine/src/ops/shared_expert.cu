#include "strata/ops/moe.hpp"
#include "strata/ops/projection.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace strata::ops {
namespace {
constexpr int THREADS = 128;

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

__global__ void sigmoid_scale_rows_vec4_kernel(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

void launch_sigmoid_scale_rows(float* out, const float* g, int n_embd, int n_tok, hipStream_t cs) {
    if ((n_embd & 3) == 0 && ((uintptr_t) out & 15u) == 0) {
        const int n4 = n_embd >> 2;
        sigmoid_scale_rows_vec4_kernel<<<dim3((unsigned) ((n4 + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(out), g, n4);
    } else {
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, n_embd);
    }
}

}  // namespace

void project_shared_expert(F32Rows input, Q8Rows quantized, const SharedExpertWeights& w,
                           const SharedExpertScratch& s, F32Output output, void* stream) {
    assert(s.hidden.rows == input.rows && s.hidden.columns == w.down.columns);
    assert(s.hidden.row_bytes == activation_row_bytes(ActivationFormat::q8_1, s.hidden.columns));
    project(quantized, w.gate, s.gate, stream);
    project(quantized, w.up, s.up, stream);
    constexpr int64_t tile = kernels::kWindowMaxT;
    for (int64_t first = 0; first < s.hidden.rows; first += tile)
        kernels::native_swiglu_quantize_q8_1(s.gate.data+first*s.gate.stride, s.up.data+first*s.up.stride,
                                           s.hidden.data+first*s.hidden.row_bytes, s.hidden.columns,
                                           std::min(tile, s.hidden.rows-first), stream);
    project(Q8Rows{s.hidden.data, s.hidden.rows, s.hidden.columns, s.hidden.row_bytes}, w.down, output, stream);
    project(input, w.scale, s.scale, stream);
}

void apply_shared_expert_gate(F32Output output, const float* gate_logits, void* stream) {
    assert(output.stride == output.columns);
    launch_sigmoid_scale_rows(output.data, gate_logits, output.columns, output.rows, static_cast<hipStream_t>(stream));
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("shared expert: ") + hipGetErrorString(status));
}

}  // namespace strata::ops

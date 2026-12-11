#include "strata/ops/projection.hpp"

#include "strata/backend/hip/rocblas_gemm.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cassert>

namespace strata::ops {
namespace {

template<class Input, class Weight, class Output>
void check_projection([[maybe_unused]] Input x, [[maybe_unused]] Weight w, [[maybe_unused]] Output y) {
    assert(x.data && w.data && y.data);
    assert(x.rows == y.rows && w.rows == y.columns && x.columns == w.columns);
    assert(y.stride >= y.columns);
    if constexpr (std::is_same_v<Weight, QuantWeightRows>) {
        assert(w.row_bytes > 0 && w.row_bytes == quant::row_bytes(w.ggml_type, w.columns));
        assert(w.layout == WeightLayout::gguf_rows || w.ggml_type == 8);
    } else {
        assert(w.stride == w.columns);
    }
}

void describe_weight(QuantWeightRows w, int64_t t, size_t pitch, const char* input, const char* output) {
    diagnostics::operator_dispatch("projection XW^T T=%lld N=%lld K=%lld weight_type=%d weight_layout=%s gguf_row_bytes=%zu x=%s x_pitch_bytes=%zu y=%s",
        (long long) t, (long long) w.rows, (long long) w.columns, w.ggml_type,
        w.layout == WeightLayout::q8_split ? "q8-split" : w.layout == WeightLayout::gguf_with_q8_split ? "gguf+q8-split" : "gguf-rows",
        w.row_bytes, input, pitch, output);
}

}  // namespace

void project(Q8Rows x, QuantWeightRows w, F32Output y, void* stream) {
    check_projection(x, w, y);
    assert(x.row_bytes == activation_row_bytes(ActivationFormat::q8_1, x.columns));
    assert(y.stride == y.columns);
    describe_weight(w, x.rows, x.row_bytes, "q8_1", "f32");
    const auto* split = w.layout == WeightLayout::q8_split ? w.data : w.split_copy;
    assert((w.layout == WeightLayout::gguf_with_q8_split) == (w.split_copy != nullptr));
    kernels::bound_mmvq(w.ggml_type, w.data, split, x.data, y.data, w.columns, w.rows, x.rows, stream);
}

void project(F32Rows x, BF16Rows w, F32Output y, void* stream) {
    check_projection(x, w, y);
    assert(x.stride >= x.columns);
    diagnostics::operator_dispatch("projection implementation=bf16-mmvf T=%lld N=%lld K=%lld x=f32 weight=bf16 acc=f32 y=f32 ldx=%lld ldw=%lld ldy=%lld",
        (long long) x.rows, (long long) w.rows, (long long) w.columns, (long long) x.stride, (long long) w.stride, (long long) y.stride);
    // Larger packed Windows share the expert pass but may exceed a projection's
    // compiled row tile. Preserve the existing per-row weight reduction.
    constexpr int64_t tile = kernels::kWindowMaxT;
    for (int64_t first = 0; first < x.rows; first += tile)
        kernels::bf16_gemv_fp32_mmvf_multi(x.data+first*x.stride, x.stride, w.data, y.data+first*y.stride,
                                          y.stride, w.columns, w.rows, std::min(tile, x.rows-first), stream);
}

void quantize_for_projection(F32Rows x, Q8Output y, void* stream) {
    assert(x.data && y.data && x.rows == y.rows && x.columns == y.columns && x.stride == x.columns);
    assert(y.row_bytes == activation_row_bytes(ActivationFormat::q8_1, y.columns));
    constexpr int64_t tile = kernels::kWindowMaxT;
    for (int64_t first = 0; first < x.rows; first += tile)
        kernels::native_quantize_q8_1(x.data+first*x.columns, y.data+first*y.row_bytes,
                                      x.columns, std::min(tile, x.rows-first), stream);
}

void Projection::project(F16Rows x, QuantWeightRows w, F16Output y) {
    project(x, w, y, half_output_accumulator_);
}

void Projection::project(F16Rows x, QuantWeightRows w, F16Output y, Accumulator accumulator) {
    check_projection(x, w, y);
    assert(x.stride == x.columns);
    describe_weight(w, x.rows, x.stride * sizeof(uint16_t), "f16", "f16");
    native_f16_out(x.data, w.ggml_type, w.data, y.data, y.rows, y.columns, x.columns, y.stride, accumulator);
}

void Projection::project(F16Rows x, QuantWeightRows w, F32Output y) {
    check_projection(x, w, y);
    assert(x.stride == x.columns);
    describe_weight(w, x.rows, x.stride * sizeof(uint16_t), "f16", "f32");
    native(x.data, w.ggml_type, w.data, y.data, y.rows, y.columns, x.columns, y.stride);
}

void Projection::project(F16Rows x, BF16Rows w, F32Output y, FloatProjection result) {
    check_projection(x, w, y);
    assert(x.stride == x.columns);
    bf16(x.data, w.data, y.data, y.rows, y.columns, x.columns, y.stride, 0, 0, true,
         result == FloatProjection::fp32_product);
}

void Projection::project(BF16Rows x, BF16Rows w, F32Output y, FloatProjection result) {
    check_projection(x, w, y);
    assert(x.stride == x.columns);
    bf16(x.data, w.data, y.data, y.rows, y.columns, x.columns, y.stride, 0, 0, false,
         result == FloatProjection::fp32_product);
}

void Projection::trace_layer(int64_t layer) { backend::hip::set_gemm_layer(rocblas_state_, layer); }

}  // namespace strata::ops

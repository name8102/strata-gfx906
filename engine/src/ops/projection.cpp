#include "strata/prefill/gemm.hpp"

#include "strata/backend/hip/rocblas_gemm.hpp"
#include "strata/quant/types.hpp"

#include <cassert>

namespace strata::prefill {
namespace {

template<class Input, class Weight, class Output>
void check_projection([[maybe_unused]] Input x, [[maybe_unused]] Weight w, [[maybe_unused]] Output y) {
    assert(x.data && w.data && y.data);
    assert(x.rows == y.rows && w.rows == y.columns && x.columns == w.columns);
    assert(x.stride == x.columns && y.stride >= y.columns);
    if constexpr (std::is_same_v<Weight, ops::GgufRows>)
        assert(w.row_bytes > 0 && w.row_bytes == quant::row_bytes(w.ggml_type, w.columns));
    else
        assert(w.stride == w.columns);
}

}  // namespace

void Gemm::project(ops::F16Rows x, ops::GgufRows w, ops::F16Output y) {
    check_projection(x, w, y);
    native_f16_out(x.data, w.ggml_type, w.data, y.data, y.rows, y.columns, x.columns, y.stride);
}

void Gemm::project(ops::F16Rows x, ops::GgufRows w, ops::F32Output y) {
    check_projection(x, w, y);
    native(x.data, w.ggml_type, w.data, y.data, y.rows, y.columns, x.columns, y.stride);
}

void Gemm::project(ops::F16Rows x, ops::BF16Rows w, ops::F32Output y, ops::FloatProjection result) {
    check_projection(x, w, y);
    bf16(x.data, w.data, y.data, y.rows, y.columns, x.columns, y.stride, 0, 0, true,
         result == ops::FloatProjection::fp32_product);
}

void Gemm::project(ops::BF16Rows x, ops::BF16Rows w, ops::F32Output y, ops::FloatProjection result) {
    check_projection(x, w, y);
    bf16(x.data, w.data, y.data, y.rows, y.columns, x.columns, y.stride, 0, 0, false,
         result == ops::FloatProjection::fp32_product);
}

void Gemm::trace_layer(int64_t layer) { backend::hip::set_gemm_layer(rocblas_state_, layer); }

}  // namespace strata::prefill

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::ops {

enum class FloatFormat { f16, bf16, f32 };

template<FloatFormat format, bool writable = false>
struct MatrixView {
    using Scalar = std::conditional_t<format == FloatFormat::f32, float, uint16_t>;
    using Element = std::conditional_t<writable, Scalar, const Scalar>;

    Element* data;
    int64_t rows;
    int64_t columns;
    int64_t stride;  // In elements of this view's format, not of any aliased view.
};

using F16Rows = MatrixView<FloatFormat::f16>;
using BF16Rows = MatrixView<FloatFormat::bf16>;
using F32Rows = MatrixView<FloatFormat::f32>;
using F16Output = MatrixView<FloatFormat::f16, true>;
using F32Output = MatrixView<FloatFormat::f32, true>;

enum class WeightLayout { gguf_rows, q8_split, gguf_with_q8_split };

// The format defines the logical GGUF block width, codes and scales. Split
// Q8_0 stores the same codes and FP16 scales in two contiguous planes; its
// logical row size is not a physical row pitch. gguf_with_q8_split means
// data points to the GGUF rows and the loader bound a separate split copy.
struct QuantWeightRows {
    const void* data;
    int ggml_type;
    int64_t rows;
    int64_t columns;
    size_t row_bytes;
    WeightLayout layout = WeightLayout::gguf_rows;
    const void* split_copy = nullptr; // Only for gguf_with_q8_split.
};

enum class Accumulator { f16, f32 };
enum class FloatProjection { allow_half_intermediate, fp32_product };

// Borrow FP32 storage for an in-place FP16 result. The caller widens it before
// reading the FP32 view again. Compact FP16 scratch uses an F16Output directly.
inline F16Output half_in_float_rows(F32Output output) {
    return {reinterpret_cast<uint16_t*>(output.data), output.rows, output.columns, 2 * output.stride};
}

}  // namespace strata::ops

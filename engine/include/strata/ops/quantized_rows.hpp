#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::ops {

// These images all group 32 channels. The scale storage and the integer
// encoding differ, even for the two 36-byte images.
enum class ActivationFormat { q8_1, i8, h15 };
inline constexpr int kActivationBlock = 32;

// Q8_1 stores FP16 scale and FP16 scaled sum before the signed codes.
struct alignas(4) Q8_1Block { uint16_t scale, sum; int8_t codes[kActivationBlock]; };
struct I8Block { float scale; int8_t codes[kActivationBlock]; };
// H15 represents a signed value as 254*hi + lo with an FP32 scale.
struct H15Block { float d; int8_t hi[kActivationBlock], lo[kActivationBlock]; };
static_assert(sizeof(Q8_1Block) == 36 && sizeof(I8Block) == 36 && sizeof(H15Block) == 68);

constexpr size_t activation_row_bytes(ActivationFormat format, int64_t columns) {
    return columns > 0 && columns % kActivationBlock == 0
        ? size_t(columns / kActivationBlock) * (format == ActivationFormat::h15 ? sizeof(H15Block) : sizeof(Q8_1Block))
        : 0;
}

template<ActivationFormat format, bool writable = false>
struct QuantizedRows {
    using Byte = std::conditional_t<writable, uint8_t, const uint8_t>;
    Byte* data;
    int64_t rows, columns;
    size_t row_bytes;

    static QuantizedRows compact(Byte* data, int64_t rows, int64_t columns) {
        return {data, rows, columns, activation_row_bytes(format, columns)};
    }
};

using Q8Rows = QuantizedRows<ActivationFormat::q8_1>;
using Q8Output = QuantizedRows<ActivationFormat::q8_1, true>;
using I8Rows = QuantizedRows<ActivationFormat::i8>;

}  // namespace strata::ops

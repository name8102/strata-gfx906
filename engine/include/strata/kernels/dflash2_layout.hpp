#pragma once

#include <cstdint>
#include <cstring>

namespace strata::kernels {

// Qwen4 subset head: each 64-row tile has 64 Q4_0 blocks per row.
// A wave reads one block from every row. Pad only the final tile.
constexpr int df2_head_dim = 2048;
constexpr int df2_head_rows(int n) { return (n + 63) / 64 * 64; }

inline void df2_head_pack_row(uint8_t* dst, int n, int row, const uint8_t* q4) {
    auto* scales = dst + df2_head_rows(n) * 1024;
    for (int b = 0; b < 64; ++b) {
        const int i = (row / 64 * 64 + b) * 64 + row % 64;
        std::memcpy(dst + 16 * i, q4 + 18 * b + 2, 16);
        std::memcpy(scales + 2 * i, q4 + 18 * b, 2);
    }
}

// A group of eight rows, then 512-value tiles, then row and block.
template<bool Q4>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline void df2_tile_block(const uint8_t* blocks, uint8_t* codes, uint8_t* scales, int n_in, int64_t block) {
    constexpr int code_bytes = Q4 ? 16 : 32;
    const int nb = n_in / 32;
    const auto row = block / nb;
    const int col = block % nb;
    const auto tiled = (row / 8) * 8 * nb + (col / 16) * 128 + (row % 8) * 16 + col % 16;
    const auto* src = blocks + block * (code_bytes + 2);
    auto* dst = codes + tiled * code_bytes;
    scales[2 * tiled] = src[0];
    scales[2 * tiled + 1] = src[1];
    if constexpr (Q4) {
        for (int i = 0; i < 8; ++i) {
            const int j = (i / 4) * 8 + i % 4;
            dst[i] = (src[2 + j] & 15u) | (src[6 + j] << 4);
            dst[8 + i] = (src[2 + j] >> 4) | (src[6 + j] & 0xf0u);
        }
    } else {
        for (int i = 0; i < code_bytes; ++i) dst[i] = src[2 + i];
    }
}

}  // namespace strata::kernels

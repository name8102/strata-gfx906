#pragma once

#include <cstdint>

namespace strata::kernels {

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

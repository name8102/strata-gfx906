#include "strata/model/qwen4/input.hpp"

#include "strata/kernels/mrope.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <stdexcept>

namespace strata::model::qwen4 {
namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(std::string("Qwen4 input upload: ") + hipGetErrorString(status));
}
}

void overlay_embeddings(float* rows, int64_t first, int64_t count, int64_t hidden,
                        std::span<const ImageInput> images, void* stream) {
    for (const auto& image : images) {
        const auto lo = std::max<int64_t>(first, image.grid.start);
        const auto hi = std::min(first + count, image.grid.end());
        if (lo < hi)
            check(hipMemcpyAsync(rows+(lo-first)*hidden, image.embeddings.data()+(lo-image.grid.start)*hidden,
                                 (hi-lo)*hidden*sizeof(float), hipMemcpyHostToDevice, static_cast<hipStream_t>(stream)));
    }
}

ImagePositions::ImagePositions(int64_t capacity) : positions_(capacity*3), table_(capacity*3*sizeof(int32_t)) {}

const int32_t* ImagePositions::upload(std::span<const ImageGrid> grids, void* compute) {
    int64_t cell = 0;
    int32_t pos = 0;
    const auto put = [&](int32_t t, int32_t h, int32_t w) {
        positions_[cell*3] = t;
        positions_[cell*3+1] = h;
        positions_[cell*3+2] = w;
        ++cell;
    };
    for (const auto& grid : grids) {
        while (cell < grid.start) { put(pos, pos, pos); ++pos; }
        for (int32_t y = 0; y < grid.height; ++y)
            for (int32_t x = 0; x < grid.width; ++x) put(pos, pos+y, pos+x);
        pos += std::max(grid.width, grid.height);
    }
    while (cell < static_cast<int64_t>(positions_.size()/3)) { put(pos, pos, pos); ++pos; }
    const auto stream = static_cast<hipStream_t>(compute);
    check(hipMemcpyAsync(table_.base(), positions_.data(), positions_.size()*sizeof(int32_t), hipMemcpyHostToDevice, stream));
    check(hipStreamSynchronize(stream));
    return static_cast<const int32_t*>(table_.base());
}

RotaryBinding::RotaryBinding(const int32_t* table) : previous_(kernels::mrope_table()) { kernels::mrope_table_set(table); }
RotaryBinding::~RotaryBinding() { kernels::mrope_table_set(previous_); }

} // namespace strata::model::qwen4

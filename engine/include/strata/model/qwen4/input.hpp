#pragma once

#include "strata/core/device.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace strata::model::qwen4 {

inline constexpr int32_t image_pad = 248056; // qwen4exp.ple.image_token_id

struct ImageGrid {
    int32_t start;
    int32_t width;
    int32_t height;
    uint64_t key;
    int64_t end() const { return start + int64_t(width)*height; }
};

struct ImageInput {
    ImageGrid grid;
    std::vector<float> embeddings;
};

// Vision rows retain their image-pad token IDs for PLE and causal indexing.
// Only the input embedding gather substitutes the projected FP32 rows.
void overlay_embeddings(float* device_rows, int64_t first, int64_t count, int64_t hidden,
                        std::span<const ImageInput> images, void* stream);

// The address is stable for the lifetime of the Window graphs. A text-only
// request uses the null-table kernels, including after a vision request.
class ImagePositions {
public:
    explicit ImagePositions(int64_t capacity);
    const int32_t* upload(std::span<const ImageGrid> grids, void* stream);

private:
    std::vector<int32_t> positions_;
    core::DeviceArena table_;
};

class RotaryBinding {
public:
    explicit RotaryBinding(const int32_t* table);
    ~RotaryBinding();
    RotaryBinding(const RotaryBinding&) = delete;
    RotaryBinding& operator=(const RotaryBinding&) = delete;

private:
    const int32_t* previous_;
};

} // namespace strata::model::qwen4

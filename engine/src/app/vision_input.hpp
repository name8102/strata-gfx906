#pragma once

#include "strata/model/qwen4/input.hpp"

#include <string>

namespace strata::app {

// Read the existing concatenated strata-vision SV E1 records. The reader
// runs outside this process and emits one post-projection tensor per image.
std::vector<model::qwen4::ImageInput> read_vision_input(const std::string& path, std::span<const int32_t> tokens,
        int64_t hidden, std::span<const uint64_t> content_keys = {});

} // namespace strata::app

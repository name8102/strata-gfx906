#include "vision_input.hpp"

#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>

namespace strata::app {

std::vector<model::qwen4::ImageInput> read_vision_input(const std::string& path, std::span<const int32_t> tokens,
                                                       int64_t hidden, std::span<const uint64_t> content_keys) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open image embeddings");
    std::vector<model::qwen4::ImageInput> images;
    size_t pos = 0;
    while (pos < tokens.size()) {
        if (tokens[pos] != model::qwen4::image_pad) { ++pos; continue; }
        std::array<int32_t, 5> hdr;
        if (!file.read(reinterpret_cast<char*>(hdr.data()), sizeof(hdr)))
            throw std::invalid_argument("missing or short image embedding header");
        const auto [magic, count, width, height, columns] = hdr;
        if (magic != 0x31455653 || width < 1 || height < 1 || count < 1 || int64_t(width)*height != count ||
            columns != hidden || static_cast<size_t>(count) >= tokens.size()-pos ||
            !std::all_of(tokens.begin()+pos, tokens.begin()+pos+count, [](int32_t id) { return id == model::qwen4::image_pad; }))
            throw std::invalid_argument("image embedding grid does not match Qwen4 input tokens");
        auto& image = images.emplace_back();
        image.embeddings.resize(static_cast<size_t>(count)*hidden);
        const auto bytes = image.embeddings.size()*sizeof(float);
        if (!file.read(reinterpret_cast<char*>(image.embeddings.data()), bytes))
            throw std::invalid_argument("short image embeddings");
        // Include projections, grid dimensions and the optional normalized
        // image content key; equal placeholder IDs alone are not a match.
        auto key = core::session_hash64(hdr.data(), sizeof(hdr), 0);
        if (images.size() <= content_keys.size())
            key = core::session_hash64(&content_keys[images.size()-1], sizeof(uint64_t), key);
        key = core::session_hash64(image.embeddings.data(), bytes, key);
        image.grid = {static_cast<int32_t>(pos), width, height, key};
        pos += count;
    }
    if (images.empty() || (!content_keys.empty() && content_keys.size() != images.size()) || file.peek() != EOF || file.bad())
        throw std::invalid_argument("image embedding file does not match the prompt");
    return images;
}

} // namespace strata::app

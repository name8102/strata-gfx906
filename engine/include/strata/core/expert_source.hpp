#pragma once

#include "strata/core/pinned.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// Immutable CPU backing for startup residency and Prefill loan refill. Physical
// expert formats and offsets belong to ExpertLayout, not to this loader.
class ArenaExpertSource {
public:
    ArenaExpertSource() = default;
    ~ArenaExpertSource() = default;
    ArenaExpertSource(const ArenaExpertSource&) = delete;
    ArenaExpertSource& operator=(const ArenaExpertSource&) = delete;
    bool open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads, std::string& error);
    bool pin(std::string& error);
    bool unpin(std::string& error);
    void set_gguf(const std::string& path) { gguf_ = path; }
    const uint8_t* blob_at(int64_t layer, int64_t expert) const;
    const std::vector<std::pair<std::string, std::string>>& model_inputs() const { return inputs_; }

private:
    std::unique_ptr<PinnedArena> arena_;
    std::string gguf_;
    int64_t layers_ = 0, experts_ = 0;
    std::vector<std::pair<std::string, std::string>> inputs_;
};

}  // namespace strata::core

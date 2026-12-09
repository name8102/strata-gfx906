#pragma once

#include <cstdint>
#include <string>

namespace strata::core {

// Anonymous host backing registered once for DMA. The owner must drain all
// readers before destruction; no device alias is needed for expert weights.
class PinnedArena {
public:
    explicit PinnedArena(uint64_t bytes);
    ~PinnedArena();
    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;
    bool valid() const { return base_ != nullptr; }
    uint8_t* data() const { return static_cast<uint8_t*>(base_); }
    uint64_t capacity() const { return capacity_; }
    const std::string& note() const { return note_; }
private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0;
    std::string note_;
};

}  // namespace strata::core

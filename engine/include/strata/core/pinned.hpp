#pragma once

#include <cstdint>
#include <string>

namespace strata::core {

// Anonymous host backing. The owner must drain DMA readers before unpinning.
class PinnedArena {
public:
    explicit PinnedArena(uint64_t bytes, bool pin_now = true);
    ~PinnedArena();
    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;
    bool valid() const { return base_ != nullptr; }
    bool pin();
    bool unpin();
    uint8_t* data() const { return static_cast<uint8_t*>(base_); }
    uint64_t capacity() const { return capacity_; }
    const std::string& note() const { return note_; }
private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0;
    bool pinned_ = false;
    std::string note_;
};

}  // namespace strata::core

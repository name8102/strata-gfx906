#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
inline constexpr int32_t kNotResident = -1;
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& error);

// One stable device allocation, sized for every expert. Slot order follows the
// profile so Prefill can borrow the tail without changing Graph addresses.
// The executor owns the loan/refill fence; this owner stores and transfers bytes.
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    bool open_sized(const std::vector<int64_t>& sizes, int64_t layers, int64_t experts, std::string& error);
    void close();
    bool valid() const { return base_ != nullptr; }
    int64_t slots() const { return offsets_.empty() ? 0 : offsets_.size() - 1; }
    int64_t resident() const { return admitted_; }
    uint64_t bytes() const { return offsets_.empty() ? 0 : offsets_.back(); }
    static int64_t slot_stride(int64_t bytes) { return (bytes + 255) / 256 * 256; }
    uint64_t slot_offset(int64_t slot) const { return offsets_[slot]; }
    uint64_t slot_room(int32_t slot) const { return offsets_[slot + 1] - offsets_[slot]; }
    int32_t slot_of(int64_t layer, int64_t expert) const;
    int32_t admit(int64_t layer, int64_t expert);
    uint8_t* device_slot(int32_t slot) const;
    bool scrub_loan_boundary(int32_t first, std::string& error, void* stream = nullptr);
    bool fill_slot(int32_t slot, const uint8_t* host, void* stream, std::string& error, int64_t bytes);
    bool fill_slot_queued(int32_t slot, const uint8_t* host, std::string& error, int64_t bytes) {
        return fill_slot(slot, host, nullptr, error, bytes);
    }
    bool sync_queued(std::string& error);
    bool verify_slot(int32_t slot, const uint8_t* host, std::string& error, int64_t bytes);

private:
    uint8_t* base_ = nullptr;
    std::vector<uint64_t> offsets_;
    std::vector<int32_t> residency_;
    int64_t layers_ = 0, experts_ = 0, admitted_ = 0;
};
}  // namespace strata::core

#pragma once

#include <cstdint>
#include <span>

namespace strata::core { class ExpertCache; }

namespace strata::executor {

// Indexed by cache slot. Host addresses must remain stable until the refill
// completes. They may point to different-sized native blobs.
struct ExpertSlotBacking {
    const uint8_t* blob;
    int64_t bytes;
};

// The active executor owns the loan exclusively. During it, only the prefix
// [0, resident_slots()) may be exposed as resident to model dispatches.
class ExpertSlotLoan {
public:
    ExpertSlotLoan(core::ExpertCache& cache, std::span<const ExpertSlotBacking> backing,
                   uint64_t bytes, void* compute_stream);
    ExpertSlotLoan(const ExpertSlotLoan&) = delete;
    ExpertSlotLoan& operator=(const ExpertSlotLoan&) = delete;
    ~ExpertSlotLoan();

    void* base() const;
    uint64_t capacity() const;
    int64_t resident_slots() const { return first_; }

    // Call after the last workspace reader, before publishing the full cache.
    void return_slots();

private:
    core::ExpertCache& cache_;
    std::span<const ExpertSlotBacking> backing_;
    void* stream_;
    int64_t first_;
    bool returned_ = false;
};

}  // namespace strata::executor

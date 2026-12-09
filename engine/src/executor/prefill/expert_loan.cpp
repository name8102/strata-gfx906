#include "strata/executor/prefill/expert_loan.hpp"

#include "strata/core/expert_cache.hpp"

#include <hip/hip_runtime_api.h>

#include <stdexcept>

namespace strata::executor {

ExpertSlotLoan::ExpertSlotLoan(core::ExpertCache& cache, std::span<const ExpertSlotBacking> backing,
                               uint64_t bytes, void* compute_stream)
    : cache_(cache), backing_(backing), stream_(compute_stream), first_(cache.slots()) {
    if (!cache.valid() || cache.sealed() || backing.size() != static_cast<size_t>(cache.slots()) ||
        bytes == 0 || bytes > static_cast<uint64_t>(cache.bytes()))
        throw std::invalid_argument("invalid expert workspace loan");
    const auto end = cache.slot_offset(cache.slots());
    while (end - cache.slot_offset(first_) < bytes) --first_;
    for (int64_t i = first_; i < cache.slots(); ++i) {
        if (!backing[i].blob || backing[i].bytes <= 0 || static_cast<uint64_t>(backing[i].bytes) > cache.slot_room(i))
            throw std::invalid_argument("missing expert backing for a borrowed slot");
    }
}

ExpertSlotLoan::~ExpertSlotLoan() {
    try {
        return_slots();
    } catch (...) {
        // return_slots has already withdrawn the cache. Never leave poisoned
        // scratch addresses visible as experts during exception unwinding.
    }
}

void* ExpertSlotLoan::base() const { return returned_ ? nullptr : cache_.device_slot(first_); }
uint64_t ExpertSlotLoan::capacity() const {
    return returned_ ? 0 : cache_.slot_offset(cache_.slots()) - cache_.slot_offset(first_);
}

void ExpertSlotLoan::return_slots() {
    if (returned_) return;
    const auto stream = static_cast<hipStream_t>(stream_);
    try {
        std::string err;
        // Same-stream ordering preserves the last compute reader. The caller
        // must have joined any side readers before it releases the workspace.
        if (!cache_.scrub_loan_boundary(first_, err, stream_)) throw std::runtime_error(err);
        for (int64_t i = first_; i < cache_.slots(); ++i)
            if (!cache_.fill_slot(i, backing_[i].blob, stream_, err, backing_[i].bytes))
                throw std::runtime_error(err);
        const auto status = hipStreamSynchronize(stream);
        if (status != hipSuccess) throw std::runtime_error(std::string("expert loan refill: ") + hipGetErrorString(status));
        returned_ = true;
    } catch (...) {
        (void) hipStreamSynchronize(stream);
        returned_ = true;
        cache_.close();
        throw;
    }
}

}  // namespace strata::executor

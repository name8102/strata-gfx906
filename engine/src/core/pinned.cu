#include "strata/core/pinned.hpp"
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>

namespace strata::core {

PinnedArena::PinnedArena(uint64_t bytes, bool pin_now) {
    constexpr uint64_t huge_page = 2ull << 20;
    if (!bytes || bytes > UINT64_MAX - huge_page) { note_ = "invalid pinned arena extent"; return; }
    capacity_ = (bytes + huge_page - 1) / huge_page * huge_page;
    void* memory = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    const bool huge = memory != MAP_FAILED;
    if (!huge) {
        memory = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory != MAP_FAILED) (void) madvise(memory, capacity_, MADV_HUGEPAGE);
    }
    if (memory == MAP_FAILED) { note_ = "cannot map expert host backing"; return; }
    base_ = memory;
    if (pin_now && !pin()) {
        (void) munmap(base_, capacity_);
        base_ = nullptr;
    }
}

bool PinnedArena::pin() {
    if (!base_ || pinned_) return pinned_;
    const auto status = hipHostRegister(base_, capacity_, hipHostRegisterMapped);
    if (status == hipSuccess) return pinned_ = true;
    note_ = std::string("cannot register host backing: ") + hipGetErrorString(status);
    return false;
}

bool PinnedArena::unpin() {
    if (!pinned_) return true;
    const auto status = hipHostUnregister(base_);
    if (status != hipSuccess) {
        note_ = std::string("cannot unregister host backing: ") + hipGetErrorString(status);
        return false;
    }
    pinned_ = false;
    return true;
}

PinnedArena::~PinnedArena() {
    if (!base_) return;
    if (pinned_) (void) hipHostUnregister(base_);
    (void) munmap(base_, capacity_);
}

}  // namespace strata::core

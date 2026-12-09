#include "strata/core/pinned.hpp"
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>

namespace strata::core {

PinnedArena::PinnedArena(uint64_t bytes) {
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
    // Registration faults pages before the loader writes them. Do not clear the
    // mapping: every expert byte is overwritten, and no spare blob is read.
    const auto status = hipHostRegister(memory, capacity_, hipHostRegisterDefault);
    if (status != hipSuccess) {
        note_ = std::string("cannot register expert host backing: ") + hipGetErrorString(status);
        (void) munmap(memory, capacity_);
        return;
    }
    base_ = memory;
    note_ = huge ? "registered host backing (2 MiB huge pages)" : "registered host backing (THP requested)";
}

PinnedArena::~PinnedArena() {
    if (!base_) return;
    (void) hipHostUnregister(base_);
    (void) munmap(base_, capacity_);
}

}  // namespace strata::core

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::core {
struct DeviceInfo {
    int ordinal = -1;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    uint64_t total_bytes = 0, free_bytes = 0;
    int driver_version = 0, runtime_version = 0;
    int multi_processor_count = 0;
    int warp_size = 0;  // Physical wave64; kernel logical groups remain 32 lanes.
    std::string arch;
};
DeviceInfo device_info(int ordinal = 0);

class CudaError : public std::runtime_error {
public:
    CudaError(const std::string& what, int code) : std::runtime_error(what), code_(code) {}
    int code() const { return code_; }
private:
    int code_;
};

// Fixed-size device storage with aligned bump slices. No relocation or per-row
// allocation. Owners drain all readers, including captured graphs, before free.
class DeviceArena {
public:
    explicit DeviceArena(uint64_t bytes, int ordinal = 0, bool poison = false);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    void* alloc(uint64_t bytes, uint64_t align = 256);
    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t peak() const { return used_; }
    int ordinal() const { return ordinal_; }
    void* base() const { return base_; }
private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0, used_ = 0;
    int ordinal_ = 0;
    bool poison_ = false;
};
}  // namespace strata::core

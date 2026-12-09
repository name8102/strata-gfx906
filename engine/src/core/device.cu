#include "strata/core/device.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>

namespace strata::core {
namespace {
void check(hipError_t status, const char* what) {
    if (status != hipSuccess) throw CudaError(std::string(what) + ": " + hipGetErrorString(status), status);
}
__global__ void poison_kernel(float* data, uint64_t count) {
    const auto i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = __int_as_float(0x7fc00000);
}
}  // namespace

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(hipGetDeviceCount(&count), "enumerate HIP devices");
    if (ordinal < 0 || ordinal >= count) throw CudaError("no visible HIP device at ordinal " + std::to_string(ordinal), -1);
    check(hipSetDevice(ordinal), "select HIP device");
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, ordinal), "read HIP device properties");
    std::string arch(props.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    if (arch != "gfx906" || props.warpSize != 64)
        throw CudaError("Workstation requires gfx906 with physical wave64; found " + arch, -1);
    DeviceInfo info;
    info.ordinal = ordinal;
    info.arch = arch;
    info.name = std::string(props.name) + " (" + props.gcnArchName + ")";
    info.cc_major = props.major; info.cc_minor = props.minor;
    info.multi_processor_count = props.multiProcessorCount;
    info.warp_size = props.warpSize;
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "read HIP device memory budget");
    info.free_bytes = free; info.total_bytes = total;
    check(hipDriverGetVersion(&info.driver_version), "read HIP driver version");
    check(hipRuntimeGetVersion(&info.runtime_version), "read HIP runtime version");
    return info;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (!bytes) throw CudaError("DeviceArena of 0 bytes", -1);
    check(hipSetDevice(ordinal), "select arena device");
    check(hipMalloc(&base_, bytes), "allocate device arena");
    try {
        if (poison) {
            constexpr uint64_t threads = 256, max_blocks = 0x7fffffff;
            const auto count = bytes / sizeof(float);
            const auto blocks = (count + threads - 1) / threads;
            for (uint64_t first = 0; first < blocks; first += max_blocks)
                poison_kernel<<<static_cast<unsigned>(std::min(max_blocks, blocks - first)), threads>>>(
                    static_cast<float*>(base_) + first * threads, count - first * threads);
            check(hipGetLastError(), "poison arena");
            check(hipDeviceSynchronize(), "poison arena fence");
        }
    } catch (...) {
        (void) hipFree(base_);
        throw;
    }
}
DeviceArena::~DeviceArena() { if (base_) (void) hipFree(base_); }

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (!bytes) return nullptr;
    if (!align || (align & (align - 1)) || used_ > UINT64_MAX - (align - 1))
        throw CudaError("invalid device arena alignment", -1);
    const auto start = (used_ + align - 1) & ~(align - 1);
    if (start > capacity_ || bytes > capacity_ - start)
        throw CudaError("device arena capacity exceeded", -1);
    used_ = start + bytes;
    return static_cast<uint8_t*>(base_) + start;
}

}  // namespace strata::core

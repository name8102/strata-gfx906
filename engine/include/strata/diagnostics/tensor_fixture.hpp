#pragma once

#include <hip/hip_runtime.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::diagnostics {

// Only construct this for an explicit fixture. Copies run on the production
// stream, before its owner can reuse the workspace.
struct TensorFixture {
    std::filesystem::path path;
    hipStream_t stream;

    TensorFixture(std::string_view directory, hipStream_t compute) : path(directory), stream(compute) {
        if (!std::filesystem::create_directory(path)) throw std::runtime_error("fixture directory already exists");
    }

    static void check(hipError_t status) {
        if (status != hipSuccess) throw std::runtime_error(std::string("tensor fixture: ") + hipGetErrorString(status));
    }

    template<class T>
    void write(const char* name, const std::vector<T>& host) const {
        std::ofstream out(path / name, std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(T)))
            throw std::runtime_error(std::string("cannot write fixture: ") + name);
    }

    template<class T>
    void dump(const char* name, const T* device, size_t rows, size_t cols, size_t pitch) const {
        std::vector<T> host(rows * cols);
        check(hipMemcpy2DAsync(host.data(), cols * sizeof(T), device, pitch * sizeof(T), cols * sizeof(T),
                               rows, hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        write(name, host);
    }
};

}  // namespace strata::diagnostics

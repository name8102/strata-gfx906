#pragma once

#include "strata/executor/window/executor.hpp"

#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace strata::executor {

// The executable belongs to one Window binding. The caller owns and drains
// both the stream and every captured address before discarding that binding.
class WindowGraph {
public:
    WindowGraph() = default;
    ~WindowGraph() { if (exec_) (void) hipGraphExecDestroy(exec_); }
    WindowGraph(const WindowGraph&) = delete;
    WindowGraph& operator=(const WindowGraph&) = delete;

    template<class Record>
    void capture(hipStream_t stream, Record record) {
        if (!exec_) {
            ensure_capture(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin Window graph");
            hipGraph_t graph = nullptr;
            try {
                record();
                ensure_capture(hipGetLastError(), "record Window graph");
            } catch (...) {
                (void) hipStreamEndCapture(stream, &graph);
                if (graph) (void) hipGraphDestroy(graph);
                throw;
            }
            const auto end = hipStreamEndCapture(stream, &graph);
            if (end != hipSuccess) {
                if (graph) (void) hipGraphDestroy(graph);
                ensure_capture(end, "end Window graph");
            }
            hipGraphExec_t exec = nullptr;
            const auto status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void) hipGraphDestroy(graph);
            if (status != hipSuccess && exec) (void) hipGraphExecDestroy(exec);
            ensure_capture(status, "instantiate Window graph");
            exec_ = exec;
        }
    }

    template<class Record>
    void replay(hipStream_t stream, Record record) {
        capture(stream, record);
        ensure(hipGraphLaunch(exec_, stream), "replay Window graph");
    }

private:
    static void ensure(hipError_t status, const char* op) {
        if (status != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(status));
    }
    static void ensure_capture(hipError_t status, const char* op) {
        if (status == hipErrorOutOfMemory) {
            (void) hipGetLastError();
            throw WindowCaptureOutOfMemory(std::string(op) + ": " + hipGetErrorString(status));
        }
        ensure(status, op);
    }
    hipGraphExec_t exec_ = nullptr;
};

}  // namespace strata::executor

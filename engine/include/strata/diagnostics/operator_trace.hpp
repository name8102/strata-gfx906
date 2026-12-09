#pragma once

#include <cstdint>
#include <cstdio>

namespace strata::diagnostics {

// Trace the selected host dispatch, not device counters. A Window capture
// records the graph's operations; replay does not visit the dispatch again.
struct OperatorTrace {
    const char* phase;
    int64_t layer = -1;
};
inline thread_local OperatorTrace* active_operator_trace = nullptr;

class TraceOperators {
public:
    TraceOperators(bool enabled, const char* phase) : trace_{enabled ? phase : nullptr} {
        if (enabled) {
            previous_ = active_operator_trace;
            active_operator_trace = &trace_;
        }
    }
    ~TraceOperators() { if (trace_.phase) active_operator_trace = previous_; }
    TraceOperators(const TraceOperators&) = delete;
    TraceOperators& operator=(const TraceOperators&) = delete;

    void layer(int64_t layer) { if (trace_.phase) trace_.layer = layer; }

private:
    OperatorTrace trace_;
    OperatorTrace* previous_ = nullptr;
};

template<class... Args>
void operator_dispatch(const char* format, Args... args) {
    if (const auto* trace = active_operator_trace) {
        std::fprintf(stderr, "operator phase=%s layer=%lld ", trace->phase, (long long) trace->layer);
        std::fprintf(stderr, format, args...);
        std::fputc('\n', stderr);
    }
}

}  // namespace strata::diagnostics

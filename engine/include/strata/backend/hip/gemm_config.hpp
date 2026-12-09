#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace strata::backend::hip {

struct GemmDiagnostics {
    bool trace = false;
    std::string fixture_prefix;
    std::array<int64_t, 4> fixture_shape{};  // T, N, K, physical output stride
    mutable bool captured = false;  // One fixture per engine, across Prefill calls.
};

struct GemmConfig {
    std::string tuning_table;
    GemmDiagnostics diagnostics;
};

}  // namespace strata::backend::hip

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::backend::hip {

struct GemmFixture {
    std::string prefix;
    std::array<int64_t, 4> shape;  // T, N, K, physical output stride
    int64_t layer = -1;  // Any layer if not specified.
    mutable bool captured = false;
};

struct GemmDiagnostics {
    bool trace = false;
    std::vector<GemmFixture> fixtures;
};

struct GemmConfig {
    std::string tuning_table;
    GemmDiagnostics diagnostics;
};

}  // namespace strata::backend::hip

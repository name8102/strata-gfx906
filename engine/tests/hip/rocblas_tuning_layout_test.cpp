#include "rocblas_tuning.hpp"

#include <cstdio>
#include <fstream>
#include <string>

using strata::prefill::rocblas_tuning::Table;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = argv[1];
    const auto check = [&](bool condition, const char* message) {
        if (!condition) std::fprintf(stderr, "%s\n", message);
        return condition;
    };
    std::string error;
    Table table;
    {
        std::ofstream file(path);
        file << "STRATA_ROCBLAS_TUNING_V1 gfx906 5.5\n"
             << "f16c 256 2048 256 8192 -605559643\n"
             << "f16c 256 2048 256 4096 default\n";
    }
    bool ok = check(table.load(path, "gfx906", "5.5", error), "cannot load V1 table");
    const auto* pitched = table.closest(256, 2048, 512, 8191, true);
    ok &= check(pitched && pitched->tuned && pitched->solution == -605559643, "V1 lost the pitched solution");
    ok &= check(!table.closest(256, 2048, 256, 8191, true), "V1 incorrectly matches the compact output");
    ok &= check(!table.closest(256, 2048, 512, 8191, false), "FP16 compute incorrectly matches FP32 compute");
    const auto* midpoint = table.closest(256, 2048, 512, 6144, true);
    ok &= check(midpoint && !midpoint->tuned, "default bucket must win the midpoint tie");
    {
        std::ofstream file(path);
        file << "STRATA_ROCBLAS_TUNING_V2 gfx906 5.5\n"
             << "f16c 256 2048 256 8192 3\n"
             << "f16c 256 2048 513 8192 5\n"
             << "f16o 256 2048 513 8192 7\n";
    }
    ok &= check(!table.load(path, "gfx906", "other", error), "accepted a table from another library build");
    ok &= check(table.load(path, "gfx906", "5.5", error) && table.rows().size() == 3, "cannot load V2 table");
    const auto* compact = table.closest(256, 2048, 256, 8191, true);
    const auto* odd = table.closest(256, 2048, 513, 8191, true);
    const auto* fp32 = table.closest(256, 2048, 513, 8191, false);
    ok &= check(compact && compact->solution == 3 && odd && odd->solution == 5 && fp32 && fp32->solution == 7 &&
                !table.closest(256, 2048, 512, 8191, true), "V2 conflates output pitches or compute types");
    std::remove(path.c_str());
    return ok ? 0 : 1;
}

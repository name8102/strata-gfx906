#include "strata/executor/prefill/chunk_workspace.hpp"

#include <cstdio>

int main() {
    using strata::executor::ChunkWorkspace;
    using strata::model::qwen4::ChunkQsa;
    const auto& g = strata::core::kCompiledGeometry;
    const auto selection_width = g.idx_top_k + g.idx_block - 1;
    struct Case { int64_t rows, capacity, end, packed_blocks; };
    const Case cases[] = {
        {8192, 262144, 8192, 2048},       // cold calibration
        {4099, 262144, 8192, 2048},       // continuation of a 4093-cell snapshot
        {8192, 262144, 261888, 65472},    // long Prefill
        {8192, 524288, 524288, 131072},   // full context capacity
        {4096, 262144, 8191, 2047},       // one short of 2048 complete blocks
        {1023, 32768, 2052, 513},        // ragged query tile, first sparse row
        {2051, 32768, 2051, 0},          // identity selection, no packing needed
        {256, 524288, 524288, 0},         // phase slack too small
    };
    for (const auto& c : cases) {
        const ChunkWorkspace cold(g, c.rows, c.capacity, c.rows);
        const ChunkWorkspace work(g, c.rows, c.capacity, c.end);
        ChunkQsa qsa{};
        qsa.selection_capacity = selection_width;
        qsa.packed_key_capacity = work.packed_key_capacity();
        if (cold.bytes() != work.bytes() || work.packed_key_capacity() != c.packed_blocks ||
            qsa.can_prepack(c.end, g.idx_block) != (c.packed_blocks != 0) ||
            qsa.can_prepack(selection_width, g.idx_block)) {
            std::fprintf(stderr, "QSA workspace: rows=%lld capacity=%lld end=%lld packed blocks=%lld bytes=%llu/%llu\n",
                         (long long)c.rows, (long long)c.capacity, (long long)c.end, (long long)work.packed_key_capacity(),
                         (unsigned long long)cold.bytes(), (unsigned long long)work.bytes());
            return 1;
        }
    }
    constexpr int64_t context = 524288;
    for (int64_t rows = 256; rows < 8192; ++rows) {
        const ChunkWorkspace cold(g, rows, context, rows);
        const ChunkWorkspace work(g, rows, context, context);
        const auto limit = work.packed_key_capacity() * g.idx_block;
        if (limit <= selection_width || limit >= context) continue;
        ChunkQsa qsa{};
        qsa.selection_capacity = selection_width;
        qsa.packed_key_capacity = work.packed_key_capacity();
        // A partial final block is always scored from FP32; it does not use a packed key slot.
        if (cold.bytes() == work.bytes() && qsa.can_prepack(limit + g.idx_block - 1, g.idx_block) &&
            !qsa.can_prepack(limit + g.idx_block, g.idx_block)) {
            std::puts("QSA packs fitting extents, including an early chunk of an oversized prefix, without growing the loan");
            return 0;
        }
        break;
    }
    std::fputs("QSA workspace: partial prefix did not fall back at the first key outside the loan\n", stderr);
    return 1;
}

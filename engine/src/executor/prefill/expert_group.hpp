#pragma once

#include "strata/ops/moe.hpp"

#include <array>
#include <cstring>
#include <span>
#include <stdexcept>

namespace strata::executor::expert_group {

inline constexpr int kGroupMax = 16;
inline constexpr size_t kRecStart = sizeof(unsigned long long) * kGroupMax;
inline constexpr size_t kRecN = kRecStart + 80;
inline constexpr size_t kRecBytes = kRecN + 16;
static_assert(sizeof(int32_t) * (kGroupMax + 1) <= 80);
static_assert(kRecBytes <= kernels::kI8PutRecordMax && kRecBytes % 4 == 0);

struct Published {
    int64_t first_row;
    ops::ExpertBatch rows;
};

struct Group {
    std::array<const uint8_t*, kGroupMax> blobs{};
    size_t first = 0;
    int count = 0;

    void add(size_t index, const uint8_t* blob) {
        const auto slot = index % kGroupMax;
        blobs[slot] = blob;
        first = index - slot;
        count = slot + 1;
    }

    // Populate the on-device record with a kernel argument instead of a DMA
    // copy. This keeps publication independent of the staging copy stream.
    Published publish(std::span<const int32_t> order, std::span<const int32_t> offsets, std::span<const int32_t> counts,
                      uint8_t* record, const int32_t* identity, const int32_t* tokens, void* stream) const {
        const auto first_row = offsets[order[first]];
        const auto last_expert = order[first + count - 1];
        const int32_t rows = offsets[last_expert] + counts[last_expert] - first_row;
        uint8_t host[kRecBytes]{};
        for (int i = 0; i < count; ++i) {
            const auto address = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(blobs[i]));
            const int32_t start = offsets[order[first + i]] - first_row;
            std::memcpy(host + i * sizeof(address), &address, sizeof(address));
            std::memcpy(host + kRecStart + i * sizeof(start), &start, sizeof(start));
        }
        std::memcpy(host + kRecStart + count * sizeof(rows), &rows, sizeof(rows));
        const int32_t groups = count;
        std::memcpy(host + kRecN, &groups, sizeof(groups));
        if (rows <= 0 || !kernels::native_expert_i8_put_record(record, host, sizeof(host), stream))
            throw std::runtime_error("could not publish the expert group");
        return {first_row, {reinterpret_cast<const unsigned long long*>(record),
                            reinterpret_cast<const int32_t*>(record + kRecStart),
                            reinterpret_cast<const int32_t*>(record + kRecN), identity, tokens + first_row, count, rows}};
    }
};

}  // namespace strata::executor::expert_group

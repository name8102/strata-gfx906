#include "strata/executor/prefill/chunk_experts.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::executor {
namespace {
namespace groups = prefill::i8grp;

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

uint64_t staging_stride(const kernels::cpu::ExpertLayout& layout) {
    return (layout.max_blob + 512 + 255) & ~255ull;
}

}  // namespace

uint64_t ChunkExperts::staging_bytes(const kernels::cpu::ExpertLayout& layout) {
    return 2 * groups::kGroupMax * staging_stride(layout);
}

struct ChunkExperts::Impl {
    core::ModelGeometry g;
    const kernels::cpu::ExpertLayout& layout;
    core::ArenaExpertSource& source;
    core::ExpertCache& cache;
    const int64_t limit;
    const int64_t routes;
    const uint64_t stride;
    core::DeviceArena staging;
    hipStream_t compute, copy = nullptr;
    hipEvent_t routed = nullptr, free[2] = {}, ready[2] = {};
    int32_t* host = nullptr;
    std::vector<int32_t> counts, offsets, next, order;

    Impl(const core::ModelGeometry& geometry, int64_t rows, const kernels::cpu::ExpertLayout& ex_layout,
         core::ArenaExpertSource& ex_source, core::ExpertCache& ex_cache, int64_t resident_slots, void* stream)
        : g(geometry), layout(ex_layout), source(ex_source), cache(ex_cache), limit(resident_slots), routes(rows * g.n_expert_used),
          stride(staging_stride(layout)), staging(ChunkExperts::staging_bytes(layout)),
          compute(static_cast<hipStream_t>(stream)), counts(g.n_expert), offsets(g.n_expert), next(g.n_expert) {
        order.reserve(g.n_expert);
    }
    void open() {
        check(hipStreamCreateWithFlags(&copy, hipStreamNonBlocking), "open expert transfer stream");
        check(hipHostMalloc(&host, 3 * routes * sizeof(int32_t)), "allocate pinned routing stage");
        check(hipEventCreateWithFlags(&routed, hipEventDisableTiming), "allocate routing ready event");
        for (int i = 0; i < 2; ++i) {
            check(hipEventCreateWithFlags(&free[i], hipEventDisableTiming), "allocate expert release event");
            check(hipEventCreateWithFlags(&ready[i], hipEventDisableTiming), "allocate expert ready event");
            check(hipEventRecord(free[i], compute), "publish empty expert staging group");
        }
        check(hipMemsetAsync(staging.base(), 0, staging.capacity(), copy), "clear expert staging padding");
    }
    ~Impl() {
        if (copy) {
            (void) hipStreamSynchronize(copy);
            (void) hipStreamSynchronize(compute);
            (void) hipStreamDestroy(copy);
        }
        if (routed) (void) hipEventDestroy(routed);
        for (int i = 0; i < 2; ++i) {
            if (free[i]) (void) hipEventDestroy(free[i]);
            if (ready[i]) (void) hipEventDestroy(ready[i]);
        }
        if (host) (void) hipHostFree(host);
    }
};

ChunkExperts::ChunkExperts(const core::ModelGeometry& g, int64_t rows, const kernels::cpu::ExpertLayout& layout,
                           core::ArenaExpertSource& source, core::ExpertCache& cache, int64_t resident_slots, void* compute)
    : impl_(std::make_unique<Impl>(g, rows, layout, source, cache, resident_slots, compute)) { impl_->open(); }
ChunkExperts::~ChunkExperts() = default;

void ChunkExperts::initialize(const model::qwen4::ChunkMoe& moe) {
    auto& m = *impl_;
    std::iota(m.host, m.host + m.routes, 0);
    check(hipMemcpyAsync(moe.identity, m.host, m.routes * sizeof(int32_t), hipMemcpyHostToDevice, m.compute),
          "upload identity expert rows");
}

void ChunkExperts::run(int64_t layer, const model::qwen4::LayerWeights& weights, int64_t rows,
                       model::qwen4::ChunkAttention& x, model::qwen4::ChunkMoe& moe, prefill::Gemm& gemm) {
    using namespace kernels;
    auto& m = *impl_;
    const auto& g = m.g;
    const auto entries = rows * g.n_expert_used;
    auto* grouped = m.host + m.routes;
    auto* row_for_route = grouped + m.routes;
    model::qwen4::route_chunk(weights, g, rows, x, moe, gemm);
    check(hipMemcpyAsync(m.host, moe.experts, entries * sizeof(int32_t), hipMemcpyDeviceToHost, m.compute), "read routed expert ids");
    check(hipEventRecord(m.routed, m.compute), "record routed expert ids");
    const bool shared_half = model::qwen4::shared_chunk(weights, g, rows, x, gemm);
    check(hipEventSynchronize(m.routed), "wait for routed expert ids");
    std::fill(m.counts.begin(), m.counts.end(), 0);
    for (int64_t i = 0; i < entries; ++i) {
        const auto expert = m.host[i];
        if (expert < 0 || expert >= g.n_expert) throw std::runtime_error("Router selected an invalid expert");
        ++m.counts[expert];
    }
    m.order.clear();
    int32_t first = 0;
    for (int32_t e = 0; e < g.n_expert; ++e) {
        m.offsets[e] = m.next[e] = first;
        if (m.counts[e] != 0) m.order.push_back(e);
        first += m.counts[e];
    }
    for (int64_t i = 0; i < entries; ++i) {
        auto& at = m.next[m.host[i]];
        grouped[at] = i / g.n_expert_used;
        row_for_route[i] = at++;
    }
    check(hipMemcpyAsync(moe.grouped_tokens, grouped, entries * sizeof(int32_t), hipMemcpyHostToDevice, m.compute),
          "upload expert token groups");
    check(hipMemcpyAsync(moe.row_for_route, row_for_route, entries * sizeof(int32_t), hipMemcpyHostToDevice, m.compute),
          "upload inverse expert row map");
    const auto& f = m.layout.fmt[layer];
    const auto fmt = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    if (fmt.up_off != f.up_off || fmt.down_off != f.down_off || fmt.bytes != f.bytes)
        throw std::runtime_error("native expert kernel layout does not match the pack");
    const auto ng = (m.order.size() + groups::kGroupMax - 1) / groups::kGroupMax;
    const auto floor = native_expert_i8_few_rows_limit();
    const bool few = !native_expert_i8_prompt(fmt, floor > 0 ? kI8MinGroupEntries : entries / ng) ||
                     i8_fewrows_takes(floor, entries, m.order.size());
    if (few) quantize_q8_1_rows(x.mixed, rows, g.n_embd, moe.activation, m.compute);
    else native_expert_i8_quantize(x.mixed, rows, g.n_embd, moe.activation, m.compute);

    for (size_t group = 0; group < ng; ++group) {
        const int buffer = group & 1;
        const size_t j0 = group * groups::kGroupMax, j1 = std::min(j0 + groups::kGroupMax, m.order.size());
        groups::Group record;
        bool copied = false;
        for (size_t j = j0; j < j1; ++j) {
            const auto expert = m.order[j];
            const auto slot = m.cache.slot_of(layer, expert);
            if (slot >= 0 && slot < m.limit) {
                record.add(j, m.cache.device_slot(slot));
                continue;
            }
            if (!copied) check(hipStreamWaitEvent(m.copy, m.free[buffer], 0), "reserve expert staging group");
            copied = true;
            auto* dst = static_cast<uint8_t*>(m.staging.base()) + (buffer * groups::kGroupMax + j - j0) * m.stride;
            const auto* src = m.source.blob_at(layer, expert);
            if (!src) throw std::runtime_error("missing source for a non-resident expert");
            check(hipMemcpyAsync(dst, src, fmt.bytes, hipMemcpyHostToDevice, m.copy), "stage expert blob");
            record.add(j, dst);
        }
        if (copied) {
            check(hipEventRecord(m.ready[buffer], m.copy), "publish staged expert group");
            check(hipStreamWaitEvent(m.compute, m.ready[buffer], 0), "wait for staged expert group");
        }
        if (!groups::run(fmt, record, m.order.data(), m.offsets.data(), m.counts.data(),
                         [&](const void* src, size_t bytes) { return native_expert_i8_put_record(moe.group_record, src, bytes, m.compute); },
                         moe.group_record, moe.identity, moe.grouped_tokens, moe.activation, moe.expert_scratch, 2 * g.n_ff,
                         moe.down_rows, g.n_embd, m.compute, nullptr, nullptr, few, entries * 2 * g.n_ff * sizeof(float)))
            throw std::runtime_error("could not launch grouped routed experts");
        if (copied) check(hipEventRecord(m.free[buffer], m.compute), "release staged expert group after last read");
    }
    model::qwen4::finish_experts(g, rows, shared_half, x, moe, m.compute);
}

}  // namespace strata::executor

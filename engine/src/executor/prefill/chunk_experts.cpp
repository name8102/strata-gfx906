#include "strata/executor/prefill/chunk_experts.hpp"

#include "strata/core/device.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/diagnostics/tensor_fixture.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/ops/projection.hpp"
#include "expert_group.hpp"
#include "strata/prefill/kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace strata::executor {
namespace {
namespace groups = expert_group;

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
        : g(geometry), source(ex_source), cache(ex_cache), limit(resident_slots), routes(rows * g.n_expert_used),
          stride(staging_stride(ex_layout)), staging(ChunkExperts::staging_bytes(ex_layout)),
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

void ChunkExperts::run(int64_t layer, const model::qwen4::LayerWeights& weights, const ops::BoundExpertWeights& expert_weights, int64_t rows,
                       model::qwen4::ChunkAttention& x, model::qwen4::ChunkMoe& moe, ops::Projection& gemm,
                       std::string_view fixture_path) {
    using namespace kernels;
    auto& m = *impl_;
    const auto& g = m.g;
    const auto entries = rows * g.n_expert_used;
    auto* grouped = m.host + m.routes;
    auto* row_for_route = grouped + m.routes;
    std::optional<diagnostics::TensorFixture> fixture;
    const auto sample = std::min<int64_t>(16, rows), first_sample = rows - sample;
    const auto d = g.n_embd, f = g.n_ff, k = g.n_expert_used;
    if (!fixture_path.empty()) fixture.emplace(fixture_path, m.compute);
    model::qwen4::route_chunk(weights, g, rows, x, moe, gemm, fixture ? &*fixture : nullptr);
    if (fixture) {
        fixture->dump("router.f32", x.normalized_gdn + first_sample * g.n_expert, sample, g.n_expert, g.n_expert);
        fixture->dump("input.f32", x.mixed + first_sample * d, sample, d, d);
    }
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
    if (diagnostics::active_operator_trace) {
        diagnostics::operator_dispatch("expert routes tokens=%lld top_k=%lld active_experts=%zu (expert id/start/count follows)",
                                       (long long) rows, (long long) g.n_expert_used, m.order.size());
        for (int32_t id : m.order)
            diagnostics::operator_dispatch("expert id=%d start=%d count=%d", id, m.offsets[id], m.counts[id]);
    }
    const auto& fmt = expert_weights.layout;
    const auto ng = (m.order.size() + groups::kGroupMax - 1) / groups::kGroupMax;
    const auto format = ops::prompt_expert_input(expert_weights, entries, m.order.size());
    const ops::F32Rows input{x.mixed, rows, g.n_embd, g.n_embd};
    if (format == ops::ActivationFormat::q8_1)
        ops::quantize_expert_input(input, ops::Q8Output::compact(moe.activation, rows, g.n_embd), m.compute);
    else
        ops::quantize_expert_input(input, ops::QuantizedRows<ops::ActivationFormat::i8, true>::compact(moe.activation, rows, g.n_embd), m.compute);

    const auto h_blocks = f / ops::kActivationBlock;
    std::vector<ops::H15Block> sampled_h;
    if (fixture) {
        if (format != ops::ActivationFormat::i8 || !native_expert_i8_high_h(fmt))
            throw std::runtime_error("MoE fixture needs the tiled INT8 and H15 path");
        const auto x_bytes = ops::activation_row_bytes(format, d);
        fixture->dump("input.i8", moe.activation + first_sample * x_bytes, sample, x_bytes, x_bytes);
        sampled_h.resize(sample * k * h_blocks);
    }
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
        const auto group_batch = record.publish(m.order, m.offsets, m.counts, moe.group_record, moe.identity,
                                                moe.grouped_tokens, m.compute);
        const auto r0 = group_batch.first_row;
        const auto nr = group_batch.rows.entry_capacity;
        const ops::F32Output down{moe.down_rows + r0 * g.n_embd, nr, g.n_embd, g.n_embd};
        const auto scratch_stride = 2 * g.n_ff * sizeof(float);
        if (format == ops::ActivationFormat::q8_1) {
            const ops::ExpertScratch scratch{moe.expert_scratch, moe.expert_scratch_bytes};
            if (native_expert_scratch_bytes(nr, g.n_ff) > scratch.bytes)
                throw std::runtime_error("expert scratch is too small for Q8_1");
            ops::routed_experts(fmt, group_batch.rows, ops::Q8Rows::compact(moe.activation, rows, g.n_embd), scratch, down, m.compute);
        } else {
            const ops::ExpertScratch scratch{moe.expert_scratch + r0 * 2 * g.n_ff, nr * scratch_stride};
            if (native_expert_i8_scratch_bytes(fmt, nr, group_batch.rows.group_capacity) > scratch.bytes)
                throw std::runtime_error("expert scratch is too small for INT8");
            ops::routed_experts(fmt, group_batch.rows, ops::I8Rows::compact(moe.activation, rows, g.n_embd), scratch, down, m.compute);
            if (fixture) {
                const auto* h = reinterpret_cast<const ops::H15Block*>(scratch.data);
                for (auto i = first_sample * k; i < entries; ++i) {
                    const auto row = row_for_route[i] - r0;
                    if (row >= 0 && row < nr)
                        check(hipMemcpyAsync(sampled_h.data() + (i - first_sample*k) * h_blocks, h + row * h_blocks,
                                             h_blocks * sizeof(*h), hipMemcpyDeviceToHost, m.compute), "read fused H15 rows");
                }
            }
        }
        if (copied) check(hipEventRecord(m.free[buffer], m.compute), "release staged expert group after last read");
    }
    model::qwen4::finish_experts(g, rows, shared_half, x, moe, m.compute, fixture.has_value());
    if (fixture) {
        fixture->dump("experts.i32", moe.experts + first_sample*k, sample, k, k);
        fixture->dump("weights.f32", moe.weights + first_sample*k, sample, k, k);
        fixture->dump("combined.f32", x.output + first_sample*d, sample, d, d);
        const auto r = g.hc_dim();
        fixture->dump("hc-residual-out.f32", x.residual + first_sample*r, sample, r, r);
        fixture->dump("shared-gate.f32", x.down + first_sample, sample, 1, 1);
        if (shared_half)
            fixture->dump("shared.f16", reinterpret_cast<const uint16_t*>(x.convolved) + first_sample*2*d, sample, d, 2*d);
        else
            fixture->dump("shared.f32", x.convolved + first_sample*d, sample, d, d);
        std::vector<float> sampled_down(sample*k*d);
        for (auto i = first_sample*k; i < entries; ++i)
            check(hipMemcpyAsync(sampled_down.data() + (i-first_sample*k)*d, moe.down_rows + row_for_route[i]*d,
                                 d * sizeof(float), hipMemcpyDeviceToHost, m.compute), "read routed Down rows");
        check(hipStreamSynchronize(m.compute), "complete the MoE fixture");
        fixture->write("h.h15", sampled_h);
        fixture->write("down.f32", sampled_down);
        std::ofstream meta(fixture->path / "fixture.json");
        meta << "{\"layer\":" << layer << ",\"first\":" << first_sample << ",\"rows\":" << sample
             << ",\"input\":" << d << ",\"hidden\":" << f << ",\"experts\":" << g.n_expert << ",\"routes\":" << k
             << ",\"streams\":" << g.hc << ",\"hc_rank\":" << g.hc_lr << ",\"eps\":" << g.rms_eps
             << ",\"shared_dtype\":\"" << (shared_half ? "f16" : "f32") << "\"}\n";
        if (!meta) throw std::runtime_error("cannot write MoE fixture metadata");
    }
}

}  // namespace strata::executor

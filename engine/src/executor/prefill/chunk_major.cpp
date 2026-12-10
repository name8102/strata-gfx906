#include "strata/diagnostics/operator_trace.hpp"
#include "strata/executor/prefill/chunk_major.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/native_head.hpp"
#include "strata/executor/prefill/chunk_experts.hpp"
#include "strata/executor/prefill/chunk_workspace.hpp"
#include "strata/executor/prefill/expert_loan.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/model/qwen4/chunk_ple.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/state/resident_sequence.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace strata::executor {
namespace {

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

// One layer per buffer: keep the prompt attention kernels' identity layout.
// Only the preceding prefix is loaded, and only pages touched by this chunk
// are written back. The older buffer is reused after its writeback on copy_.
class KvStaging {
public:
    KvStaging(const kernels::QsaShapes& shapes, int64_t pages, int64_t layers = 0, bool timing = false)
        : shapes_(shapes), pages_(pages), layout_(shapes, pages),
          waits_(pages && timing ? layers : 0) {}
    ~KvStaging() {
        if (copy_) (void) hipStreamSynchronize(copy_);
        for (auto& b : buffers_) {
            if (b.ready) (void) hipEventDestroy(b.ready);
            if (b.release) (void) hipEventDestroy(b.release);
        }
        for (auto& wait : waits_) {
            if (wait[0]) (void) hipEventDestroy(wait[0]);
            if (wait[1]) (void) hipEventDestroy(wait[1]);
        }
        if (copy_) (void) hipStreamDestroy(copy_);
    }
    static uint64_t storage_bytes(const state::Int8KvLayout& layout, int64_t pages) {
        return 2 * layout.bytes() + pages * sizeof(int32_t);
    }
    void bind(void* base, hipStream_t compute) {
        if (!pages_) return;
        auto* memory = static_cast<uint8_t*>(base);
        auto* table = reinterpret_cast<int32_t*>(memory + 2 * layout_.bytes());
        std::vector<int32_t> identity(pages_);
        std::iota(identity.begin(), identity.end(), 0);
        check(hipMemcpy(table, identity.data(), identity.size() * sizeof(int32_t), hipMemcpyHostToDevice),
              "initialize Prefill KV staging table");
        compute_ = compute;
        check(hipStreamCreateWithFlags(&copy_, hipStreamNonBlocking), "open Prefill KV copy stream");
        for (size_t i = 0; i < buffers_.size(); ++i) {
            auto& b = buffers_[i];
            b.pools = layout_.pools(memory + i * layout_.bytes(), table);
            check(hipEventCreateWithFlags(&b.ready, hipEventDisableTiming), "create Prefill KV ready event");
            check(hipEventCreateWithFlags(&b.release, hipEventDisableTiming), "create Prefill KV release event");
        }
        for (auto& wait : waits_)
            for (auto& event : wait) check(hipEventCreate(&event), "create KV wait timer");
    }
    void load(int64_t ordinal, const kernels::KvHostPools& host, int64_t pos) {
        auto& b = buffers_[ordinal % buffers_.size()];
        kernels::kv_stage_from_host(b.pools, host, kernels::kKvInt8, page_end(pos), shapes_, copy_);
        read_pages_ += page_end(pos);
        check(hipEventRecord(b.ready, copy_), "publish Prefill KV staging input");
    }
    const kernels::QsaAttnPools& consume(int64_t ordinal) const {
        const auto& b = buffers_[ordinal % buffers_.size()];
        if (!waits_.empty()) check(hipEventRecord(waits_[ordinal][0], compute_), "start KV wait timer");
        check(hipStreamWaitEvent(compute_, b.ready, 0), "wait for Prefill KV input");
        if (!waits_.empty()) check(hipEventRecord(waits_[ordinal][1], compute_), "stop KV wait timer");
        return b.pools;
    }
    void save(int64_t ordinal, const kernels::KvHostPools& host, int64_t pos, int64_t rows) {
        auto& b = buffers_[ordinal % buffers_.size()];
        check(hipEventRecord(b.release, compute_), "release Prefill KV staging buffer");
        check(hipStreamWaitEvent(copy_, b.release, 0), "wait for Prefill KV staging output");
        kernels::kv_unstage_to_host(b.pools, host, kernels::kKvInt8, pos / shapes_.page_size,
                                    page_end(pos + rows), shapes_, copy_);
        write_pages_ += page_end(pos + rows) - pos / shapes_.page_size;
    }
    void join() {
        if (!copy_) return;
        const auto done = buffers_[0].ready;
        check(hipEventRecord(done, copy_), "publish Prefill host KV writeback");
        check(hipStreamWaitEvent(compute_, done, 0), "join Prefill KV copies");
    }
    void sample_waits() {
        for (const auto& wait : waits_) {
            float ms;
            check(hipEventElapsedTime(&ms, wait[0], wait[1]), "measure Prefill KV wait");
            wait_ms_ += ms;
        }
    }
    void report() const {
        if (waits_.empty()) return;
        const auto block = kernels::kv_block_bytes(shapes_, kernels::kKvInt8);
        std::fprintf(stderr, "Prefill KV: H2D %llu bytes, D2H %llu bytes, layer input wait %.3f ms\n",
                     static_cast<unsigned long long>(read_pages_ * block), static_cast<unsigned long long>(write_pages_ * block), wait_ms_);
    }

private:
    int64_t page_end(int64_t cells) const { return (cells + shapes_.page_size - 1) / shapes_.page_size; }
    struct Buffer {
        kernels::QsaAttnPools pools;
        hipEvent_t ready = nullptr, release = nullptr;
    };
    kernels::QsaShapes shapes_;
    int64_t pages_;
    state::Int8KvLayout layout_;
    hipStream_t compute_ = nullptr, copy_ = nullptr;
    std::array<Buffer, 2> buffers_;
    std::vector<std::array<hipEvent_t, 2>> waits_;
    uint64_t read_pages_ = 0, write_pages_ = 0;
    double wait_ms_ = 0;
};

}  // namespace

uint64_t max_chunk_loan_bytes(const core::ModelGeometry& g, int64_t capacity, bool streamed) {
    const auto s = core::qsa_shapes(g);
    const auto pages = streamed ? (capacity + s.page_size - 1) / s.page_size : 0;
    return ChunkWorkspace(g, std::min<int64_t>(capacity, 8192), capacity, capacity).bytes() +
           KvStaging::storage_bytes(state::Int8KvLayout(s, pages), pages);
}

std::vector<float> run_chunk_major(std::span<const int32_t> tokens, const model::qwen4::ModelView& m,
                                    state::ResidentSequence& sequence, core::ArenaExpertSource& source,
                                    core::ExpertCache& cache, void* compute, backend::hip::GemmBinding* gemm_binding, bool kv_timing,
                                    model::qwen4::TargetTaps taps, int64_t first_tap, bool return_logits,
                                    const std::function<bool(int64_t)>& stop_after_chunk,
                                    std::span<const model::qwen4::ImageInput> images, int64_t split_at) {
    using namespace model::qwen4;
    const auto& g = m.geometry;
    const auto capacity = sequence.capacity();
    const auto stream = static_cast<hipStream_t>(compute);
    const auto shapes = core::qsa_shapes(g);
    const int64_t total = tokens.size();
    const int64_t start = sequence.committed();
    if (!total || total > capacity - start) throw std::invalid_argument("Prefill rows do not fit the sequence");
    const auto stage_pages = sequence.streamed() ? (start + total + shapes.page_size - 1) / shapes.page_size : 0;
    const int64_t num_chunks = (total + 8191) / 8192;
    const int64_t chunk_rows = (total + num_chunks - 1) / num_chunks;
    executor::ChunkWorkspace workspace(g, chunk_rows, capacity, start + total);
    const auto& expert_layout = kernels::cpu::expert_layout();
    std::vector<executor::ExpertSlotBacking> backing(cache.slots());
    for (int64_t layer = 0; layer < g.n_layers; ++layer)
        for (int64_t expert = 0; expert < g.n_expert; ++expert) {
            const auto slot = cache.slot_of(layer, expert);
            if (slot < 0) throw std::runtime_error("resident expert cache is not ready");
            backing[slot] = {source.blob_at(layer, expert), static_cast<int64_t>(expert_layout.blob_bytes(layer))};
        }
    // Both prompt temporaries and the KV buffers use the same loan. Declare
    // staging after the loan so its copies drain before the slots are refilled.
    const auto stage_bytes = KvStaging::storage_bytes(state::Int8KvLayout(shapes, stage_pages), stage_pages);
    executor::ExpertSlotLoan loan(cache, backing, workspace.bytes() + stage_bytes, stream);
    KvStaging stage(shapes, stage_pages, g.n_qsa_layers(), kv_timing);
    stage.bind(static_cast<uint8_t*>(loan.base()) + workspace.bytes(), stream);
    diagnostics::TraceOperators trace(m.trace_operators, "prefill");
    ops::Projection gemm(gemm_binding);
    auto chunk = workspace.bind(loan.base(), loan.capacity(), stream, gemm);
    auto qsa = workspace.qsa(loan.base());
    auto moe = workspace.moe(loan.base());
    executor::ChunkExperts grouped(g, chunk_rows, expert_layout, source, cache, loan.resident_slots(), stream);
    grouped.initialize(moe);
    auto* device_tokens = workspace.tokens(loan.base());
    auto* embedding = workspace.embedding(loan.base());
    std::vector<int32_t> steps(chunk_rows * kernels::kStepCount);
    std::vector<uint32_t> ple_rows(chunk_rows * kernels::PLE_N_HEADS);
    std::vector<float> ple_host(chunk_rows * g.n_embd);
    struct Drain {
        hipStream_t stream;
        ~Drain() { (void) hipStreamSynchronize(stream); }
    } drain{stream};

    const float* final_residual = nullptr;
    for (int64_t offset = 0; offset < total;) {
        const auto pos = start + offset;
        auto rows = std::min(chunk_rows, total - offset);
        if (split_at > pos) rows = std::min(rows, split_at - pos);
        const auto batch = tokens.subspan(offset, rows);
        if (stage_pages) stage.load(0, sequence.qsa(0).host_cpu, pos);
        check(hipMemcpyAsync(device_tokens, batch.data(), rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload tokens");
        m.embed.gather_dev(device_tokens, rows, embedding, stream);
        if (!images.empty()) overlay_embeddings(embedding, pos, rows, g.n_embd, images, stream);
        prefill::gr_broadcast(embedding, chunk.residual, rows, stream);
        for (int64_t t = 0; t < rows; ++t) kernels::qsa_step_fill(steps.data() + t * kernels::kStepCount, pos + t, shapes);
        check(hipMemcpyAsync(qsa.steps, steps.data(), rows * kernels::kStepCount * sizeof(int32_t), hipMemcpyHostToDevice, stream),
              "upload QSA positions");
        const auto tap_start = std::min(rows, std::max<int64_t>(0, first_tap - pos));
        auto chunk_taps = taps;
        if (taps.rows && tap_start < rows)
            chunk_taps.rows += (pos + tap_start - first_tap)*taps.layers.size()*g.n_embd;
        else chunk_taps.rows = nullptr;
        int64_t qsa_ordinal = 0, gdn_ordinal = 0;
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            trace.layer(layer);
            if (gemm_binding) gemm.trace_layer(layer);
            if (layer == 1) {
                std::string err;
                int32_t prev[2] = {sequence.ple_previous()[0], sequence.ple_previous()[1]};
                for (int64_t t = 0; t < rows; ++t) {
                    kernels::ngram_rows(batch.data() + t, prev, 1, m.ple_constants, ple_rows.data() + t * kernels::PLE_N_HEADS);
                    prev[0] = prev[1];
                    prev[1] = batch[t];
                }
                if (!m.ple.gather_batch(ple_rows.data(), rows, ple_host.data(), err)) throw std::runtime_error(err);
                check(hipMemcpyAsync(embedding, ple_host.data(), rows * g.n_embd * sizeof(float), hipMemcpyHostToDevice, stream),
                      "upload PLE rows");
                ple_chunk(m.ple_weights, g, rows, embedding, sequence.ple_history(), chunk, gemm);
            }
            const auto& weights = *m.weights.qwen4_layer(layer);
            if (core::is_qsa_layer(g, layer)) {
                const auto state = sequence.qsa(qsa_ordinal);
                const kernels::QsaAttnPools* input = nullptr;
                if (stage_pages) {
                    if (qsa_ordinal + 1 < g.n_qsa_layers())
                        stage.load(qsa_ordinal + 1, sequence.qsa(qsa_ordinal + 1).host_cpu, pos);
                    input = &stage.consume(qsa_ordinal);
                }
                const bool fixture_chunk = m.qsa_fixture_last ? offset + rows == total : pos == 0;
                const auto fixture = fixture_chunk && layer == m.qsa_fixture_layer ? m.qsa_fixture : std::string_view{};
                qsa_attention_half(weights, g, pos, rows, capacity, state, m.rope, chunk, qsa, gemm,
                                   input, fixture, /*prepare_moe_norm=*/true);
                if (stage_pages) stage.save(qsa_ordinal, state.host_cpu, pos, rows);
                ++qsa_ordinal;
            } else {
                gdn_attention_half(weights, g, rows, sequence.gdn(gdn_ordinal), sequence.convolution(gdn_ordinal),
                                   chunk, gemm, /*prepare_moe_norm=*/true);
                ++gdn_ordinal;
            }
            if (chunk_taps.rows) chunk_taps.capture(layer, true, chunk.mixed + tap_start*g.n_embd,
                                                    g.n_embd, 1, rows-tap_start, stream);
            const auto moe_fixture = pos == 0 && layer == m.moe_fixture_layer ? m.moe_fixture : std::string_view{};
            grouped.run(layer, weights, m.experts[layer], rows, chunk, moe, gemm, moe_fixture);
            if (chunk_taps.rows) chunk_taps.capture(layer, false, chunk.residual + tap_start*g.hc_dim(),
                                                    g.n_embd, g.hc, rows-tap_start, stream);
        }
        stage.join();
        check(hipStreamSynchronize(stream), "complete the prompt chunk");
        stage.sample_waits();
        sequence.publish(batch);
        final_residual = chunk.residual + (rows - 1) * g.hc_dim();
        offset += rows;
        if (stop_after_chunk && stop_after_chunk(sequence.committed())) {
            loan.return_slots();
            return {};
        }
    }
    stage.report();
    if (!return_logits) {
        loan.return_slots();
        return {};
    }
    const auto head_bytes = prefill_head_scratch_bytes(g);
    // The final HC read may reuse the idle projection region. A short
    // chunk may need a separate small region for this single output row.
    float* head_scratch = chunk.qkv;
    std::unique_ptr<core::DeviceArena> short_head;
    if (head_bytes > static_cast<uint64_t>(g.ssm_conv_channels * chunk_rows) * sizeof(float)) {
        short_head = std::make_unique<core::DeviceArena>(head_bytes);
        head_scratch = static_cast<float*>(short_head->base());
    }
    prefill_head_mix(m.head_weights, g, final_residual, head_scratch, chunk.mixed, chunk.inject, stream);
    core::DeviceArena logits_device(g.n_vocab * sizeof(float));
    auto* logits = static_cast<float*>(logits_device.base());
    std::string err;
    if (!m.head.run(chunk.mixed, logits, stream, err)) throw std::runtime_error(err);
    std::vector<float> result(g.n_vocab);
    check(hipMemcpyAsync(result.data(), logits, result.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read prompt logits");
    check(hipStreamSynchronize(stream), "complete prompt output projection");
    loan.return_slots();
    return result;
}

}  // namespace strata::executor

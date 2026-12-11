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

static std::vector<float> execute_prefill(std::span<const int32_t> tokens, const model::qwen4::ModelView& m,
                                    state::ResidentSequence& sequence, core::ArenaExpertSource& source,
                                    core::ExpertCache& cache, void* compute, backend::hip::GemmBinding* gemm_binding, bool kv_timing,
                                    model::qwen4::TargetTaps taps, int64_t first_tap, bool return_logits,
                                    const std::function<bool(int64_t)>& stop_after_chunk,
                                    std::span<const model::qwen4::ImageInput> images, int64_t split_at,
                                    std::span<const PrefillItem> items) {
    using namespace model::qwen4;
    const auto& g = m.geometry;
    auto capacity = sequence.capacity();
    const auto stream = static_cast<hipStream_t>(compute);
    const auto shapes = core::qsa_shapes(g);
    int64_t total = tokens.size();
    const int64_t start = sequence.committed();
    auto prompt_end = start + total;
    const auto pages = [&](int64_t end) { return (end + shapes.page_size - 1) / shapes.page_size; };
    const auto resident = [](const PrefillItem& item) {
        const auto& seq = *item.sequence;
        return seq.streamed() && seq.committed()+static_cast<int64_t>(item.tokens.size()) <= seq.resident_cells();
    };
    int64_t stage_pages = sequence.streamed() ? pages(prompt_end) : 0;
    if (items.empty()) {
        if (!total || prompt_end > capacity) throw std::invalid_argument("Prefill rows do not fit the sequence");
    } else {
        stage_pages = 0;
        for (const auto& item : items) {
            const auto end = item.sequence->committed() + static_cast<int64_t>(item.tokens.size());
            if (item.tokens.empty() || end > item.sequence->capacity())
                throw std::invalid_argument("Prefill rows do not fit the batch sequence");
            total += item.tokens.size();
            capacity = std::max(capacity, item.sequence->capacity());
            prompt_end = std::max(prompt_end, end);
            if (item.sequence->streamed() && !resident(item)) stage_pages = std::max(stage_pages, pages(end));
        }
        if (total > 8192) throw std::invalid_argument("Prefill batch exceeds chunk width");
        capacity = std::max(capacity, total);
        prompt_end = std::max(prompt_end, total);
    }
    const int64_t num_chunks = (total + 8191) / 8192;
    const int64_t chunk_rows = (total + num_chunks - 1) / num_chunks;
    executor::ChunkWorkspace workspace(g, chunk_rows, capacity, prompt_end);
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
    const auto streamed = items.empty() ? int64_t(sequence.streamed()) :
        std::count_if(items.begin(), items.end(), [&](const auto& item) { return item.sequence->streamed() && !resident(item); });
    KvStaging stage(shapes, stage_pages, g.n_qsa_layers()*streamed, kv_timing);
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

    if (!items.empty()) {
        diagnostics::operator_dispatch("prefill batch requests=%zu rows=%lld", items.size(), (long long) total);
        const auto n = g.n_embd, d = g.hc_dim();
        int64_t off = 0;
        uint64_t resident_h2d = 0, resident_d2h = 0;
        for (const auto& item : items) {
            if (resident(item)) resident_h2d += item.sequence->prepare_resident_prefill(shapes, stream);
            const auto pos = item.sequence->committed();
            check(hipMemcpyAsync(device_tokens+off, item.tokens.data(), item.tokens.size_bytes(), hipMemcpyHostToDevice, stream),
                  "upload packed Prefill tokens");
            int32_t prev[2] = {item.sequence->ple_previous()[0], item.sequence->ple_previous()[1]};
            for (int64_t t = 0; t < static_cast<int64_t>(item.tokens.size()); ++t) {
                kernels::qsa_step_fill(steps.data() + (off+t)*kernels::kStepCount, pos+t, shapes);
                kernels::ngram_rows(item.tokens.data()+t, prev, 1, m.ple_constants, ple_rows.data()+(off+t)*kernels::PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = item.tokens[t];
            }
            off += item.tokens.size();
        }
        m.embed.gather_dev(device_tokens, total, embedding, stream);
        off = 0;
        for (const auto& item : items) {
            overlay_embeddings(embedding+off*n, item.sequence->committed(), item.tokens.size(), n, item.images, stream);
            off += item.tokens.size();
        }
        prefill::gr_broadcast(embedding, chunk.residual, total, stream);
        check(hipMemcpyAsync(qsa.steps, steps.data(), steps.size()*sizeof(int32_t), hipMemcpyHostToDevice, stream),
              "upload packed Prefill positions");
        std::string error;
        if (!m.ple.gather_batch(ple_rows.data(), total, ple_host.data(), error)) throw std::runtime_error(error);
        check(hipMemcpyAsync(embedding, ple_host.data(), ple_host.size()*sizeof(float), hipMemcpyHostToDevice, stream),
              "upload packed Prefill PLE rows");
        int64_t staged = 0;
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            trace.layer(layer);
            if (gemm_binding) gemm.trace_layer(layer);
            const auto& weights = *m.weights.qwen4_layer(layer);
            const auto ordinal = layer/g.qsa_interval;
            bool norm_ready = true;
            off = 0;
            for (const auto& item : items) {
                auto& seq = *item.sequence;
                const auto pos = seq.committed();
                const int64_t rows = item.tokens.size();
                const RotaryBinding rotary(item.rotary_positions);
                auto local = chunk;  // All lanes share transient attention scratch except the packed outputs.
                local.residual += off*d;
                local.row_scale += off*g.hc;
                local.normalized += off*d;
                if (layer == 1) ple_chunk(m.ple_weights, g, rows, embedding+off*n, seq.ple_history(), local, gemm);
                if (core::is_qsa_layer(g, layer)) {
                    const auto state = seq.qsa(ordinal);
                    const kernels::QsaAttnPools* input = nullptr;
                    if (seq.streamed() && !resident(item)) {
                        stage.load(staged, state.host_cpu, pos);
                        input = &stage.consume(staged);
                    }
                    auto local_qsa = qsa;
                    local_qsa.steps += off*kernels::kStepCount;
                    qsa_attention_half(weights, g, pos, rows, seq.capacity(), state, m.rope, local, local_qsa, gemm, input, {}, true);
                    if (input) stage.save(staged++, state.host_cpu, pos, rows);
                    else if (resident(item)) {
                        const auto first = pos/shapes.page_size, end = pages(pos+rows);
                        kernels::kv_unstage_to_host(state.pools(), state.host_cpu, kernels::kKvInt8, first, end, shapes, stream);
                        resident_d2h += (end-first)*kernels::kv_block_bytes(shapes, kernels::kKvInt8);
                    }
                } else {
                    const auto recurrent = layer-ordinal;
                    gdn_attention_half(weights, g, rows, seq.gdn(recurrent), seq.convolution(recurrent), local, gemm, true);
                }
                norm_ready &= local.moe_norm_ready;
                const auto skip = std::max<int64_t>(0, item.first_tap-pos);
                if (item.taps.rows && skip < rows) {
                    auto taps = item.taps;
                    taps.rows += (pos+skip-item.first_tap)*taps.layers.size()*n;
                    taps.capture(layer, true, local.mixed+skip*n, n, 1, rows-skip, stream);
                }
                off += rows;
            }
            chunk.moe_norm_ready = norm_ready;
            grouped.run(layer, weights, m.experts[layer], total, chunk, moe, gemm, {});
            off = 0;
            for (const auto& item : items) {
                const auto pos = item.sequence->committed();
                const int64_t rows = item.tokens.size();
                const auto skip = std::max<int64_t>(0, item.first_tap-pos);
                if (item.taps.rows && skip < rows) {
                    auto taps = item.taps;
                    taps.rows += (pos+skip-item.first_tap)*taps.layers.size()*n;
                    taps.capture(layer, false, chunk.residual+(off+skip)*d, n, g.hc, rows-skip, stream);
                }
                off += rows;
            }
        }
        stage.join();
        check(hipStreamSynchronize(stream), "finish packed Prefill");
        stage.sample_waits();
        stage.report();
        if (kv_timing && (resident_h2d || resident_d2h))
            std::fprintf(stderr, "Prefill KV: H2D %llu bytes, D2H %llu bytes, layer input wait 0.000 ms (resident prefix)\n",
                         (unsigned long long)resident_h2d, (unsigned long long)resident_d2h);
        loan.return_slots();
        for (const auto& item : items) {
            if (resident(item)) item.sequence->publish_resident_prefill(item.tokens);
            else item.sequence->publish(item.tokens);
        }
        return {};
    }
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

std::vector<float> run_chunk_major(std::span<const int32_t> tokens, const model::qwen4::ModelView& model,
                                   state::ResidentSequence& sequence, core::ArenaExpertSource& source,
                                   core::ExpertCache& cache, void* stream, backend::hip::GemmBinding* gemm,
                                   bool kv_timing, model::qwen4::TargetTaps taps, int64_t first_tap, bool return_logits,
                                   const std::function<bool(int64_t)>& progress,
                                   std::span<const model::qwen4::ImageInput> images, int64_t split_at) {
    return execute_prefill(tokens, model, sequence, source, cache, stream, gemm, kv_timing,
                           taps, first_tap, return_logits, progress, images, split_at, {});
}

void run_prefill_batch(std::span<const PrefillItem> items, const model::qwen4::ModelView& model,
                       core::ArenaExpertSource& source, core::ExpertCache& cache, void* stream,
                       backend::hip::GemmBinding* gemm, bool kv_timing) {
    if (items.empty()) return;
    execute_prefill({}, model, *items.front().sequence, source, cache, stream, gemm, kv_timing,
                    {}, 0, false, {}, {}, 0, items);
}

}  // namespace strata::executor

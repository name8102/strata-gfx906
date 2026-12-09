#include "strata/executor/window/executor.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/model/qwen4/model_view.hpp"
#include "strata/model/qwen4/window.hpp"
#include "strata/prefill/kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::executor {
namespace {
using namespace model::qwen4;

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

struct Buffers {
    WindowRow row;
    float *embedding, *logits;
    int32_t* residency;
    unsigned long long* offsets;
    uint64_t bytes;
};

Buffers bind(const core::ModelGeometry& g, int64_t capacity, int64_t slots, void* base = nullptr) {
    const auto s = core::qsa_shapes(g);
    const auto d = g.hc_dim(), n = g.n_embd, k = g.n_expert_used;
    const auto wide = std::max({d, g.ssm_conv_channels, 2 * s.n_head * s.head_dim});
    const auto value = std::max({d, g.ssm_value_dim, s.n_head * s.head_dim});
    const auto max_score = std::max(g.n_expert, capacity / s.idx_block + 2);
    const auto select = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
    const auto act_cols = std::max({n, g.ssm_value_dim, s.n_head * s.head_dim});
    uint64_t used = 0;
    const auto take = [&]<class T>(uint64_t elements) -> T* {
        auto* ptr = base ? reinterpret_cast<T*>(static_cast<uint8_t*>(base) + used) : nullptr;
        used = (used + elements * sizeof(T) + 255) & ~255ull;
        return ptr;
    };
    const auto f = [&](uint64_t size) { return take.operator()<float>(size); };
    const auto i = [&](uint64_t size) { return take.operator()<int32_t>(size); };
    const auto b = [&](uint64_t size) { return take.operator()<uint8_t>(size); };
    WindowRow row{f(d), f(n), f(d), f(g.hc_lr), f(g.hc), f(g.hc), f(n),
                  f(wide), f(wide), f(wide), f(value), f(value), f(g.ssm_v_heads), f(g.ssm_v_heads),
                  f(s.idx_dim), f(s.idx_n_head * s.idx_dim), f(max_score), f(n), f(k * n),
                  b(act_cols / 32 * 36), b(n / 32 * 36),
                  b(kernels::native_expert_scratch_bytes(k, g.n_ff)),
                  i(kernels::kStepCount), i(std::max(s.n_head, s.idx_n_head)), i(1), i(select), i(k), i(8 * k + 16),
                  f(k), f(kernels::qsa_decode_attn_scratch_floats(select, s)), select};
    Buffers out{row, f(n), f(g.n_vocab), i(g.n_layers * g.n_expert), take.operator()<unsigned long long>(slots), used};
    return out;
}

}  // namespace

struct WindowExecutor::Impl {
    core::ModelGeometry g;
    hipStream_t stream;
    core::DeviceArena arena;
    Buffers b;
    const uint8_t* expert_base;
    std::vector<float> embedding, logits;
    std::vector<int32_t> positions;

    Impl(const core::ModelGeometry& geometry, int64_t capacity, core::ExpertCache& cache, void* compute)
        : g(geometry), stream(static_cast<hipStream_t>(compute)), arena(bind(g, capacity, cache.slots()).bytes),
          b(bind(g, capacity, cache.slots(), arena.base())), expert_base(cache.device_slot(0)),
          embedding(g.n_embd), logits(g.n_vocab), positions(std::max(g.n_head, g.idx_q_heads)) {
        kernels::shared_expert_set_native_bf16(true);
        if (g.n_expert != 256 || g.n_expert_used != 8 || !kernels::route_and_plan_256x8_supported())
            throw std::runtime_error("this Window requires the gfx906 256-by-8 resident Router");
        std::vector<int32_t> residency(g.n_layers * g.n_expert);
        for (int64_t layer = 0; layer < g.n_layers; ++layer)
            for (int64_t expert = 0; expert < g.n_expert; ++expert) {
                const auto slot = cache.slot_of(layer, expert);
                if (slot < 0) throw std::runtime_error("Window requires every expert slot to be resident");
                residency[layer * g.n_expert + expert] = slot;
            }
        std::vector<unsigned long long> offsets(cache.slots());
        for (int64_t i = 0; i < cache.slots(); ++i) offsets[i] = cache.slot_offset(i);
        int32_t one = 1;
        check(hipMemcpy(b.residency, residency.data(), residency.size() * sizeof(int32_t), hipMemcpyHostToDevice),
              "bind resident Window plan");
        check(hipMemcpy(b.offsets, offsets.data(), offsets.size() * sizeof(unsigned long long), hipMemcpyHostToDevice),
              "bind expert slot offsets");
        check(hipMemcpy(b.row.keep, &one, sizeof(one), hipMemcpyHostToDevice), "bind T=1 commit count");
    }
};

WindowExecutor::WindowExecutor(const core::ModelGeometry& g, int64_t capacity, core::ExpertCache& experts, void* compute)
    : impl_(std::make_unique<Impl>(g, capacity, experts, compute)) {}
WindowExecutor::~WindowExecutor() = default;

std::span<const float> WindowExecutor::append(int32_t token, const ModelView& model, state::ResidentSequence& sequence) {
    using namespace kernels;
    auto& m = *impl_;
    auto& x = m.b.row;
    const auto& g = m.g;
    const auto pos = sequence.committed();
    if (pos >= sequence.capacity() || token < 0 || token >= g.n_vocab)
        throw std::invalid_argument("invalid token or position for T=1 Window");
    int32_t steps[kStepCount];
    qsa_step_fill(steps, pos, core::qsa_shapes(g));
    std::fill(m.positions.begin(), m.positions.end(), pos);
    uint32_t ngrams[PLE_N_HEADS];
    ngram_rows(&token, sequence.ple_previous(), 1, model.ple_constants, ngrams);
    std::string err;
    if (!model.ple.gather_batch(ngrams, 1, m.embedding.data(), err)) throw std::runtime_error(err);
    const auto& layout = cpu::expert_layout();
    try {
        check(hipMemcpyAsync(x.steps, steps, sizeof(steps), hipMemcpyHostToDevice, m.stream), "upload T=1 step");
        check(hipMemcpyAsync(x.positions, m.positions.data(), m.positions.size() * sizeof(int32_t), hipMemcpyHostToDevice, m.stream),
              "upload T=1 positions");
        model.embed.gather_one(token, m.b.embedding, m.stream);
        prefill::gr_broadcast(m.b.embedding, x.residual, 1, m.stream);
        check(hipMemcpyAsync(m.b.embedding, m.embedding.data(), m.embedding.size() * sizeof(float), hipMemcpyHostToDevice, m.stream),
              "upload T=1 PLE row");
        int64_t gdn = 0, qsa = 0;
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            if (layer == 1) window_ple(model.ple_weights, g, m.b.embedding, sequence.ple_history(), x, m.stream);
            const auto& w = *model.weights.qwen4_layer(layer);
            if (core::is_qsa_layer(g, layer))
                window_qsa(w, g, sequence.capacity(), sequence.qsa(qsa++), model.rope, x, m.stream);
            else {
                window_gdn(w, g, sequence.gdn(gdn), sequence.convolution(gdn), x, m.stream);
                ++gdn;
            }
            const auto& f = layout.fmt[layer];
            window_moe(w, g, {m.b.residency + layer * g.n_expert, m.expert_base, m.b.offsets, f.gu_type, f.d_type}, x, m.stream);
        }
        window_head_mix(model.head_weights, g, x.residual, x.norm_scratch, x.low, x.scales, x.mixed, m.stream);
        if (!model.head.run(x.mixed, m.b.logits, m.stream, err)) throw std::runtime_error(err);
        check(hipMemcpyAsync(m.logits.data(), m.b.logits, m.logits.size() * sizeof(float), hipMemcpyDeviceToHost, m.stream),
              "read T=1 logits");
        check(hipStreamSynchronize(m.stream), "commit T=1 Window");
    } catch (...) {
        (void) hipStreamSynchronize(m.stream);
        throw;
    }
    sequence.publish(std::span(&token, 1));
    return m.logits;
}

}  // namespace strata::executor

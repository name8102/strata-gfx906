// Sequence arena layout and reset.
#include "strata/core/session.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/ngram.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif

#include <algorithm>

namespace strata::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

/// The floats one GDN layer's recurrent + conv state needs.  `gdn_buffers_bytes` carves them for ONE layer and
/// `GdnBuffers::state`/`conv_state` point INTO that carve, so a session with 36 GDN layers has to give each one
/// its own - they cannot share, because the recurrence is the whole point.
uint64_t gdn_state_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}

uint64_t ple_hist_bytes() {
    return (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
}

struct SessionArenaLayout {
    int64_t lo, hi, qsa_first, qsa_count, qsa_entries, gdn_first, gdn_count;
    uint64_t gdn_state, qsa_state, moe, block, ple_hist;
    uint64_t qsa_primary_bytes, qsa_shared_bytes, arena_bytes;
};

SessionArenaLayout session_layout(const ModelGeometry& g, int64_t cells, int64_t k, int64_t lo, int64_t hi) {
    SessionArenaLayout l{};
    l.lo = std::max<int64_t>(lo, 0);
    l.hi = hi < 0 ? g.n_layers : std::min(hi, g.n_layers);
    const int64_t interval = std::max<int64_t>(g.qsa_interval, 1);
    l.qsa_first = l.lo / interval;
    const int64_t qsa_in_range = std::max<int64_t>(l.hi / interval - l.qsa_first, 0);
    l.qsa_count = std::max<int64_t>(qsa_in_range, g.n_qsa_layers() > 0 ? 1 : 0);
    l.gdn_first = l.lo - l.qsa_first;
    l.gdn_count = std::max<int64_t>(l.hi - l.lo - qsa_in_range, 0);
#ifdef STRATA_WITH_LOOP
    const int64_t extra_qsa = strata::kernels::loop_extra_qsa_slots(l.lo, l.hi, interval);
    l.qsa_count += extra_qsa;
    l.gdn_count += strata::kernels::loop_extra_gdn_slots(l.lo, l.hi, interval);
    l.qsa_entries = std::max<int64_t>(g.n_qsa_layers() + extra_qsa, l.qsa_first + l.qsa_count);
#else
    l.qsa_entries = g.n_qsa_layers();
#endif
    uint64_t used = 0;
    const auto slice = [&](uint64_t bytes) {
        const uint64_t offset = used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return offset;
    };
    l.gdn_state = slice((uint64_t) l.gdn_count * gdn_state_floats(g) * sizeof(float));
    // The first allocated QSA layer owns the shared RoPE table.
    if (l.qsa_count > 0) {
        l.qsa_primary_bytes = qsa_state_bytes(g, cells, true);
        l.qsa_shared_bytes = qsa_state_bytes(g, cells, false);
    }
    l.qsa_state = slice(l.qsa_count > 0 ? l.qsa_primary_bytes + (uint64_t) (l.qsa_count - 1) * l.qsa_shared_bytes : 0);
    l.moe = slice(moe_buffers_bytes(g, k));
    l.block = slice(block_buffers_bytes(g));
    l.ple_hist = slice(ple_hist_bytes());
    l.arena_bytes = used;
    return l;
}

}  // namespace

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    return session_layout(g, max_cells, k, layer_lo, layer_hi).arena_bytes;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi) {
    const auto l = session_layout(g, max_cells, k, layer_lo, layer_hi);
    auto* p = static_cast<uint8_t*>(base);
    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = l.lo;
    s.layer_hi = l.hi;
    s.qsa_ord0 = l.qsa_first;
    s.qsa_alloc = l.qsa_count;
    s.gdn_ord0 = l.gdn_first;
    s.gdn_alloc = l.gdn_count;
    s.gdn_state = reinterpret_cast<float*>(p + l.gdn_state);
    s.qsa_state_arena = p + l.qsa_state;
    s.moe_arena = p + l.moe;
    s.block_arena = p + l.block;
    s.ple_hist = reinterpret_cast<float*>(p + l.ple_hist);

    s.qsa_states = new QsaState[(size_t) l.qsa_entries]();
    auto* qp = p + l.qsa_state;
    for (int64_t j = 0; j < l.qsa_count; ++j) {
        if (qsa_state_init(g, max_cells, qp, s.qsa_states[l.qsa_first + j],
                           j == 0 ? nullptr : &s.qsa_states[l.qsa_first]) == 0)
            return 0;
        qp += j == 0 ? l.qsa_primary_bytes : l.qsa_shared_bytes;
    }
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    block_buffers_init(g, s.block_arena, s.block);
    return l.arena_bytes;
}

void session_release(SessionState& s) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[j].owns_rope) {
            strata::kernels::rope_table_release(s.qsa_states[j].cos_tab);
            s.qsa_states[j].owns_rope = false;
        }
}

#if defined(STRATA_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
void window_reset(const strata::core::SessionState* ss);   // metal/src/engine/window.cpp: that session's running state (the main one or a batch slot's) back to a new sequence's
}  // namespace strata::metal_engine
namespace strata::core {
#endif

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
#if defined(STRATA_GPU_METAL)
    // the running state lives in the Metal decode window; the session's own device buffers are not read there
    (void) g; (void) R_init; (void) stream;
    strata::metal_engine::window_reset(&s);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    return;
#endif
    cudaStream_t cs = (cudaStream_t) stream;
    // the residual: `hc` copies of the one vector a caller hands in.  A real sequence's first token is the
    // embedding broadcast to every stream, which is the reference's own initial condition.
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            cudaMemcpyAsync(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            cudaMemcpyDeviceToDevice, cs);
    } else {
        cudaMemsetAsync(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs);
    }
    // every owned GDN layer's recurrence and conv history
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    // and every owned QSA layer's cache and indexer
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

}  // namespace strata::core

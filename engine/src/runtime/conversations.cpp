#include "conversations.hpp"

#include "dflash2.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/state/resident_sequence.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::runtime {
namespace {
using namespace core;

constexpr uint64_t ram_floor = 512ull << 20;

using model::qwen4::ImageGrid;

std::vector<ConversationImageKey> keys(std::span<const ImageGrid> grids, int64_t upto) {
    std::vector<ConversationImageKey> out;
    for (const auto& grid : grids) {
        if (grid.start >= upto) break;
        out.push_back({grid.start, grid.key});
    }
    return out;
}

std::vector<int32_t> grid_values(std::span<const ImageGrid> grids, int64_t upto) {
    std::vector<int32_t> values;
    for (const auto& grid : grids) {
        if (grid.start >= upto) break;
        values.push_back(grid.width);
        values.push_back(grid.height);
    }
    return values;
}

// Bind only the committed buffers. The codec does not own their storage or
// the execution resources that use it.
struct SnapshotView {
    explicit SnapshotView(state::ResidentSequence& seq, const ModelGeometry& g) : layers(g.n_qsa_layers()) {
        session.max_cells = seq.capacity();
        session.gdn_alloc = g.n_gdn_layers();
        session.gdn_state = session.gdn_alloc ? seq.gdn(0) : nullptr;
        session.ple_hist = seq.ple_history();
        session.qsa_alloc = layers.size();
        session.qsa_states = layers.data();
        session.layer_hi = g.n_layers;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto st = seq.qsa(i);
            auto& q = layers[i];
            q.kv_int8 = true;
            q.k_q = st.k;
            q.v_q = st.v;
            q.k_scale = st.k_scale;
            q.v_scale = st.v_scale;
            q.page_table = st.map.page_table;
            q.n_pages = st.map.n_blocks;
            q.n_slots = st.map.n_slots;
            q.max_cells = seq.capacity();
            q.map = st.map;
            q.kv_mode = seq.streamed() ? 1 : 0;
            // Snapshot host copies operate on CPU addresses, not kernel aliases.
            q.host = st.host_cpu;
            q.snapshot_host_cpu = seq.streamed();
            q.idx_tail = st.index_tail;
            q.idx_dead = st.index_dead;
            q.idx_pooled = st.index_pooled;
            q.idx_pooled_rows = st.index_rows;
            q.idx_block_pos = st.index_position;
        }
    }
    std::vector<QsaState> layers;
    SequenceState session;
};

std::vector<ImageGrid> validate_image(const SavedConversation& image, const ModelGeometry& g, int64_t capacity) {
    if (!image.stage_images.empty() || image.checkpoints.size() > 1 || image.cvec ||
        image.image_grid.size() != 2*image.live.imgs.size() ||
        std::any_of(image.live.ids.begin(), image.live.ids.end(), [&](int32_t id) { return id < 0 || id >= g.n_vocab; }))
        throw std::runtime_error("snapshot does not contain a valid Workstation sequence");
    std::vector<ImageGrid> grids;
    int64_t end = 0;
    for (size_t i = 0; i < image.live.imgs.size(); ++i) {
        const auto [start, key] = image.live.imgs[i];
        if (start < end || start >= static_cast<int64_t>(image.live.ids.size()))
            throw std::runtime_error("invalid image position in snapshot");
        const ImageGrid grid{static_cast<int32_t>(start), image.image_grid[2*i], image.image_grid[2*i+1], key};
        if (grid.width <= 0 || grid.height <= 0 || grid.end() > capacity)
            throw std::runtime_error("invalid image grid in snapshot");
        end = grid.end();
        const auto limit = std::min<int64_t>(end, image.live.ids.size());
        if (!std::all_of(image.live.ids.begin()+start, image.live.ids.begin()+limit,
                         [](int32_t id) { return id == model::qwen4::image_pad; }))
            throw std::runtime_error("snapshot image rows do not match its tokens");
        grids.push_back(grid);
    }
    return grids;
}

}  // namespace

ConversationStore::ConversationStore(uint64_t budget, std::vector<core::SessionModelFile> inputs,
                                     const kernels::RopeScaling& rope, Dflash2Decoder* draft, bool kv_stats)
    : cache_(budget, 16), inputs_(std::move(inputs)), draft_(draft), kv_stats_(kv_stats) {
    core::SessionConfig config;
    config.engine_version = "workstation-runtime-state-1";
    config.backend = "hip";
    config.kv = "int8";
    config.rope = {static_cast<int64_t>(rope.type), rope.freq_base, rope.factor, rope.freq_scale(), rope.orig_ctx,
                   rope.ext_factor, rope.attn_factor, rope.beta_fast, rope.beta_slow};
    config_key_ = core::session_config_fingerprint(config);
}

const core::SessionFileIdentity& ConversationStore::identity() {
    if (!identity_) {
        std::string err;
        uint64_t model_key;
        if (!core::session_model_fingerprint(inputs_, model_key, err)) throw std::runtime_error(err);
        identity_ = core::SessionFileIdentity{model_key, config_key_};
    }
    return *identity_;
}

void ConversationStore::checkpoint(state::ResidentSequence& seq, const core::ModelGeometry& g) {
    if (!checkpoints_.empty() && checkpoints_.back().ids.size() == seq.tokens().size()) return;
    SnapshotView binding(seq, g);
    core::ConversationCheckpoint cp;
    const auto ids = seq.tokens();
    cp.ids.assign(ids.begin(), ids.end());
    cp.imgs = keys(images, seq.committed());
    std::string err;
    if (!conversation_checkpoint_save(cp, binding.session, g, err)) throw std::runtime_error(err);
    conversation_checkpoint_join(cp.gdn.data());
    checkpoints_.clear();
    checkpoints_.push_back(std::move(cp));
}

bool ConversationStore::select(state::ResidentSequence& seq, const core::ModelGeometry& g,
                               const std::vector<int32_t>& prompt, std::span<const ImageGrid> grids) {
    const auto live = seq.tokens();
    const auto live_keys = keys(images, seq.committed());
    const auto request_keys = keys(grids, prompt.size());
    const bool extends_live = !live.empty() && live.size() <= prompt.size() &&
                              std::equal(live.begin(), live.end(), prompt.begin()) && live_keys == keys(grids, seq.committed());
    auto best = cache_.best(prompt, request_keys, false,
#ifdef STRATA_WITH_LOOP
                                  0,
#endif
                                  true);
    if (!best.live && best.tokens == static_cast<int64_t>(prompt.size())) best = {};
    if (extends_live && best.tokens <= seq.committed()) return true;
    SnapshotView binding(seq, g);
    auto& ss = binding.session;
    std::string err;
    if (!checkpoints_.empty()) {
        const auto& cp = checkpoints_.back();
        const auto prefix = conversation_prefix(cp, prompt, request_keys, false);
        if (prefix > 0 && prefix >= best.tokens) {
            if (!conversation_checkpoint_restore(cp, ss, g, err)) throw std::runtime_error(err);
            seq.restore_tokens(cp.ids);
            cache_.limit_reuse(prefix);
            next_logits.clear();
            if (draft_) draft_->clear_context();
            return true;
        }
    }
    auto incoming = best.tokens ? cache_.take(best.index) : SavedConversation{};
    if (cache_.enabled() && !live.empty()) {
        std::vector<int32_t> ids(live.begin(), live.end());
        const ConversationView view{ids, live_keys, checkpoints_, false};
        SavedConversation outgoing;
        auto reuse = cache_.take_reuse_for(ids);
        size_t estimate;
        if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, nullptr, estimate, err))
            throw std::runtime_error(err);
        if (draft_ && draft_->has_context(seq.committed())) estimate += draft_->context_image_limit();
        auto grids = grid_values(images, seq.committed());
        estimate += next_logits.capacity() * sizeof(float) + grids.capacity() * sizeof(int32_t);
        const auto additional = estimate - std::min(estimate, reuse.bytes());
        if (conversation_memory_admit(available_host_bytes(), additional, ram_floor) && cache_.make_room(estimate)) {
            const auto start = std::chrono::steady_clock::now();
            size_t kept = 0;
            if (!conversation_snapshot_save(outgoing, view, ss, g, nullptr, err, std::move(reuse), &kept))
                throw std::runtime_error(err);
            if (draft_) outgoing.draft_context = draft_->save_context(seq.committed());
            outgoing.next_logits = std::move(next_logits);
            outgoing.image_grid = std::move(grids);
            const auto bytes = outgoing.bytes();
            if (cache_.put(std::move(outgoing)) && kv_stats_) {
                const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::fprintf(stderr, "RAM park: %zu bytes in %.6f s; %zu retained KV bytes\n", bytes, seconds, kept);
            }
        }
    }
    next_logits.clear();
    checkpoints_.clear();
    if (!best.tokens) return false;
    const auto captured = static_cast<int64_t>(incoming.live.ids.size());
    if (best.live) {
        if (conversation_snapshot_restore(incoming, ss, g, nullptr, err) != ConversationRestore::restored)
            throw std::runtime_error(err);
        seq.restore_tokens(incoming.live.ids);
        if (draft_) draft_->load_context(incoming.draft_context, seq.committed());
        next_logits = std::move(incoming.next_logits);
    } else {
        if (incoming.checkpoints.size() != 1 ||
            conversation_snapshot_restore_prefix(incoming, best.tokens, ss, g, nullptr, err) != ConversationRestore::restored ||
            !conversation_checkpoint_restore(incoming.checkpoints.back(), ss, g, err))
            throw std::runtime_error("cannot restore turn checkpoint: " + err);
        seq.restore_tokens(incoming.checkpoints.back().ids);
        if (draft_) draft_->clear_context();
    }
    checkpoints_ = std::move(incoming.checkpoints);
    cache_.retain(std::move(incoming.kv), captured, {}, std::move(incoming.live.ids));
    cache_.limit_reuse(best.tokens);
    return true;
}

size_t ConversationStore::save(const std::string& path, state::ResidentSequence& seq, const core::ModelGeometry& g) {
    SavedConversation meta;
    std::vector<SessionKvSource> sources;
    const auto live = seq.tokens();
    const std::vector<int32_t> ids(live.begin(), live.end());
    SnapshotView binding(seq, g);
    const auto live_keys = keys(images, seq.committed());
    const ConversationView view{ids, live_keys, checkpoints_, false};
    std::string err;
    if (!conversation_snapshot_sources(meta, sources, view, binding.session, g, nullptr, err))
        throw std::runtime_error(err);
    const auto s = qsa_shapes(g);
    if (const auto tail = seq.committed() % s.page_size) {
        // The existing file stores whole pages. Do not persist padding that
        // may still hold rejected rows or bytes from the previous session.
        for (auto& source : sources) {
            source.read = [read = std::move(source.read), sizes = source.sizes, s, tail]
                          (size_t part, size_t offset, void* dst, size_t bytes) {
                if (!read(part, offset, dst, bytes)) return false;
                if (part == 4) return true; // Indexer, not page data.
                const size_t cell = part < 2 ? s.head_dim : s.head_dim / kernels::KV_Q8_GROUP * sizeof(uint16_t);
                const size_t stride = s.page_size * cell;
                const size_t page = sizes[part] - s.n_head_kv * stride;
                for (int64_t h = 0; h < s.n_head_kv; ++h) {
                    const auto lo = std::max(offset, page + h * stride + tail * cell);
                    const auto hi = std::min(offset + bytes, page + (h + 1) * stride);
                    if (lo < hi) std::fill_n(static_cast<uint8_t*>(dst) + lo - offset, hi - lo, 0);
                }
                return true;
            };
        }
    }
    if (draft_) meta.draft_context = draft_->save_context(seq.committed());
    meta.next_logits = next_logits;
    meta.image_grid = grid_values(images, seq.committed());
    size_t bytes;
    SessionWriteOptions options;
    options.min_free_bytes = 4ull << 30;
    if (!session_file_write(path, meta, sources, identity(), bytes, err, options)) throw std::runtime_error(err);
    return bytes;
}

size_t ConversationStore::restore(const std::string& path, state::ResidentSequence& seq, const core::ModelGeometry& g) {
    SnapshotView binding(seq, g);
    SessionReadLimits limits;
    limits.max_draft_context_bytes = draft_ ? draft_->context_image_limit() : 0;
    limits.next_logits_count = g.n_vocab;
    limits.max_image_grid_values = 2*seq.capacity();
    limits.admit = [](uint64_t bytes, std::string& why) {
        if (conversation_memory_admit(available_host_bytes(), bytes, ram_floor)) return true;
        why = "insufficient RAM for a Workstation snapshot";
        return false;
    };
    SavedConversation image;
    size_t bytes;
    std::string err;
    if (!conversation_session_read_limits(limits, binding.session, g, nullptr, seq.capacity(), 1, err) ||
        !session_file_read(path, identity(), image, bytes, err, limits)) throw std::runtime_error(err);
    auto grids = validate_image(image, g, seq.capacity());
    if (conversation_snapshot_restore(image, binding.session, g, nullptr, err) != ConversationRestore::restored)
        throw std::runtime_error(err);
    seq.restore_tokens(image.live.ids);
    if (draft_) draft_->load_context(image.draft_context, seq.committed());
    next_logits = std::move(image.next_logits);
    checkpoints_ = std::move(image.checkpoints);
    images = std::move(grids);
    cache_.retain(std::move(image.kv), seq.committed(), {}, std::move(image.live.ids));
    return bytes;
}

}  // namespace strata::runtime

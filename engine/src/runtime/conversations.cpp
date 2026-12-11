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
constexpr size_t max_checkpoints = 8;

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

std::vector<ImageGrid> validate_image(const SavedConversation& image, const ModelGeometry& g, int64_t capacity) {
    if (!image.stage_images.empty() || image.checkpoints.size() > max_checkpoints || image.cvec ||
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
                                     const kernels::RopeScaling& rope, std::string draft_vocab, bool kv_stats)
    : cache_(std::make_shared<core::ConversationCache>(budget, 16)), inputs_(std::move(inputs)), draft_vocab_(std::move(draft_vocab)), kv_stats_(kv_stats) {
    core::SessionConfig config;
    config.engine_version = "workstation-runtime-state-1";
    config.backend = "hip";
    config.kv = "int8";
    config.rope = {static_cast<int64_t>(rope.type), rope.freq_base, rope.factor, rope.freq_scale(), rope.orig_ctx,
                   rope.ext_factor, rope.attn_factor, rope.beta_fast, rope.beta_slow};
    config_key_ = core::session_config_fingerprint(config);
}

ConversationStore::ConversationStore(const ConversationStore& source)
    : cache_(source.cache_), inputs_(source.inputs_), draft_vocab_(source.draft_vocab_), identity_(source.identity_),
      full_draft_head_model_key_(source.full_draft_head_model_key_), config_key_(source.config_key_), draft_(source.draft_),
      kv_stats_(source.kv_stats_) {}

std::unique_ptr<ConversationStore> ConversationStore::make_lane() const {
    return std::unique_ptr<ConversationStore>(new ConversationStore(*this));
}

void ConversationStore::park_lane(state::ResidentSequence& seq, const core::ModelGeometry& g) {
    if (!seq.committed() || !cache_->enabled()) return;
    suspend(seq, g);
    cache_->put_sequence(std::move(suspended_), {});
}

const core::SessionFileIdentity& ConversationStore::identity() {
    if (!identity_) {
        std::string err;
        uint64_t model_key;
        auto files = inputs_;
        if (!draft_vocab_.empty()) files.push_back({"draft Q4_0 head vocabulary", draft_vocab_});
        if (!core::session_model_fingerprint(files, model_key, err)) throw std::runtime_error(err);
        identity_ = core::SessionFileIdentity{model_key, config_key_};
    }
    return *identity_;
}

void ConversationStore::checkpoint(state::ResidentSequence& seq, const core::ModelGeometry& g) {
    if (seq.committed() <= last_checkpoint()) return;
    core::ConversationCheckpoint cp;
    const auto ids = seq.tokens();
    cp.ids.assign(ids.begin(), ids.end());
    cp.imgs = keys(images, seq.committed());
    std::string err;
    if (!conversation_checkpoint_save(cp, seq, g, err)) throw std::runtime_error(err);
    // Keep the first reusable boundary. When full, remove the older interior
    // boundary with the smallest resulting gap, not every older turn.
    if (checkpoints_.size() == max_checkpoints) {
        size_t remove = 1;
        auto gap = [&](size_t i) {
            const auto next = i + 1 == checkpoints_.size() ? cp.ids.size() : checkpoints_[i+1].ids.size();
            return next - checkpoints_[i-1].ids.size();
        };
        for (size_t i = 2; i < checkpoints_.size(); ++i)
            if (gap(i) < gap(remove)) remove = i;
        checkpoints_.erase(checkpoints_.begin() + remove);
    }
    checkpoints_.push_back(std::move(cp));
}

bool ConversationStore::select(state::ResidentSequence& seq, const core::ModelGeometry& g,
                               const std::vector<int32_t>& prompt, std::span<const ImageGrid> grids, bool require_prediction) {
    const auto live = seq.tokens();
    const auto live_keys = keys(images, seq.committed());
    const auto request_keys = keys(grids, prompt.size());
    const auto common = conversation_common_prefix(live, live_keys, prompt, request_keys);
    const bool extends_live = common > 0 && common == seq.committed() &&
                              (!require_prediction || common < static_cast<int64_t>(prompt.size()) || !next_logits.empty());
    const auto local = extends_live ? common : conversation_checkpoint_prefix(checkpoints_, common, prompt.size(), require_prediction);
    if (extends_live && common == static_cast<int64_t>(prompt.size())) return true;
    const auto best = cache_->best_sequence(prompt, request_keys, require_prediction);
    const bool rewind = !extends_live && local > 0 && local >= best.tokens;
    if (extends_live && local >= best.tokens) return true;

    std::string err;
    const bool borrow = !rewind && best.tokens && !best.live;
    auto incoming = !rewind && best.live ? cache_->take(best.index) : SavedConversation{};
    const std::vector<int32_t> live_ids(live.begin(), live.end());
    auto reuse = cache_->take_reuse_for(live_ids);
    const auto* donor = borrow ? cache_->find(best.serial) : best.live && !rewind ? &incoming : nullptr;
    const auto shared_kv = donor ? conversation_snapshot_shared_kv(*donor, reuse, seq, g, best.tokens) : ConversationKvPrefix{};
    auto park = [&] {
        if (!cache_->enabled() || live.empty()) return;
        const ConversationView view{live_ids, live_keys, checkpoints_};
        SavedConversation outgoing;
        // Provenance has served its purpose. Only retained KV capacity can
        // offset the physical allocation estimate during this capture.
        std::vector<int32_t>().swap(reuse.ids);
        size_t estimate;
        if (!conversation_snapshot_capture_bytes(reuse, view, seq, g, estimate, err))
            throw std::runtime_error(err);
        if (draft_ && draft_->has_context(seq.committed())) estimate += draft_->context_image_limit();
        auto grids = grid_values(images, seq.committed());
        estimate += next_logits.capacity() * sizeof(float) + grids.capacity() * sizeof(int32_t);
        const auto additional = estimate - std::min(estimate, reuse.bytes());
        if (!conversation_memory_admit(available_host_bytes(), additional, ram_floor) ||
            !cache_->make_sequence_room(additional, reuse, incoming)) return;
        const auto start = std::chrono::steady_clock::now();
        size_t kept = 0;
        const std::vector<ConversationCheckpoint> empty;
        if (!conversation_snapshot_save(outgoing, {live_ids, live_keys, rewind ? checkpoints_ : empty},
                                        seq, g, err, std::move(reuse), &kept))
            throw std::runtime_error(err);
        if (!rewind) outgoing.checkpoints = std::move(checkpoints_);
        if (draft_) outgoing.draft_context = draft_->save_context(seq.committed());
        outgoing.next_logits = std::move(next_logits);
        outgoing.image_grid = std::move(grids);
        auto shared = rewind ? conversation_snapshot_borrow_kv(outgoing, seq, g, local) : ConversationKvReuse{};
        if (cache_->put_sequence(std::move(outgoing), incoming)) {
            if (rewind) cache_->retain_sequence(std::move(shared));
            if (kv_stats_) {
                const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::fprintf(stderr, "RAM park: %.6f s; %zu retained KV bytes; %zu cache bytes\n",
                             seconds, kept, cache_->sequence_bytes());
            }
        }
    };
    if (borrow) cache_->guard(best.serial);
    try { park(); }
    catch (...) { cache_->unguard(); throw; }
    cache_->unguard();
    next_logits.clear();
    const auto resume_start = std::chrono::steady_clock::now();
    ConversationRestoreTiming restore_timing;
    auto* timing = kv_stats_ ? &restore_timing : nullptr;
    double draft_seconds = 0.0;
    const auto resumed = [&](const char* source) {
        if (kv_stats_) {
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - resume_start).count();
            std::fprintf(stderr, "RAM resume: %s, %lld tokens in %.6f s; %zu cache bytes\n",
                         source, static_cast<long long>(seq.committed()), elapsed, cache_->sequence_bytes());
            if (!rewind)
                std::fprintf(stderr, "RAM transfer: %zu shared KV bytes; %zu host KV bytes; %zu device KV bytes; KV %.6f s; running %.6f s; draft %.6f s\n",
                             timing->shared, timing->host, timing->device, timing->kv_seconds, timing->running_seconds, draft_seconds);
        }
        return true;
    };

    if (rewind) {
        while (last_checkpoint() > local) checkpoints_.pop_back();
        if (!conversation_checkpoint_restore(checkpoints_.back(), seq, g, err)) throw std::runtime_error(err);
        cache_->limit_reuse(local);
        if (draft_) draft_->clear_context();
        return resumed("active checkpoint");
    }
    checkpoints_.clear();
    if (borrow) {
        const auto* donor = cache_->find(best.serial);
        if (!donor) return false;
        const auto end = std::upper_bound(donor->checkpoints.begin(), donor->checkpoints.end(), best.tokens,
            [](int64_t n, const ConversationCheckpoint& c) { return n < static_cast<int64_t>(c.ids.size()); });
        if (end == donor->checkpoints.begin() || static_cast<int64_t>(std::prev(end)->ids.size()) != best.tokens)
            return false;
        if (conversation_snapshot_restore_at(*donor, *std::prev(end), seq, g, err, shared_kv, timing) != ConversationRestore::restored)
            throw std::runtime_error(err);
        if (draft_) draft_->clear_context();
        checkpoints_.assign(donor->checkpoints.begin(), end);
        cache_->retain_sequence(conversation_snapshot_borrow_kv(*donor, seq, g, best.tokens));
        cache_->count_borrow();
        return resumed("parked checkpoint");
    }
    if (!best.live) return false;
    if (conversation_snapshot_restore(incoming, seq, g, err, shared_kv, timing) != ConversationRestore::restored)
        throw std::runtime_error(err);
    if (draft_) {
        const auto start = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        draft_->load_context(incoming.draft_context, seq.committed());
        if (timing) draft_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    next_logits = std::move(incoming.next_logits);
    checkpoints_ = std::move(incoming.checkpoints);
    cache_->retain_sequence({std::move(incoming.kv), seq.committed(), seq.committed(), {}, std::move(incoming.live.ids)});
    return resumed("parked live");
}

void ConversationStore::suspend(state::ResidentSequence& seq, const core::ModelGeometry& g) {
    if (!seq.committed()) return;
    const auto live = seq.tokens();
    const std::vector<int32_t> ids(live.begin(), live.end());
    const auto live_keys = keys(images, seq.committed());
    const std::vector<core::ConversationCheckpoint> empty;
    const core::ConversationView view{ids, live_keys, empty};
    auto reuse = cache_->take_reuse_for(ids);
    std::string err;
    size_t estimate;
    if (!conversation_snapshot_capture_bytes(reuse, view, seq, g, estimate, err)) throw std::runtime_error(err);
    if (draft_ && draft_->has_context(seq.committed())) estimate += draft_->context_image_limit();
    if (!conversation_memory_admit(available_host_bytes(), estimate - std::min(estimate, reuse.bytes()), ram_floor))
        throw std::runtime_error("insufficient RAM to keep the active sequence");
    core::SavedConversation snapshot;
    if (!conversation_snapshot_save(snapshot, view, seq, g, err, std::move(reuse))) throw std::runtime_error(err);
    if (draft_) snapshot.draft_context = draft_->save_context(seq.committed());
    snapshot.image_grid = grid_values(images, seq.committed());
    snapshot.next_logits = std::move(next_logits);
    snapshot.checkpoints = std::move(checkpoints_);
    suspended_ = std::move(snapshot);
    images.clear();
}

void ConversationStore::resume(state::ResidentSequence& seq, const core::ModelGeometry& g) {
    if (!suspended()) return;
    std::string err;
    auto grids = validate_image(suspended_, g, seq.capacity());
    if (conversation_snapshot_restore(suspended_, seq, g, err) != ConversationRestore::restored)
        throw std::runtime_error(err);
    if (draft_) draft_->load_context(suspended_.draft_context, seq.committed());
    next_logits = std::move(suspended_.next_logits);
    checkpoints_ = std::move(suspended_.checkpoints);
    images = std::move(grids);
    cache_->retain_sequence({std::move(suspended_.kv), seq.committed(), seq.committed(), {}, std::move(suspended_.live.ids)});
    suspended_ = {};
}

size_t ConversationStore::save(const std::string& path, state::ResidentSequence& seq, const core::ModelGeometry& g) {
    SavedConversation meta;
    std::vector<SessionKvSource> sources;
    const auto live = seq.tokens();
    const std::vector<int32_t> ids(live.begin(), live.end());
    const auto live_keys = keys(images, seq.committed());
    const ConversationView view{ids, live_keys, checkpoints_};
    std::string err;
    if (!conversation_snapshot_sources(meta, sources, view, seq, g, err))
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
    if (!draft_vocab_.empty()) {
        // The target verifies every proposed ID. The draft head only changes proposals; the saved
        // draft context is K/V built from committed target taps, not draft logits or proposals.
        if (!full_draft_head_model_key_) {
            uint64_t model_key;
            if (!core::session_model_fingerprint(inputs_, model_key, err)) throw std::runtime_error(err);
            full_draft_head_model_key_ = model_key;
        }
        limits.compatible_model_fingerprint = full_draft_head_model_key_;
    }
    if (!conversation_session_read_limits(limits, seq, g, seq.capacity(), max_checkpoints, err) ||
        !session_file_read(path, identity(), image, bytes, err, limits)) throw std::runtime_error(err);
    auto grids = validate_image(image, g, seq.capacity());
    if (conversation_snapshot_restore(image, seq, g, err) != ConversationRestore::restored)
        throw std::runtime_error(err);
    if (draft_) draft_->load_context(image.draft_context, seq.committed());
    next_logits = std::move(image.next_logits);
    checkpoints_ = std::move(image.checkpoints);
    images = std::move(grids);
    cache_->retain_sequence({std::move(image.kv), seq.committed(), seq.committed(), {}, std::move(image.live.ids)});
    return bytes;
}

}  // namespace strata::runtime

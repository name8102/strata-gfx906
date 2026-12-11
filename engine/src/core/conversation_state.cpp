#include "strata/core/conversation_snapshot.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_kv.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <hip/hip_runtime_api.h>

namespace strata::core {
namespace {
using namespace conversation_detail;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}
bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}
bool sync(std::string& error) {
    const auto status = hipDeviceSynchronize();
    if (status == hipSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + hipGetErrorString(status);
    return false;
}
bool copy(void* dst, const void* src, size_t bytes, std::string& error) {
    if (!bytes) return true;
    const auto status = copy_nonblocking(dst, src, bytes);
    if (status == cudaSuccess) return true;
    error = std::string("conversation running-state copy: ") + cudaGetErrorString(status);
    return false;
}
// Fill the pageable snapshot once. While the CPU appends a completed slice,
// the device can fill the other half of the thread's pinned copy buffer.
bool capture_recurrence(std::vector<uint8_t>& dst, const void* src, size_t bytes, std::string& error) {
    dst.clear();
    dst.reserve(bytes);
    constexpr size_t slice = kCopyBounceBytes / 2;
    cudaStream_t stream = nullptr;
    auto status = private_stream(stream);
    if (status == cudaSuccess) status = ensure_copy_bounce();
    const auto* input = static_cast<const uint8_t*>(src);
    for (size_t offset = 0; offset < bytes && status == cudaSuccess; offset += slice) {
        const auto n = std::min(slice, bytes - offset);
        auto* next = copy_bounce + offset % kCopyBounceBytes;
        status = cudaMemcpyAsync(next, input + offset, n, cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess) break;
        if (offset) {
            const auto* ready = copy_bounce + (offset - slice) % kCopyBounceBytes;
            dst.insert(dst.end(), ready, ready + slice);
        }
        status = cudaStreamSynchronize(stream);
        if (status == cudaSuccess && offset + n == bytes) dst.insert(dst.end(), next, next + n);
        progress_beat();
    }
    if (status == cudaSuccess) return true;
    error = std::string("conversation recurrence capture: ") + cudaGetErrorString(status);
    return false;
}
struct StateSizes { size_t gdn, ple, tail, dead, position; };
StateSizes sizes(const ModelGeometry& g) {
    const auto s = qsa_shapes(g);
    return {static_cast<size_t>(g.n_gdn_layers() *
                (g.ssm_state_size * g.ssm_state_size * g.ssm_v_heads + g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float)),
            kernels::NG_HIST * kernels::NG_HC_DIM * sizeof(float),
            static_cast<size_t>((s.idx_block - 1) * s.idx_dim * sizeof(float)),
            static_cast<size_t>(s.idx_dim * sizeof(float)), sizeof(int32_t)};
}
bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || static_cast<uint64_t>(image.start) >= tokens) return false;
        previous = image.start;
    }
    return true;
}
bool fits_sequence(size_t tokens, const state::ResidentSequence& seq, std::string& error) {
    return tokens <= static_cast<size_t>(seq.capacity()) || fail(error, "token count exceeds sequence capacity");
}
bool checkpoint_validate(const ConversationCheckpoint& c, const ModelGeometry& g, std::string& error) {
    const auto z = sizes(g);
    const auto layers = g.n_qsa_layers();
    if (!c.stage_parts.empty() ||
        c.gdn().size() != z.gdn || c.ple.size() != z.ple || c.tails.size() != layers * z.tail ||
        c.dead.size() != layers * z.dead || c.block_pos.size() != layers * z.position ||
        !image_keys(c.imgs, c.ids.size()) ||
        std::any_of(c.ids.begin(), c.ids.end(), [&](int32_t id) { return id < 0 || id >= g.n_vocab; }))
        return fail(error, "invalid checkpoint metadata or running-state payload");
    return true;
}
bool view_validate(const ConversationView& view, const ModelGeometry& g, std::string& error) {
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [&](int32_t id) { return id < 0 || id >= g.n_vocab; }))
        return fail(error, "invalid live token/image metadata");
    size_t previous = 0;
    for (const auto& c : view.checkpoints) {
        if (c.ids.size() <= previous || c.ids.size() > view.ids.size() ||
            !checkpoint_validate(c, g, error) || !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a valid live prefix");
        previous = c.ids.size();
        size_t image = 0;
        for (const auto& key : view.images) {
            if (static_cast<uint64_t>(key.start) >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key)) return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}
bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (const auto n : {ids, images, c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!add(total, n)) return false;
    return true;
}
// A short request can borrow a checkpoint from a longer conversation. Validate
// the entire donor against its own layout, and bound only the rows we restore.
bool snapshot_validate(const SavedConversation& image, const ModelGeometry& g, std::string& error) {
    if (image.geometry != geometry_key(g) || image.layer_lo != 0 || image.layer_hi != g.n_layers ||
        !image.stage_images.empty() || image.cvec || image.kv.size() != static_cast<size_t>(g.n_qsa_layers()))
        return fail(error, "incompatible Workstation sequence image");
    if (!view_validate({image.live.ids, image.live.imgs, image.checkpoints}, g, error) ||
        !checkpoint_validate(image.live, g, error)) return false;
    for (const auto& kv : image.kv)
        if (!kv_validate(kv, g, image.live.ids.size(), error)) return false;
    return true;
}
bool capture_metadata(SavedConversation& image, const ConversationView& view, const state::ResidentSequence& seq,
                      const ModelGeometry& g, std::string& error) {
    image.geometry = geometry_key(g);
    image.cvec = false;
    image.layer_hi = g.n_layers;
    image.live.ids = view.ids;
    image.live.imgs = view.images;
    image.checkpoints = view.checkpoints;
    return conversation_checkpoint_save(image.live, seq, g, error);
}
// The caller validates all layers before entering this function. Do not publish
// tokens until every copy and residency reset has finished.
bool checkpoint_restore(const ConversationCheckpoint& c, state::ResidentSequence& seq,
                        const ModelGeometry& g, std::string& error) {
    const auto z = sizes(g);
    if (!copy(seq.gdn(0), c.gdn().data(), z.gdn, error) ||
        !copy(seq.ple_history(), c.ple.data(), z.ple, error)) return false;
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        const auto q = seq.qsa(j);
        if (!copy(q.index_tail, c.tails.data() + j * z.tail, z.tail, error) ||
            !copy(q.index_dead, c.dead.data() + j * z.dead, z.dead, error) ||
            !copy(q.index_position, c.block_pos.data() + j * z.position, z.position, error)) return false;
        if (!c.ids.empty() && !copy(q.index_pooled + c.ids.size() / qsa_shapes(g).idx_block * g.idx_key_dim,
                                    c.dead.data() + j * z.dead, z.dead, error)) return false;
    }
    if (!sync(error)) return false;
    seq.restore_tokens(c.ids);
    return true;
}
}  // namespace

bool conversation_checkpoint_save(ConversationCheckpoint& c, const state::ResidentSequence& seq,
                                  const ModelGeometry& g, std::string& error) {
    if (c.ids.size() != seq.tokens().size() || !std::equal(c.ids.begin(), c.ids.end(), seq.tokens().begin()))
        return fail(error, "capture must describe the committed sequence");
    if (!sync(error)) return false;
    const auto z = sizes(g);
    const auto layers = g.n_qsa_layers();
    c.ple.resize(z.ple);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.position);
    if (!capture_recurrence(c.edit_gdn(), seq.gdn(0), z.gdn, error) ||
        !copy(c.ple.data(), seq.ple_history(), z.ple, error)) return false;
    for (int64_t j = 0; j < layers; ++j) {
        const auto q = seq.qsa(j);
        if (!copy(c.tails.data() + j * z.tail, q.index_tail, z.tail, error) ||
            !copy(c.dead.data() + j * z.dead, q.index_dead, z.dead, error) ||
            !copy(c.block_pos.data() + j * z.position, q.index_position, z.position, error)) return false;
    }
    return true;
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, state::ResidentSequence& seq,
                                     const ModelGeometry& g, std::string& error) {
    return fits_sequence(c.ids.size(), seq, error) && checkpoint_validate(c, g, error) &&
           sync(error) && checkpoint_restore(c, seq, g, error);
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const state::ResidentSequence& seq, const ModelGeometry& g,
                                         size_t& bytes, std::string& error) {
    if (!fits_sequence(view.ids.size(), seq, error) || !view_validate(view, g, error)) return false;
    const auto layers = static_cast<size_t>(g.n_qsa_layers());
    if (!reuse.kv.empty() && (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.unchanged_tokens > static_cast<int64_t>(view.ids.size())))
        return fail(error, "invalid retained KV prefix");
    const auto z = sizes(g);
    bytes = z.gdn + z.ple + layers * (z.tail + z.dead + z.position);
    size_t metadata = 0;
    if (!product(metadata, {view.ids.size(), sizeof(int32_t)}) || !add(bytes, metadata) ||
        !product(metadata, {view.images.size(), sizeof(ConversationImageKey)}) || !add(bytes, metadata) ||
        !product(metadata, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) || !add(bytes, metadata) ||
        !product(metadata, {std::max(layers, reuse.kv.capacity()), sizeof(ConversationKv)}) || !add(bytes, metadata))
        return fail(error, "snapshot metadata size overflow");
    for (const auto& c : view.checkpoints) if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint size overflow");
    for (size_t i = 0; i < layers; ++i) {
        const ConversationKv empty;
        const auto& kv = reuse.kv.empty() ? empty : reuse.kv[i];
        size_t peak = 0;
        if ((!reuse.kv.empty() && !kv_validate(kv, g, reuse.captured_tokens, error)) ||
            !kv_capture_bytes(kv, seq, g, view.ids.size(), reuse.unchanged_tokens, peak, error)) return false;
        if (!add(bytes, peak)) return fail(error, "snapshot size overflow");
    }
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const state::ResidentSequence& seq, const ModelGeometry& g, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, seq, g, estimate, error) || !sync(error)) return false;
    SavedConversation captured;
    if (!capture_metadata(captured, view, seq, g, error)) return false;
    const auto unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    captured.kv.resize(g.n_qsa_layers());
    for (size_t j = 0; j < captured.kv.size(); ++j)
        if (!kv_save(captured.kv[j], seq, g, j, view.ids.size(), unchanged, reused_bytes, error)) return false;
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const state::ResidentSequence& seq,
                                   const ModelGeometry& g, std::string& error) {
    if (!fits_sequence(view.ids.size(), seq, error) || !view_validate(view, g, error) || !sync(error)) return false;
    SavedConversation captured;
    if (!capture_metadata(captured, view, seq, g, error)) return false;
    std::vector<SessionKvSource> out(g.n_qsa_layers());
    for (size_t j = 0; j < out.size(); ++j)
        if (!kv_source(out[j], seq, g, j, view.ids.size(), error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const state::ResidentSequence& seq,
                                      const ModelGeometry& g, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    const auto z = sizes(g);
    const auto layers = g.n_qsa_layers();
    limits.max_tokens = std::min<uint64_t>(max_tokens, seq.capacity());
    limits.max_checkpoints = max_checkpoints;
    limits.max_kv_layers = layers;
    limits.geometry = geometry_key(g);
    limits.layer_range = std::make_pair(0, g.n_layers);
    limits.max_state_bytes = {z.gdn, z.ple, layers * z.tail, layers * z.dead, layers * z.position};
    limits.max_kv_bytes.assign(layers, kv_part_sizes(seq, g, limits.max_tokens));
    (void) error;
    return true;
}

namespace {
ConversationRestore restore_parts(const SavedConversation& image, const ConversationCheckpoint& checkpoint,
                                  state::ResidentSequence& seq, const ModelGeometry& g, std::string& error,
                                  const ConversationKvPrefix& shared, ConversationRestoreTiming* timing) {
    if (!shared.empty() && shared.size() != image.kv.size()) {
        error = "shared KV extent has the wrong layer count";
        return ConversationRestore::invalid;
    }
    using Clock = std::chrono::steady_clock;
    auto start = timing ? Clock::now() : Clock::time_point{};
    constexpr std::array<size_t, 5> full{};
    if (!sync(error)) return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < image.kv.size(); ++j)
        if (!kv_restore(image.kv[j], seq, g, j, checkpoint.ids.size(), error, shared.empty() ? full : shared[j], timing))
            return ConversationRestore::transfer_failed;
    if (timing) {
        const auto end = Clock::now();
        timing->kv_seconds = std::chrono::duration<double>(end - start).count();
        start = end;
    }
    if (!checkpoint_restore(checkpoint, seq, g, error)) return ConversationRestore::transfer_failed;
    if (timing) timing->running_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return ConversationRestore::restored;
}
}  // namespace

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, state::ResidentSequence& seq,
                                                   const ModelGeometry& g, std::string& error,
                                                   const ConversationKvPrefix& shared, ConversationRestoreTiming* timing) {
    if (!fits_sequence(image.live.ids.size(), seq, error) || !snapshot_validate(image, g, error))
        return ConversationRestore::invalid;
    return restore_parts(image, image.live, seq, g, error, shared, timing);
}

ConversationKvReuse conversation_snapshot_borrow_kv(const SavedConversation& image, const state::ResidentSequence& seq,
                                                    const ModelGeometry& g, int64_t upto) {
    if (upto <= 0 || upto > static_cast<int64_t>(image.live.ids.size())) throw std::out_of_range("borrowed KV extent");
    ConversationKvReuse reuse;
    reuse.captured_tokens = reuse.unchanged_tokens = upto;
    reuse.ids.assign(image.live.ids.begin(), image.live.ids.begin() + upto);
    reuse.kv.reserve(image.kv.size());
    for (const auto& layer : image.kv) reuse.kv.push_back(kv_borrow(layer, seq, g, upto));
    return reuse;
}

ConversationRestore conversation_snapshot_restore_at(const SavedConversation& image, const ConversationCheckpoint& checkpoint,
                                                      state::ResidentSequence& seq, const ModelGeometry& g,
                                                      std::string& error, const ConversationKvPrefix& shared,
                                                      ConversationRestoreTiming* timing) {
    if (!fits_sequence(checkpoint.ids.size(), seq, error) || !snapshot_validate(image, g, error) ||
        std::none_of(image.checkpoints.begin(), image.checkpoints.end(),
                     [&](const auto& c) { return &c == &checkpoint; }))
        return ConversationRestore::invalid;
    return restore_parts(image, checkpoint, seq, g, error, shared, timing);
}

void release_conversation_copy_resources() { conversation_detail::release_thread_copy_resources(); }

}  // namespace strata::core

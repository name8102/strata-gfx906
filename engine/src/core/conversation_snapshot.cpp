#include "conversation_kv.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <memory>
#include <thread>

namespace strata::core::conversation_detail {
namespace {

std::array<ConversationBuffer*, 5> buffers(ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}
std::array<const ConversationBuffer*, 5> buffers(const ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}
std::array<void*, 5> pools(const state::ResidentSequence& seq, int64_t layer) {
    const auto q = seq.qsa(layer);
    if (seq.streamed()) return {q.host_cpu.k_q, q.host_cpu.v_q, q.host_cpu.k_scale, q.host_cpu.v_scale, q.index_pooled};
    return {q.k, q.v, q.k_scale, q.v_scale, q.index_pooled};
}

size_t keep_bytes(const kernels::QsaShapes& s, size_t part, int64_t tokens) {
    return part == 4 ? tokens / s.idx_block * s.idx_dim * sizeof(float)
        : tokens / s.page_size * s.page_size * (part < 2 ? s.head_dim : s.head_dim / kernels::KV_Q8_GROUP * 2) * s.n_head_kv;
}

bool transfer(void* dst, const void* src, size_t bytes, std::string& error) {
    if (!bytes) return true;
    const auto status = copy_nonblocking(dst, src, bytes);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(status);
    return false;
}

struct HostCopySpan { uint8_t* dst; const uint8_t* src; size_t bytes; };

// One bounded worker set for segmented host copies. The caller also drains the
// queue. All workers finish before a buffer can be reused or published.
class HostCopyPool {
public:
    HostCopyPool() {
        const auto threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        try {
            for (unsigned i = 1; i < threads; ++i) workers_.emplace_back([this] {
                background_thread_placement();
                uint64_t seen = 0;
                for (;;) {
                    std::unique_lock lock(mutex_);
                    start_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                    if (stopping_) return;
                    seen = generation_;
                    lock.unlock();
                    drain();
                    lock.lock();
                    if (--remaining_ == 0) done_.notify_one();
                }
            });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~HostCopyPool() { stop(); }
    void stop() {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        start_.notify_all();
        for (auto& worker : workers_) worker.join();
    }
    void run(const std::vector<HostCopySpan>& spans) {
        std::lock_guard run_lock(run_mutex_);
        tasks_.clear();
        constexpr size_t chunk = 4u << 20;
        for (const auto& span : spans)
            for (size_t offset = 0; offset < span.bytes; offset += chunk)
                tasks_.push_back({span.dst + offset, span.src + offset, std::min(chunk, span.bytes - offset)});
        if (tasks_.empty()) return;
        {
            std::lock_guard lock(mutex_);
            next_ = 0;
            remaining_ = workers_.size();
            ++generation_;
        }
        start_.notify_all();
        drain();
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return remaining_ == 0; });
    }
private:
    void drain() {
        for (;;) {
            const auto i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks_.size()) return;
            const auto& t = tasks_[i];
            std::memcpy(t.dst, t.src, t.bytes);
            progress_beat();
        }
    }
    std::mutex run_mutex_, mutex_;
    std::condition_variable start_, done_;
    bool stopping_ = false;
    uint64_t generation_ = 0;
    size_t remaining_ = 0;
    std::atomic<size_t> next_{0};
    std::vector<HostCopySpan> tasks_;
    std::vector<std::thread> workers_;
};
void host_copy(const std::vector<HostCopySpan>& spans) {
    if (spans.empty()) return;
    static HostCopyPool pool;
    pool.run(spans);
}

void metadata(ConversationKv& image, const ModelGeometry& g, int64_t upto) {
    const auto s = qsa_shapes(g);
    image.format = kernels::kKvInt8;
    image.cells = (upto + s.page_size - 1) / s.page_size * s.page_size;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = s.page_size;
    image.pooled_rows = upto ? upto / s.idx_block + 1 : 0;
    image.idx_dim = g.idx_key_dim;
}

std::array<uint64_t, 5> image_sizes(const ModelGeometry& g, int64_t upto) {
    const auto s = qsa_shapes(g);
    const state::Int8KvLayout layout(s, (upto + s.page_size - 1) / s.page_size);
    const uint64_t pooled = upto ? (upto / s.idx_block + 1) * s.idx_dim * sizeof(float) : 0;
    return {layout.code_bytes(), layout.code_bytes(), layout.scale_bytes(), layout.scale_bytes(), pooled};
}

}  // namespace

std::array<uint64_t, 5> kv_part_sizes(const state::ResidentSequence& seq, const ModelGeometry& g, int64_t upto) {
    if (upto < 0 || upto > seq.capacity()) throw std::out_of_range("snapshot KV extent");
    return image_sizes(g, upto);
}

ConversationKv kv_borrow(const ConversationKv& donor, const state::ResidentSequence& seq,
                           const ModelGeometry& g, int64_t upto) {
    ConversationKv out;
    metadata(out, g, upto);
    const auto sizes = kv_part_sizes(seq, g, upto);
    const auto src = buffers(donor);
    const auto dst = buffers(out);
    for (size_t i = 0; i < sizes.size(); ++i) *dst[i] = src[i]->share_prefix(sizes[i]);
    return out;
}

bool kv_capture_bytes(const ConversationKv& image, const state::ResidentSequence& seq, const ModelGeometry& g,
                      int64_t upto, int64_t unchanged, size_t& bytes, std::string& error) {
    const auto sizes = kv_part_sizes(seq, g, upto);
    const auto s = qsa_shapes(g);
    const auto parts = buffers(image);
    bytes = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto keep = keep_bytes(s, i, unchanged);
        auto peak = parts[i]->allocation_peak(sizes[i]);
        if (parts[i]->shares_suffix(keep)) {
            const auto prefix = parts[i]->share_prefix(keep);
            const size_t grown = prefix.allocation_peak(sizes[i]);
            peak = parts[i]->bytes();
            if (grown == SIZE_MAX || !add(peak, grown - prefix.bytes())) peak = SIZE_MAX;
        }
        if (peak == SIZE_MAX || !add(bytes, peak)) {
            error = "conversation snapshot: segmented KV allocation overflow";
            return false;
        }
    }
    return true;
}

bool kv_validate(const ConversationKv& image, const ModelGeometry& g, int64_t upto, std::string& error) {
    ConversationKv expected;
    metadata(expected, g, upto);
    if (image.format != expected.format || image.cells != expected.cells || image.heads != expected.heads ||
        image.head_dim != expected.head_dim || image.page_size != expected.page_size ||
        image.pooled_rows != expected.pooled_rows || image.idx_dim != expected.idx_dim) {
        error = "conversation snapshot: incompatible INT8 KV geometry";
        return false;
    }
    const auto sizes = image_sizes(g, upto);
    const auto parts = buffers(image);
    for (size_t i = 0; i < parts.size(); ++i) if (parts[i]->size() != sizes[i]) {
        error = "conversation snapshot: invalid KV payload size";
        return false;
    }
    return true;
}

bool kv_save(ConversationKv& image, const state::ResidentSequence& seq, const ModelGeometry& g, int64_t layer,
             int64_t upto, int64_t unchanged, size_t* reused, std::string& error) {
    const auto s = qsa_shapes(g);
    const auto sizes = kv_part_sizes(seq, g, upto);
    const auto src = pools(seq, layer);
    const auto dst = buffers(image);
    std::vector<HostCopySpan> spans;
    for (size_t i = 0; i < dst.size(); ++i) {
        // The partial page and moving pooled row can contain new or rejected
        // rows. Only whole unchanged pages and completed pooled rows are kept.
        const auto keep = keep_bytes(s, i, unchanged);
        if (keep > dst[i]->size() || keep > sizes[i]) {
            error = "conversation snapshot: missing reusable prefix";
            return false;
        }
        if (dst[i]->shares_suffix(keep)) dst[i]->resize(keep);
        dst[i]->resize_for_overwrite(sizes[i]);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
            const auto* source = static_cast<const uint8_t*>(src[i]) + at;
            if (seq.streamed() && i < 4) { spans.push_back({p, source, n}); return true; }
            return transfer(p, source, n, error);
        })) return false;
        if (reused) *reused += keep;
    }
    host_copy(spans);
    metadata(image, g, upto);
    return true;
}

bool kv_restore(const ConversationKv& image, const state::ResidentSequence& seq, const ModelGeometry& g, int64_t layer,
                int64_t upto, std::string& error, const std::array<size_t, 5>& skip, ConversationRestoreTiming* timing) {
    const auto sizes = kv_part_sizes(seq, g, upto);
    const auto src = buffers(image);
    const auto dst = pools(seq, layer);
    std::vector<HostCopySpan> spans;
    for (size_t i = 0; i < src.size(); ++i) {
        if (skip[i] > sizes[i]) { error = "invalid shared KV extent"; return false; }
        const auto bytes = sizes[i] - skip[i];
        const bool host = seq.streamed() && i < 4;
        if (timing) {
            timing->shared += skip[i];
            (host ? timing->host : timing->device) += bytes;
        }
        if (!src[i]->visit(skip[i], bytes, [&](const uint8_t* p, size_t n, size_t at) {
            auto* target = static_cast<uint8_t*>(dst[i]) + at;
            if (host) { spans.push_back({target, p, n}); return true; }
            return transfer(target, p, n, error);
        })) return false;
    }
    host_copy(spans);
    if (seq.streamed()) kernels::kv_stream_reset(seq.qsa(layer).map, nullptr);
    return true;
}

bool kv_source(SessionKvSource& source, const state::ResidentSequence& seq, const ModelGeometry& g, int64_t layer,
               int64_t upto, std::string& error) {
    ConversationKv meta;
    metadata(meta, g, upto);
    source.format = meta.format; source.cells = meta.cells; source.heads = meta.heads;
    source.head_dim = meta.head_dim; source.page_size = meta.page_size;
    source.pooled_rows = meta.pooled_rows; source.idx_dim = meta.idx_dim;
    source.sizes = kv_part_sizes(seq, g, upto);
    const auto src = pools(seq, layer);
    const auto failure = std::make_shared<std::string>();
    source.error = [failure] { return *failure; };
    source.read = [src, sizes = source.sizes, host = seq.streamed(), failure](size_t part, size_t offset, void* dst, size_t bytes) {
        if (part >= sizes.size() || offset > sizes[part] || bytes > sizes[part] - offset) return false;
        if (!bytes) return true;
        const auto* p = static_cast<const uint8_t*>(src[part]) + offset;
        if (host && part < 4) { std::memcpy(dst, p, bytes); return true; }
        return transfer(dst, p, bytes, *failure);
    };
    (void) error;
    return true;
}

}  // namespace strata::core::conversation_detail

namespace strata::core {

ConversationKvPrefix conversation_snapshot_shared_kv(const SavedConversation& image, const ConversationKvReuse& active,
                                                       const state::ResidentSequence& seq, const ModelGeometry& g, int64_t upto) {
    const auto unchanged = std::min({active.unchanged_tokens, active.captured_tokens, seq.committed(), upto});
    if (unchanged <= 0 || active.kv.size() != image.kv.size()) return {};
    const auto shape = qsa_shapes(g);
    ConversationKvPrefix shared(image.kv.size());
    using namespace conversation_detail;
    for (size_t layer = 0; layer < shared.size(); ++layer) {
        const auto old = buffers(active.kv[layer]);
        const auto next = buffers(image.kv[layer]);
        for (size_t part = 0; part < shared[layer].size(); ++part)
            shared[layer][part] = old[part]->shared_prefix(*next[part], keep_bytes(shape, part, unchanged));
    }
    return shared;
}

}  // namespace strata::core

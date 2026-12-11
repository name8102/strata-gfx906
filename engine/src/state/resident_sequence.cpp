#include "strata/state/resident_sequence.hpp"

#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/rope.hpp"

#include <hip/hip_runtime_api.h>

#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::state {
namespace {

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

constexpr uint64_t align_up(uint64_t bytes, uint64_t alignment) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

template <class T> T* at(void* base, uint64_t offset) {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
}

int64_t pages_for(int64_t cells, const kernels::QsaShapes& s) {
    if (cells < 1) throw std::invalid_argument("KV capacity must be positive");
    return 1 + (cells - 1) / s.page_size;
}

}  // namespace

Int8KvLayout::Int8KvLayout(const kernels::QsaShapes& s, int64_t pages) {
    if (pages < 0 || s.n_head_kv < 1 || s.page_size < 1 || s.head_dim < 1 ||
        s.head_dim % kernels::KV_Q8_GROUP)
        throw std::invalid_argument("invalid INT8 KV layout");
    codes_ = static_cast<uint64_t>(pages);
    for (const auto extent : {s.n_head_kv, s.page_size, s.head_dim}) {
        if (codes_ > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(extent))
            throw std::overflow_error("INT8 KV layout byte count overflow");
        codes_ *= extent;
    }
    if (codes_ > (std::numeric_limits<uint64_t>::max() - 64) / 4)
        throw std::overflow_error("INT8 KV layout byte count overflow");
    scales_ = codes_ / kernels::KV_Q8_GROUP * sizeof(uint16_t);
    v_ = align_up(codes_, 16);
    k_scale_ = align_up(v_ + codes_, 16);
    v_scale_ = align_up(k_scale_ + scales_, 16);
    bytes_ = align_up(v_scale_ + scales_, 16);
}

kernels::KvHostPools Int8KvLayout::bind(void* base) const {
    kernels::KvHostPools p;
    p.k_q = at<int8_t>(base, 0);
    p.v_q = at<int8_t>(base, v_);
    p.k_scale = at<uint16_t>(base, k_scale_);
    p.v_scale = at<uint16_t>(base, v_scale_);
    return p;
}

kernels::QsaAttnPools Int8KvLayout::pools(void* base, const int32_t* table) const {
    const auto image = bind(base);
    kernels::QsaAttnPools p;
    p.k_q = image.k_q;
    p.v_q = image.v_q;
    p.k_scale = image.k_scale;
    p.v_scale = image.v_scale;
    p.page_table = table;
    return p;
}

ResidentSequenceLayout::ResidentSequenceLayout(const core::ModelGeometry& g, int64_t capacity, int64_t resident_cells)
    : capacity_(capacity), resident_cells_(resident_cells ? resident_cells : capacity),
      gdn_layers_(g.n_gdn_layers()), qsa_layers_(g.n_qsa_layers()),
      pages_(pages_for(capacity, core::qsa_shapes(g))), slots_(pages_for(resident_cells_, core::qsa_shapes(g))),
      device_kv_(core::qsa_shapes(g), slots_), host_kv_(core::qsa_shapes(g), pages_) {
    const auto s = core::qsa_shapes(g);
    if (resident_cells_ > capacity || (resident_cells_ < capacity && resident_cells_ % s.page_size))
        throw std::invalid_argument("partial KV residency must be page-aligned and no greater than logical capacity");
    index_rows_ = capacity / s.idx_block + 2;
    const uint64_t recurrence = g.ssm_state_size * g.ssm_state_size * g.ssm_v_heads;
    const uint64_t convolution = g.ssm_conv_channels * (g.ssm_d_conv - 1);
    conv_offset_ = recurrence * sizeof(float);
    gdn_stride_ = conv_offset_ + convolution * sizeof(float);
    ple_offset_ = align_up(gdn_layers_ * gdn_stride_, 256);
    qsa_offset_ = align_up(ple_offset_ + kernels::NG_HIST * kernels::NG_HC_DIM * sizeof(float), 256);

    uint64_t used = device_kv_.bytes();
    const auto take = [&](uint64_t bytes) {
        const auto offset = used;
        used = align_up(used + bytes, 16);
        return offset;
    };
    page_table_ = take(pages_ * sizeof(int32_t));
    if (streamed()) {
        const auto slot_bytes = slots_ * sizeof(int32_t);
        slot_block_ = take(slot_bytes);
        slot_stamp_ = take(slot_bytes);
        slot_ref_ = take(slot_bytes);
        miss_block_ = take(slot_bytes);
        miss_slot_ = take(slot_bytes);
        ctl_ = take(kernels::kKvCtlInts * sizeof(int32_t));
    }
    index_tail_ = take((s.idx_block - 1) * s.idx_dim * sizeof(float));
    index_dead_ = take(s.idx_dim * sizeof(float));
    index_pooled_ = take(index_rows_ * s.idx_dim * sizeof(float));
    index_position_ = take(sizeof(int32_t));
    qsa_stride_ = align_up(used, 256);
    bytes_ = qsa_offset_ + qsa_layers_ * qsa_stride_;
}

ResidentSequence::ResidentSequence(const ResidentSequenceLayout& layout, void* stream)
    : layout_(layout), arena_(layout.bytes()) {
    tokens_.reserve(layout.capacity());
    const auto st = static_cast<hipStream_t>(stream);
    std::vector<int32_t> identity;
    try {
        if (streamed()) {
            check(hipHostMalloc(reinterpret_cast<void**>(&host_), layout_.host_bytes(), hipHostMallocMapped),
                  "allocate pinned INT8 KV backing");
            check(hipHostGetDevicePointer(reinterpret_cast<void**>(&host_device_), host_, 0), "map INT8 KV backing");
        } else {
            identity.resize(layout_.pages_);
            std::iota(identity.begin(), identity.end(), 0);
        }
        // Uncommitted KV bytes are never visible. Initialize only recurrence,
        // history, index state and residency metadata, not the KV payload.
        clear(stream);
        for (int64_t layer = 0; layer < layout_.qsa_layers_; ++layer) {
            const auto kv = qsa(layer);
            if (!streamed()) check(hipMemcpyAsync(kv.map.page_table, identity.data(), identity.size() * sizeof(int32_t),
                                      hipMemcpyHostToDevice, st), "initialize identity KV page table");
        }
        check(hipStreamSynchronize(st), "initialize resident sequence");
    } catch (...) {
        (void) hipStreamSynchronize(st);
        if (host_) (void) hipHostFree(host_);
        throw;
    }
}

ResidentSequence::~ResidentSequence() { if (host_) (void) hipHostFree(host_); }

float* ResidentSequence::gdn(int64_t ordinal) const {
    if (ordinal < 0 || ordinal >= layout_.gdn_layers_) throw std::out_of_range("GDN ordinal");
    return at<float>(arena_.base(), ordinal * layout_.gdn_stride_);
}

float* ResidentSequence::convolution(int64_t ordinal) const { return at<float>(gdn(ordinal), layout_.conv_offset_); }

ResidentQsa ResidentSequence::qsa(int64_t ordinal) const {
    const auto& l = layout_;
    if (ordinal < 0 || ordinal >= l.qsa_layers_) throw std::out_of_range("QSA ordinal");
    auto* base = at<uint8_t>(arena_.base(), l.qsa_offset_ + ordinal * l.qsa_stride_);
    const auto image = l.device_kv_.bind(base);
    kernels::KvStreamMap map;
    map.page_table = at<int32_t>(base, l.page_table_);
    map.n_blocks = l.pages_;
    map.n_slots = l.slots_;
    kernels::KvHostPools host, cpu;
    if (streamed()) {
        map.slot_block = at<int32_t>(base, l.slot_block_);
        map.slot_stamp = at<int32_t>(base, l.slot_stamp_);
        map.slot_ref = at<int32_t>(base, l.slot_ref_);
        map.miss_block = at<int32_t>(base, l.miss_block_);
        map.miss_slot = at<int32_t>(base, l.miss_slot_);
        map.ctl = at<int32_t>(base, l.ctl_);
        const auto offset = ordinal * l.host_kv_.bytes();
        host = l.host_kv_.bind(host_device_ + offset);
        cpu = l.host_kv_.bind(host_ + offset);
    }
    return {image.k_q, image.v_q, image.k_scale, image.v_scale, map.page_table, at<float>(base, l.index_tail_),
            at<float>(base, l.index_dead_), at<float>(base, l.index_pooled_), at<int32_t>(base, l.index_position_),
            l.index_rows_, map, host, cpu};
}

float* ResidentSequence::ple_history() const { return at<float>(arena_.base(), layout_.ple_offset_); }

void ResidentSequence::clear(void* stream) {
    const auto st = static_cast<hipStream_t>(stream);
    const auto& l = layout_;
    check(hipMemsetAsync(arena_.base(), 0, l.qsa_offset_, st), "clear GDN and PLE state");
    for (int64_t layer = 0; layer < l.qsa_layers_; ++layer) {
        const auto kv = qsa(layer);
        check(hipMemsetAsync(kv.index_tail, 0, l.qsa_stride_ - l.index_tail_, st), "clear Indexer state");
        if (streamed()) kernels::kv_stream_reset(kv.map, stream);
    }
    restore_tokens({});
}

uint64_t ResidentSequence::prepare_resident_prefill(const kernels::QsaShapes& shapes, void* stream) {
    if (!streamed() || committed() > resident_cells()) throw std::logic_error("Prefill prefix does not fit the device slots");
    if (resident_prefill_end_ == committed()) return 0;
    const auto st = static_cast<hipStream_t>(stream);
    const auto pages = (committed()+shapes.page_size-1)/shapes.page_size;
    std::vector<int32_t> identity(layout_.slots_);
    std::iota(identity.begin(), identity.end(), 0);
    try {
        for (int64_t layer = 0; layer < layout_.qsa_layers_; ++layer) {
            const auto resident = qsa(layer);
            kernels::kv_stream_reset(resident.map, stream);
            const auto bytes = identity.size()*sizeof(int32_t);
            check(hipMemcpyAsync(resident.map.page_table, identity.data(), bytes, hipMemcpyHostToDevice, st),
                  "map Prefill resident pages");
            check(hipMemcpyAsync(resident.map.slot_block, identity.data(), bytes, hipMemcpyHostToDevice, st),
                  "bind Prefill resident slots");
            kernels::kv_stage_from_host(resident.pools(), resident.host_cpu, kernels::kKvInt8, pages, shapes, stream);
        }
        check(hipStreamSynchronize(st), "prepare resident Prefill prefix");
    } catch (...) {
        (void) hipStreamSynchronize(st);
        throw;
    }
    resident_prefill_end_ = committed();
    return pages*layout_.qsa_layers_*kernels::kv_block_bytes(shapes, kernels::kKvInt8) +
           2*identity.size()*sizeof(int32_t)*layout_.qsa_layers_;
}

void ResidentSequence::publish_resident_prefill(std::span<const int32_t> tokens) {
    publish(tokens);
    resident_prefill_end_ = committed();
}

void ResidentSequence::restore_tokens(std::span<const int32_t> tokens) {
    resident_prefill_end_ = -1;
    if (tokens.size() > static_cast<uint64_t>(capacity())) throw std::out_of_range("restored tokens exceed sequence capacity");
    tokens_.clear();
    ple_previous_[0] = ple_previous_[1] = -1;
    publish(tokens);
}

void ResidentSequence::publish(std::span<const int32_t> tokens) {
    if (tokens.size() > static_cast<size_t>(capacity() - committed()))
        throw std::out_of_range("committed rows exceed sequence capacity");
    if (tokens.empty()) return;
    ple_previous_[0] = tokens.size() > 1 ? tokens[tokens.size() - 2] : ple_previous_[1];
    ple_previous_[1] = tokens.back();
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
}

kernels::QsaAttnPools ResidentQsa::pools() const {
    kernels::QsaAttnPools p;
    p.k_q = k;
    p.v_q = v;
    p.k_scale = k_scale;
    p.v_scale = v_scale;
    p.page_table = page_table;
    return p;
}

}  // namespace strata::state

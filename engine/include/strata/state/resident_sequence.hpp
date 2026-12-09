#pragma once

#include "strata/core/device.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace strata::state {

// The same INT8 page image is used for device slots, the host backing
// store and Prefill staging. The table is separate from the payload.
class Int8KvLayout {
public:
    Int8KvLayout(const kernels::QsaShapes& shapes, int64_t pages);
    uint64_t bytes() const { return bytes_; }
    kernels::KvHostPools bind(void* base) const;
    kernels::QsaAttnPools pools(void* base, const int32_t* table) const;

private:
    uint64_t v_, k_scale_, v_scale_, bytes_;
};

// Persistent state only. Execution resources have their own layouts.
class ResidentSequenceLayout {
public:
    ResidentSequenceLayout(const core::ModelGeometry& geometry, int64_t capacity, int64_t resident_cells = 0);
    uint64_t bytes() const { return bytes_; }
    uint64_t host_bytes() const { return streamed() ? qsa_layers_ * host_kv_.bytes() : 0; }
    int64_t capacity() const { return capacity_; }
    int64_t resident_cells() const { return resident_cells_; }
    bool streamed() const { return slots_ < pages_; }

private:
    friend class ResidentSequence;
    int64_t capacity_;
    int64_t resident_cells_;
    int64_t gdn_layers_;
    int64_t qsa_layers_;
    int64_t pages_, slots_;
    Int8KvLayout device_kv_, host_kv_;
    int64_t index_rows_;
    uint64_t gdn_stride_;
    uint64_t conv_offset_;
    uint64_t ple_offset_;
    uint64_t qsa_offset_;
    uint64_t qsa_stride_;
    uint64_t page_table_, slot_block_, slot_stamp_, slot_ref_, miss_block_, miss_slot_, ctl_;
    uint64_t index_tail_, index_dead_, index_pooled_, index_position_;
    uint64_t bytes_;
};

// A borrowed view of committed device storage for one QSA layer.
struct ResidentQsa {
    int8_t* k;
    int8_t* v;
    uint16_t* k_scale;
    uint16_t* v_scale;
    const int32_t* page_table;
    float* index_tail;
    float* index_dead;
    float* index_pooled;
    int32_t* index_position;
    int64_t index_rows;
    kernels::KvStreamMap map;
    kernels::KvHostPools host;  // Device alias for kernel accesses.
    kernels::KvHostPools host_cpu;  // CPU address for DMA and snapshots.

    kernels::QsaAttnPools pools() const;
};

class ResidentSequence {
public:
    explicit ResidentSequence(const ResidentSequenceLayout& layout, void* stream);
    ~ResidentSequence();
    ResidentSequence(const ResidentSequence&) = delete;
    ResidentSequence& operator=(const ResidentSequence&) = delete;

    bool streamed() const { return layout_.streamed(); }
    int64_t capacity() const { return layout_.capacity(); }
    int64_t committed() const { return tokens_.size(); }
    std::span<const int32_t> tokens() const { return tokens_; }
    uint64_t bytes() const { return layout_.bytes(); }
    float* gdn(int64_t ordinal) const;
    float* convolution(int64_t ordinal) const;
    ResidentQsa qsa(int64_t ordinal) const;
    float* ple_history() const;
    const int32_t* ple_previous() const { return ple_previous_; }
    // Invalidate contents, not addresses. The caller must finish any Window first.
    void clear(void* stream);
    void restore_tokens(std::span<const int32_t> tokens);
    // The executor calls this only when the writes for these rows are complete.
    void publish(std::span<const int32_t> tokens);

private:
    ResidentSequenceLayout layout_;
    core::DeviceArena arena_;
    uint8_t* host_ = nullptr;
    uint8_t* host_device_ = nullptr;
    std::vector<int32_t> tokens_;
    int32_t ple_previous_[2] = {-1, -1};
};

// Built once for the device. No sequence owns or registers the shared angles.
class RopeTables {
public:
    RopeTables(int64_t rotary_dims, int64_t capacity, const kernels::RopeScaling& scaling);
    ~RopeTables();
    RopeTables(const RopeTables&) = delete;
    RopeTables& operator=(const RopeTables&) = delete;
    static uint64_t bytes(int64_t rotary_dims, int64_t capacity);

    const float* cos() const { return cos_; }
    const float* sin() const { return sin_; }

private:
    core::DeviceArena arena_;
    float* cos_;
    float* sin_;
};

}  // namespace strata::state

#include "strata/core/expert_cache.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

namespace strata::core {
namespace {
bool check(hipError_t status, std::string& error, const char* what) {
    if (status == hipSuccess) return true;
    error = std::string(what) + ": " + hipGetErrorString(status);
    return false;
}
}  // namespace

bool read_expert_profile(const std::string& path, int64_t layers, int64_t experts,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& error) {
    const auto close = [](FILE* f) { if (f) std::fclose(f); };
    std::unique_ptr<FILE, decltype(close)> file(std::fopen(path.c_str(), "rb"), close);
    char magic[4]{};
    uint32_t header[5]{};
    if (!file || std::fread(magic, 1, 4, file.get()) != 4 || std::fread(header, 4, 5, file.get()) != 5) {
        error = "cannot read expert profile header: " + path;
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) || header[0] != 1 || header[1] != layers || header[2] != experts ||
        header[4] != layers * experts || header[3] < header[4]) {
        error = "expert profile must rank every expert of this geometry (STRP version 1)";
        return false;
    }
    std::vector<uint16_t> raw(static_cast<size_t>(header[4]) * 2);
    if (std::fread(raw.data(), 2, raw.size(), file.get()) != raw.size()) {
        error = "truncated expert profile ranking";
        return false;
    }
    std::vector<bool> seen(header[4]);
    ranked.clear(); ranked.reserve(header[4]);
    for (size_t i = 0; i < header[4]; ++i) {
        const auto layer = raw[2 * i], expert = raw[2 * i + 1];
        if (layer >= layers || expert >= experts || seen[layer * experts + expert]) {
            error = "expert profile contains an invalid or repeated expert";
            return false;
        }
        seen[layer * experts + expert] = true;
        ranked.emplace_back(layer, expert);
    }
    slots = header[3];
    return true;
}

ExpertCache::~ExpertCache() { close(); }

bool ExpertCache::open_sized(const std::vector<int64_t>& sizes, int64_t layers, int64_t experts, std::string& error) {
    if (valid() || layers <= 0 || experts <= 0 || layers > INT32_MAX / experts ||
        sizes.size() != static_cast<uint64_t>(layers * experts)) {
        error = "expert storage requires exactly one slot per expert";
        return false;
    }
    std::vector<uint64_t> offsets(sizes.size() + 1);
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] <= 0 || sizes[i] > INT64_MAX - 255 ||
            offsets[i] > INT64_MAX - static_cast<uint64_t>(slot_stride(sizes[i]))) {
            error = "expert slot size overflow";
            return false;
        }
        offsets[i + 1] = offsets[i] + slot_stride(sizes[i]);
    }
    std::vector<int32_t> residency(sizes.size(), kNotResident);
    size_t free = 0, total = 0;
    if (!check(hipMemGetInfo(&free, &total), error, "expert memory budget")) return false;
    if (offsets.back() > free) { error = "insufficient device memory for full expert residency"; return false; }
    uint8_t* base = nullptr;
    if (!check(hipMalloc(reinterpret_cast<void**>(&base), offsets.back()), error, "expert storage allocation")) return false;
    // Every payload is filled before inference. Clear only each slot's alignment
    // tail during fill, not the whole multi-GiB arena before overwriting it.
    base_ = base;
    offsets_ = std::move(offsets);
    residency_ = std::move(residency);
    layers_ = layers; experts_ = experts; admitted_ = 0;
    return true;
}

void ExpertCache::close() {
    if (base_) (void) hipFree(base_);
    base_ = nullptr;
    offsets_.clear(); residency_.clear();
    layers_ = experts_ = admitted_ = 0;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) return kNotResident;
    return residency_[layer * experts_ + expert];
}
int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) return kNotResident;
    auto& slot = residency_[layer * experts_ + expert];
    if (slot != kNotResident) return slot;
    if (admitted_ == slots()) return kNotResident;
    return slot = admitted_++;
}
uint8_t* ExpertCache::device_slot(int32_t slot) const {
    return base_ && slot >= 0 && slot < slots() ? base_ + offsets_[slot] : nullptr;
}

bool ExpertCache::scrub_loan_boundary(int32_t first, std::string& error, void* stream) {
    auto* dst = device_slot(first);
    if (!dst) return true;
    return check(hipMemsetAsync(dst, 0, std::min<uint64_t>(512, slot_room(first)), static_cast<hipStream_t>(stream)),
                 error, "expert loan boundary clear");
}

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host, void* stream, std::string& error, int64_t bytes) {
    auto* dst = device_slot(slot);
    if (!dst || !host || bytes <= 0 || static_cast<uint64_t>(bytes) > slot_room(slot)) {
        error = "invalid expert slot, source or payload extent";
        return false;
    }
    const auto st = static_cast<hipStream_t>(stream);
    if (!check(hipMemcpyAsync(dst, host, bytes, hipMemcpyHostToDevice, st), error, "expert fill")) return false;
    const auto padding = slot_room(slot) - bytes;
    return !padding || check(hipMemsetAsync(dst + bytes, 0, padding, st), error, "expert alignment tail clear");
}
bool ExpertCache::sync_queued(std::string& error) {
    return check(hipStreamSynchronize(nullptr), error, "expert startup fill fence");
}
bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host, std::string& error, int64_t bytes) {
    const auto* src = device_slot(slot);
    if (!src || !host || bytes <= 0 || static_cast<uint64_t>(bytes) > slot_room(slot)) {
        error = "invalid expert verification extent";
        return false;
    }
    std::vector<uint8_t> got(bytes);
    if (!check(hipMemcpy(got.data(), src, bytes, hipMemcpyDeviceToHost), error, "expert verification copy")) return false;
    if (std::memcmp(got.data(), host, bytes)) { error = "resident expert differs from its source"; return false; }
    return true;
}

}  // namespace strata::core

#include "strata/core/expert_source.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <exception>
#include <map>
#include <mutex>
#include <thread>

namespace strata::core {
namespace {
using kernels::cpu::ExpertLayout;
constexpr std::array<const char*, 3> roles{"gate", "up", "down"};

std::string expert_file(const std::string& gguf, const ExpertLayout& layout, int64_t layer, int role) {
    const auto i = static_cast<size_t>(3 * layer + role);
    if (layout.gguf_file.size() <= i || layout.gguf_file[i].empty()) return gguf;
    return (std::filesystem::path(gguf).parent_path() / layout.gguf_file[i]).string();
}
std::array<uint64_t, 3> role_sizes(const ExpertLayout& layout, int64_t layer) {
    const auto& f = layout.fmt[layer];
    return {f.up_off, f.down_off - f.up_off, layout.blob_bytes(layer) - f.down_off};
}

bool validate(const std::string& gguf, const ExpertLayout& layout, std::string& error) {
    if (!layout.native || layout.gguf_off.size() != static_cast<size_t>(3 * layout.n_layers)) {
        error = "expert source requires native GGUF tensor offsets";
        return false;
    }
    std::map<std::string, std::unique_ptr<GgufFile>> files;
    for (int64_t layer = 0; layer < layout.n_layers; ++layer) {
        const auto& fmt = layout.fmt[layer];
        if (fmt.up_off > fmt.down_off || fmt.down_off > layout.blob_bytes(layer)) {
            error = "expert source: invalid role offsets";
            return false;
        }
        const auto per = role_sizes(layout, layer);
        for (int r = 0; r < 3; ++r) {
            const auto path = expert_file(gguf, layout, layer, r);
            auto& file = files[path];
            if (!file) file = std::make_unique<GgufFile>(path);
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + roles[r] + "_exps.weight";
            const auto* tensor = file->find(name);
            const uint64_t cols = r < 2 ? fmt.n_embd : fmt.n_ff;
            const uint64_t rows = r < 2 ? fmt.n_ff : fmt.n_embd;
            const uint64_t type = r < 2 ? fmt.gu_type : fmt.d_type;
            const auto bytes = per[r] * layout.n_expert;
            if (!tensor || tensor->type != type || tensor->shape.size() != 3 ||
                tensor->shape[0] != cols || tensor->shape[1] != rows ||
                tensor->shape[2] != static_cast<uint64_t>(layout.n_expert) ||
                tensor_payload_bytes(*tensor) != bytes ||
                file->data_start() + tensor->offset != layout.gguf_off[3 * layer + r] ||
                tensor->offset > file->file_size() - file->data_start() ||
                bytes > file->file_size() - file->data_start() - tensor->offset) {
                error = "expert layout does not match " + name + " in " + path;
                return false;
            }
        }
    }
    return true;
}
struct FileCloser { void operator()(FILE* f) const { if (f) std::fclose(f); } };
using File = std::unique_ptr<FILE, FileCloser>;
}  // namespace

bool ArenaExpertSource::open(const std::string& pack, int64_t layers, int64_t experts, int threads, std::string& error) {
    if (arena_) { error = "expert source is already loaded"; return false; }
    const auto& layout = kernels::cpu::expert_layout();
    if (layout.n_layers != layers || layout.n_expert != experts || !layout.total) {
        error = "expert source: layout has another geometry";
        return false;
    }
    try {
        const auto path = pack + "/experts.bin";
        const bool from_gguf = !std::filesystem::exists(path);
        if (from_gguf) {
            if (gguf_.empty() || !validate(gguf_, layout, error)) return false;
        } else if (std::filesystem::file_size(path) != layout.total) {
            error = "expert source: experts.bin size differs from the layout";
            return false;
        }
        // This source is retained for the largest Prefill loan, not a CPU
        // fallback tier. Refuse an impossible RAM allocation before registration.
        const auto available = available_host_bytes();
        if (available && (*available < layout.total || *available - layout.total < (512ull << 20))) {
            error = "insufficient host memory for expert backing and 512 MiB headroom";
            return false;
        }
        auto arena = std::make_unique<PinnedArena>(layout.total, false);
        if (!arena->valid()) { error = arena->note(); return false; }
        std::atomic<int64_t> next{0};
        std::atomic<bool> bad{false};
        std::mutex failure_mutex;
        std::exception_ptr failure;
        const auto worker = [&] {
            try {
            File file;
            std::string opened;
            std::vector<uint8_t> buffer;
            for (;;) {
                const auto layer = next.fetch_add(1);
                if (layer >= layers || bad) return;
                const auto per = from_gguf ? role_sizes(layout, layer) : std::array<uint64_t, 3>{};
                for (int r = 0; r < (from_gguf ? 3 : 1); ++r) {
                    const auto name = from_gguf ? expert_file(gguf_, layout, layer, r) : path;
                    if (opened != name) { file.reset(std::fopen(name.c_str(), "rb")); opened = name; }
                    if (!file) { bad = true; return; }
                    const auto offset = from_gguf ? layout.gguf_off[3 * layer + r] : layout.layer_offset(layer);
                    if (fseeko(file.get(), offset, SEEK_SET)) { bad = true; return; }
                    if (!from_gguf) {
                        const auto bytes = layout.blob_bytes(layer) * experts;
                        if (std::fread(arena->data() + offset, 1, bytes, file.get()) != bytes) { bad = true; return; }
                        continue;
                    }
                    // Preserve the buffered 16-expert reads and scatter into the
                    // shared native layout. No duplicate experts.bin is written.
                    const uint64_t total = per[r] * experts;
                    const uint64_t chunk = per[r] * 16;
                    buffer.resize(chunk);
                    const auto role_offset = r == 0 ? 0 : r == 1 ? layout.fmt[layer].up_off : layout.fmt[layer].down_off;
                    for (uint64_t done = 0; done < total; done += chunk) {
                        const auto bytes = std::min(chunk, total - done);
                        if (std::fread(buffer.data(), 1, bytes, file.get()) != bytes) { bad = true; return; }
                        for (uint64_t i = 0; i < bytes / per[r]; ++i)
                            std::memcpy(arena->data() + layout.blob_offset(layer, done / per[r] + i) + role_offset,
                                        buffer.data() + i * per[r], per[r]);
                    }
                }
            }
            } catch (...) {
                bad = true;
                std::lock_guard lock(failure_mutex);
                if (!failure) failure = std::current_exception();
            }
        };
        // jthread also joins if a later thread creation fails.
        std::vector<std::jthread> readers;
        for (int i = 1; i < std::clamp(threads, 1, 16); ++i) readers.emplace_back(worker);
        worker();
        readers.clear();
        if (failure) std::rethrow_exception(failure);
        if (bad) { error = "short read or unreadable shard while loading expert weights"; return false; }
        std::vector<std::pair<std::string, std::string>> inputs;
        if (from_gguf) {
            for (int64_t layer = 0; layer < layers; ++layer)
                for (int r = 0; r < 3; ++r)
                    inputs.emplace_back("expert blk." + std::to_string(layer) + ".ffn_" + roles[r], expert_file(gguf_, layout, layer, r));
        } else inputs.emplace_back("pack experts.bin", path);
        arena_ = std::move(arena);
        inputs_ = std::move(inputs);
        layers_ = layers; experts_ = experts;
        return true;
    } catch (const std::exception& e) {
        error = std::string("expert source: ") + e.what();
        return false;
    }
}

bool ArenaExpertSource::pin(std::string& error) {
    if (arena_ && arena_->pin()) return true;
    error = arena_ ? arena_->note() : "expert backing is not loaded";
    return false;
}

bool ArenaExpertSource::unpin(std::string& error) {
    if (!arena_ || arena_->unpin()) return true;
    error = arena_->note();
    return false;
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (!arena_ || layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) return nullptr;
    return arena_->data() + kernels::cpu::expert_layout().blob_offset(layer, expert);
}

}  // namespace strata::core

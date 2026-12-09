// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "strata/core/expert_source.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/tail_skip_default.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "strata/core/pinned.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <windows.h>

#include "strata/platform/commit.hpp"   // after windows.h: it keeps WIN32_LEAN_AND_MEAN
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>   // host_statistics64: the available memory
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>   // the kernel's own asynchronous reads (io_submit): no library, allowed by Docker's seccomp
#include <sched.h>
#include <sys/syscall.h>
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef STRATA_FSEEK64
#ifdef _WIN32
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

// The pid of this process and whether a pid still exists (the shared arena's reader election, both OSes)
static uint64_t arena_this_pid() {
#ifdef _WIN32
    return (uint64_t) GetCurrentProcessId();
#else
    return (uint64_t) getpid();
#endif
}
static bool arena_pid_alive(uint64_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;     // (denied: it exists; invalid parameter: it does not)
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    return !(kill((pid_t) pid, 0) != 0 && errno == ESRCH);
#endif
}

namespace strata::core {

namespace detail {

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable (149: MemAvailable counts active file pages too); the kernel keeps a low-watermark share.
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t headroom) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

uint64_t clamp_budget_to_shared_segment(uint64_t budget, uint64_t segment_left, uint64_t reserve) {
    const uint64_t cap = segment_left > reserve ? segment_left - reserve : 0;
    return budget > cap ? cap : budget;
}

bool pin_depends_on_reclaim(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && free_now < bytes + reserve;
}

bool wait_for_ram(uint64_t need, double max_wait_s, double step_s, double note_s,
                  const std::function<bool(uint64_t&)>& sample, const std::function<void(double)>& sleep,
                  const std::function<void(double, uint64_t)>& progress, double& waited, uint64_t& available) {
    waited = 0.0;
    if (!sample(available)) return false;
    double next_note = 0.0;
    while (available < need && waited < max_wait_s) {
        if (progress && waited >= next_note) {
            progress(waited, available);
            next_note = waited + note_s;
        }
        sleep(step_s);
        waited += step_s;
        if (!sample(available)) return false;
    }
    return available >= need;
}

bool pin_step_fits(uint64_t available, uint64_t step, uint64_t reserve) {
    return available >= step + reserve;
}

uint64_t meminfo_bytes(const std::string& meminfo_text, const std::string& key) {
    std::istringstream in(meminfo_text);
    std::string line;
    const std::string want = key + ":";
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string k, unit;
        uint64_t value = 0;
        if (fields >> k >> value && k == want) {
            fields >> unit;
            return unit == "kB" ? value * 1024 : value;
        }
    }
    return 0;
}

uint64_t numa_pin_free(uint64_t global_free, const std::vector<uint64_t>& node_free) {
    if (node_free.size() < 2) return global_free;
    const uint64_t smallest = *std::min_element(node_free.begin(), node_free.end());
    return std::min<uint64_t>(global_free, smallest * (uint64_t) node_free.size());
}

std::array<std::pair<uint64_t, uint64_t>, 3> numa_slice_ranges(uint64_t slot_off, const uint64_t role_bytes[3],
                                                               int slice, uint64_t page) {
    assert(slice == 0 || slice == 1);
    std::array<std::pair<uint64_t, uint64_t>, 3> out{};
    uint64_t start = slot_off;
    for (int r = 0; r < 3; ++r) {
        const uint64_t mid = start + role_bytes[r] / 2, end = start + role_bytes[r];
        if (slice == 0) {
            out[r] = {start / page * page, (mid + page - 1) / page * page};
        } else {
            const uint64_t lo = (mid + page - 1) / page * page, hi = end / page * page;
            out[r] = hi > lo ? std::make_pair(lo, hi) : std::make_pair(lo, lo);
        }
        start = end;
    }
    return out;
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const uint64_t cache = meminfo_bytes(meminfo_text, "Cached") + meminfo_bytes(meminfo_text, "Buffers");
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start strata serve with "
                  "STRATA_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // validate the whole request before touching the plan
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i] == sorted[i - 1]) {
                err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                return -1;
            }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy: the complement, or a
                                                                  // CUDA0 lend slot the region is asked to skip
            const uint64_t b = layer_blob_bytes[(size_t) pair.first];
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

int split_lend_reserve_percent(const char* env, std::string* why) {
    auto say = [&](const std::string& s) { if (why != nullptr) *why = s; };
    if (env != nullptr && env[0] != '\0') {
        const std::string v(env);
        if (v == "full") { say("STRATA_SPLIT_LEND_RESERVE=full"); return 100; }
        if (v != "auto") {
            char* end = nullptr;
            const long n = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && n >= 0 && n <= 100) {
                say(std::string("STRATA_SPLIT_LEND_RESERVE=") + v);
                return (int) n;
            }
        }
    }
    say("the whole reservation (#6583), the default");
    return 100;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

}  // namespace detail

namespace {

#if defined(__linux__)
bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;

    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {   // 149: optional (every v2 kernel has it); 0 = inactive_file alone
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root, const std::string& zfs_arcstats) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root; (void) zfs_arcstats;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    // #5742: with the room the page files may still grow by (the DeepSeek engine's rule, ds4_os.hpp); the clamp of a RAM
    // budget and the arena read this
    m.commit = strata::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                  strata::platform::commit_growth((uint64_t) status.ullTotalPhys));
    return m.available > 0;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    std::optional<uint64_t> mem_total;   // a limit below it is a container's (its /proc/meminfo is the host's)
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
        else if (key == "MemTotal:" && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) mem_total = value * 1024;
    }
    if (bytes == 0) { m.why = "MemAvailable is not in /proc/meminfo"; return false; }
    // #5519: the ZFS ARC's share above its floor, which MemAvailable leaves out (the cgroup room below still bounds a container)
    if (const uint64_t arc = strata::core::zfs_arc_reclaimable_bytes(zfs_arcstats); arc > 0)
        bytes = bytes > std::numeric_limits<uint64_t>::max() - arc ? std::numeric_limits<uint64_t>::max() : bytes + arc;
    const bool inactive_only = strata::core::mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE"));
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) { m.why = "/proc/self/cgroup cannot be read"; return false; }
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        // A hybrid host (cgroup v1 controllers plus a "0::/..." line for the unified hierarchy; Docker on a v1 host, e.g.
        // Vast's containers): the root is the v1 tree, it has no cgroup.controllers, and the "0::" path is not in it.
        // That line is no v2 limit then; the v1 branch below reads the memory controller.  (Before, this returned false
        // and --resident-budget-gib was ignored: "cannot determine available memory".)
        if (!std::filesystem::exists(root / "cgroup.controllers")) continue;
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0) { m.why = "the process's cgroup path leaves the cgroup mount"; return false; }
        // #5196: a process whose "0::" path is not in this mount (a container without a cgroup namespace of its own: its
        // /proc/self/cgroup names the host's path, while /sys/fs/cgroup is its own group) - the mount's root is that group.
        // On a real v2 host the root has no memory.max and imposes nothing, so MemAvailable alone applies then.
        if (!std::filesystem::is_directory(path)) path = root;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            // A group without a memory.max has no memory controller (it is not in its parent's subtree_control) and no limit
            // of its own; its parents are read.  (Before: "cannot determine available memory" on such a host, with free RAM.)
            if (!std::filesystem::exists(path / "memory.max")) {
                if (path == root) break;
                path = path.parent_path();
                continue;
            }
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            if (!readable) { m.why = "a cgroup's memory.max or memory.current cannot be read"; return false; }
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) { m.why = "a cgroup's memory.max is not a number"; return false; }
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) { m.why = "a cgroup's memory.stat has no counters"; return false; }
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) { m.why = "a cgroup's counters do not add up"; return false; }
                    // a container's limit: the memory guard's file-list credit (no shmem, no locked pages), this margin kept
                    std::ifstream stat_file(path / "memory.stat");
                    std::ostringstream stat_text;
                    if (stat_file) stat_text << stat_file.rdbuf();
                    const strata::core::ArenaCgroupRoom room =
                        strata::core::arena_cgroup_room(cap, current, stat_text.str(), mem_total, inactive_only);
                    if (room.applies) cgroup_available = room.room;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { m.why = "a cgroup's memory.max is not a number"; return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                // usage_in_bytes charges the whole page cache, which the kernel evicts before it fails an allocation at the limit
                // (a container that read its model through the file cache sat at its limit: "only 0.1 GiB of RAM is free"): the
                // clean file pages of the group's memory.stat count as room, as on the v2 path above (no memory.stat: none)
                std::ifstream stat_file(path / "memory.stat");
                std::ostringstream stat_text;
                if (stat_file) stat_text << stat_file.rdbuf();
                bytes = std::min(bytes, strata::core::arena_cgroup_room_v1(cap, usage, stat_text.str(), inactive_only).room);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#elif defined(__APPLE__)
    // macOS: free + inactive + purgeable pages (what the OS can hand out without swapping), as vm_stat reports them
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_bytes = 0;
    if (host_page_size(mach_host_self(), &page_bytes) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.available = ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count) * (uint64_t) page_bytes;
    return m.available > 0;
#else
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_bytes = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_bytes <= 0 ||
        (uint64_t) pages > std::numeric_limits<uint64_t>::max() / (uint64_t) page_bytes) return false;
    m.available = (uint64_t) pages * (uint64_t) page_bytes;
    return m.available > 0;
#endif
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes, uint64_t* commit = nullptr, std::string* why = nullptr) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) {
        if (why != nullptr && m.why != nullptr) *why = std::string(" (") + m.why + ")";   // what could not be read, for the log line
        return false;
    }
    bytes = m.available;
    if (commit != nullptr) *commit = m.commit;
    return bytes > 0;
}

/// #1250: the pages that are really free (MemFree), not the reclaimable cache MemAvailable counts; false when unknown.
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    std::ifstream info("/proc/meminfo");
    if (!info) return false;
    std::stringstream text;
    text << info.rdbuf();
    bytes = detail::meminfo_bytes(text.str(), "MemFree");
    if (bytes == 0) return false;
    // 0.1.42: a multi-socket host's nodes each have their own free pages; judge by the emptiest one too
    std::vector<uint64_t> nodes;
    for (int n = 0; n < 64; ++n) {
        std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
        if (!node) break;
        std::string line;
        while (std::getline(node, line)) {
            std::istringstream f(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (f >> a >> id >> key >> kb && key == "MemFree:") { nodes.push_back(kb * 1024); break; }
        }
    }
    bytes = detail::numa_pin_free(bytes, nodes);
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB; the page files may grow by %.2f GiB more), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) strata::platform::commit_growth((uint64_t) status.ullTotalPhys) / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

}  // namespace

bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "strata-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }

    if (std::filesystem::exists(experts_path)) {
        if (!hash_sampled_file(experts_path, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : lay.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file(p, h, err)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

namespace {
/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const strata::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs_.push_back({"expert blk." + std::to_string(l) + ".ffn_" + roles[r], expert_gguf_file(gguf, lay, l, r)});
}

bool check_experts_gguf(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        {   // a Qwen4 .strata model: the routed experts are in the owner's file (qwen4exp.strata_experts names it; the Metal window reads them), not in this GGUF
            strata::GgufFile head(gguf);
            if (head.get("qwen4exp.strata_experts") != nullptr) return true;
        }
        std::map<std::string, std::unique_ptr<strata::GgufFile>> files;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<strata::GgufFile>(path);
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                const strata::TensorInfo* t = f->find(name);
                const uint64_t want_type = (uint64_t) (r < 2 ? fm.gu_type : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (strata::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: " + name + " in " + path + " " +
                          why + " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

// Plan v0.3 P6: the arena from the model's GGUF shards.  Each layer's gate, up and down tensors hold the 512
// experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.  Each role
// is read from its own file (native_experts.txt v4: a shard boundary can fall inside a layer; per role as in
// #255, gopinath87607).  The caller checks the spans first (check_experts_gguf).
// `unbuffered` (Windows, experts_unbuffered): each chunk's 4 KiB-aligned window is read with FILE_FLAG_NO_BUFFERING into
// an aligned buffer and scattered into the blobs - no copy through the file cache when the drive is read anyway.
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst, const strata::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad) {
    // where blob (l, e) goes in `dst`: packed (experts.bin) or the padded layout of pin by need
    auto dst_blob = [&lay, pad](int64_t l, int64_t e) -> uint64_t {
        return pad != nullptr ? pad->blob_off(l, e) : lay.blob_offset(l, e);
    };
    // `ready`: layer l is written only once *ready > l + 1 (a PinnedArena registering its slices meanwhile; the next
    // slice too, since its registration starts on the page that may hold this layer's tail)
    auto wait_ready = [ready](int64_t l) {
        if (ready != nullptr)
            while (ready->load(std::memory_order_acquire) <= l + 1) std::this_thread::yield();
    };
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
#if defined(_WIN32)
    if (unbuffered) {
        uint64_t max_chunk = 0;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            max_chunk = std::max<uint64_t>(max_chunk, std::max<uint64_t>(fm.up_off, lay.bytes[(size_t) l] - fm.down_off) * 16);
        }
        std::mutex err_mu;
        std::string err;
        auto worker = [&]() {
            constexpr uint64_t kSector = 4096;
            const uint64_t cap = (max_chunk + 2 * kSector + kSector - 1) / kSector * kSector;
            uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, (size_t) cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            HANDLE h = INVALID_HANDLE_VALUE;
            std::string open_name;
            auto fail = [&](const std::string& what) {
                std::lock_guard<std::mutex> g(err_mu);
                if (err.empty()) err = what;
                bad = true;
            };
            if (buf == nullptr) fail("cannot allocate a read buffer");
            for (;;) {
                const int64_t l = next.fetch_add(1);
                if (l >= lay.n_layers || bad) break;
                wait_ready(l);
                const auto& fm = lay.fmt[(size_t) l];
                const uint64_t blob = lay.bytes[(size_t) l];
                const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
                const uint64_t at[3] = {0, fm.up_off, fm.down_off};
                for (int r = 0; r < 3 && !bad; ++r) {
                    // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                    const std::string name = expert_gguf_file(gguf, lay, l, r);
                    if (name != open_name) {
                        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                        const int wide = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
                        std::vector<wchar_t> w((size_t) std::max(wide, 1), L'\0');
                        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, w.data(), wide);
                        h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                        if (h == INVALID_HANDLE_VALUE) {
                            fail("cannot open " + name + " (error " + std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        open_name = name;
                    }
                    const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                    const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                    const uint64_t chunk = per[r] * 16;           // 16 experts per read
                    for (uint64_t done = 0; done < total; done += chunk) {
                        const uint64_t n = std::min<uint64_t>(chunk, total - done);
                        const uint64_t a0 = (src + done) / kSector * kSector;
                        const uint64_t a1 = (src + done + n + kSector - 1) / kSector * kSector;
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD) a0;
                        ov.OffsetHigh = (DWORD) (a0 >> 32);
                        DWORD got = 0;
                        // the window may run past the end of the file: only the tensor's own bytes have to arrive
                        if (!ReadFile(h, buf, (DWORD) (a1 - a0), &got, &ov) || (uint64_t) got < src + done - a0 + n) {
                            fail("short unbuffered read of layer " + std::to_string(l) + " in " + name + " (error " +
                                 std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        const uint8_t* q = buf + (src + done - a0);
                        for (uint64_t k = 0; k < n / per[r]; ++k) {
                            const uint64_t e = done / per[r] + k;
                            std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], q + k * per[r], (size_t) per[r]);
                        }
                    }
                }
            }
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        if (bad) {
            st.seconds = -1.0;
            st.ok = false;
            st.error = err.empty() ? "unreadable shard while reading the experts from the GGUF" : err;
            return st;
        }
        st.bytes = lay.total;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }
#else
    (void) unbuffered;
#endif
    auto worker = [&]() {
        // #230: `fread` on a `FILE*`, as load_experts_ranges (#89): MSVC's `std::ifstream::read` splits a request
        // into 4095-byte freads, which took this path to 0.02 GiB/s on a Windows install without experts.bin.
        // The guard closes the handle on every return.
        struct Closer {
            FILE* f = nullptr;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } file;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            wait_ready(l);
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                const std::string name = expert_gguf_file(gguf, lay, l, r);
                if (name != open_name) {
                    if (file.f != nullptr) std::fclose(file.f);
                    file.f = std::fopen(name.c_str(), "rb");
                    if (file.f == nullptr) { bad = true; return; }
                    open_name = name;
                }
                FILE* const f = file.f;
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    // 64-bit seek: a shard is tens of GB
                    if (STRATA_FSEEK64(f, src + done) != 0) { bad = true; return; }
                    if (std::fread(buf.data(), 1, (size_t) n, f) != (size_t) n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, uint64_t max_pinned_bytes,
                             const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (from_gguf) {
        // every (file, offset) of native_experts.txt must be the tensor it claims, of the pack's type and
        // dimensions and inside its file - before the allocation, so a pack of another model or a truncated
        // shard is a message rather than an arena of plausible wrong experts
        if (!check_experts_gguf(gguf_, lay, err)) { err = "ArenaExpertSource: " + err; return false; }
    } else {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // STRATA_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    static const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    static const bool arena_mmap = [] { const char* v = std::getenv("STRATA_ARENA_MMAP"); return v && v[0] == '1'; }();
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        uint64_t have = 0;
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (f) have = (uint64_t) f.tellg();
        }
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            ranges_ = false;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (STRATA_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif

    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    ram_short_ = false;
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        // --ram-keep-gib W: the arena is chosen only if W GiB stay free after it, so its need here is the arena plus W
        const uint64_t need = arena_need_with_keep(want + (uint64_t) blob, ram_keep_bytes);
        // under a hard limit the arena also needs the headroom (the engine's own memory comes on top of it, and the arena is never given back)
        const uint64_t limit_need = arena_hard_limit_need(want + (uint64_t) blob, ram_keep_bytes, hard_limit_headroom_bytes, fall_back_when_ram_short);
        const double gib = 1073741824.0;
        char buf[512];
        char keep_note[96] = "";
        if (ram_keep_bytes > 0)
            std::snprintf(keep_note, sizeof keep_note, ", with the %.2f GiB --ram-keep-gib asks to leave free", (double) ram_keep_bytes / gib);
        if (arena_ram_verdict(limit_need, ~uint64_t{0}, hm.cgroup_limit, fall_back_when_ram_short) != ArenaRamVerdict::Load) {
            if (fall_back_when_ram_short) {   // #4846: the caller reads the experts from the file instead of refusing
                std::snprintf(buf, sizeof buf, "it needs %.2f GiB (with the %.2f GiB the engine's own memory and the RAM to keep take on top of it) and this process's memory limit is %.2f GiB",
                              (double) limit_need / gib, (double) (limit_need - (want + (uint64_t) blob)) / gib, (double) hm.cgroup_limit / gib);
                err = buf;
                ram_short_ = true;
                return false;
            }
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            // #4051: the shortfall is often an engine that was still exiting (the code's own example), a few seconds
            // from giving its RAM back: wait for it, not for ever, and say so.  STRATA_ARENA_RAM_WAIT_S changes the
            // seconds (0 loads at once, as before this wait).  Still short after it (and after the give-back below): the caller's
            // --mmap-experts fallback (#4846) when it asked for one, otherwise the load goes on and only warns.
            double wait_s = 20.0;
            if (const char* w = std::getenv("STRATA_ARENA_RAM_WAIT_S"); w != nullptr && w[0] != '\0') {
                char* end = nullptr;
                const double v = std::strtod(w, &end);
                if (end != w && *end == '\0' && v >= 0.0 && v <= 3600.0) wait_s = v;
            }
            double waited = 0.0;
            uint64_t avail = hm.available;
            if (wait_s > 0.0) {
                const bool came = detail::wait_for_ram(
                    need, wait_s, 0.25, 5.0,
                    [](uint64_t& a) { detail::HostMemory h; if (!detail::host_available_memory(h)) return false; a = h.available; return true; },
                    [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
                    [&](double w, uint64_t a) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM%s and %.2f GiB is "
                                             "available; waiting up to %.0f s for it (another engine still exiting?) - "
                                             "%.0f s so far (STRATA_ARENA_RAM_WAIT_S changes this)\n",
                                     (double) need / gib, keep_note, (double) a / gib, wait_s, w);
                    },
                    waited, avail);
                if (came)
                    std::fprintf(stderr, "strata generate: %.2f GiB of RAM is available now (after %.1f s): loading the "
                                         "expert arena\n", (double) avail / gib, waited);
                hm.available = avail;
            }
            if (hm.available < need && give_back_ram) {
                // #4846: the shortfall survived the wait.  A lock the engine took by itself (the PLE table's residency lock) is
                // given back before the registration starts: its pages stay cached, the OS may take them for the arena.
                const uint64_t freed = give_back_ram();
                if (freed > 0) {
                    detail::HostMemory h2;
                    if (detail::host_available_memory(h2)) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM and %.2f GiB was available: "
                                             "gave back %.2f GiB of locked RAM, %.2f GiB is available now\n",
                                     (double) need / gib, (double) hm.available / gib, (double) freed / gib, (double) h2.available / gib);
                        hm.available = h2.available;
                    }
                }
            }
            const ArenaRamVerdict verdict = arena_ram_verdict(need, hm.available, ~uint64_t{0}, fall_back_when_ram_short);
#if defined(__linux__)
            // #5327: the refusal reads every shortfall as one the kernel can only serve by taking another program's
            // memory (#4051's host: an engine that was still exiting, anonymous RAM - the stall the refusal is for).
            // On a bare Linux host the usual false alarm is a reserved hugetlb pool: MemAvailable does not count free
            // huge pages, and a launcher may reserve the pool for exactly this arena (the arena maps MAP_HUGETLB
            // first), so the reserve itself takes MemAvailable below the need while the pool holds all of it.  That
            // is the case 0.1.54/0.1.55 loaded anyway ("expert arena read through the file cache") at full decode
            // speed: credit the pool when it holds the whole arena (and free pages + droppable file pages, which the
            // kernel evicts as the arena reads - only a small margin beyond MemAvailable's own count) and load,
            // LOUDLY (a service setup never sees stderr).  STRATA_ARENA_FILE_CACHE=0
            // refuses as since 0.1.56.  Not under a cgroup limit (the host's cache is not the container's to drop)
            // and not on Windows: the proceed path was never trusted there ("buffered (not Windows)", the mapped
            // view's trim needs the headroom the refusal keeps).
            const bool file_cache_off = [] { const char* v = std::getenv("STRATA_ARENA_FILE_CACHE"); return v != nullptr && v[0] == '0'; }();
            bool file_cache_arena = false;
            uint64_t memfree_b = 0, droppable_b = 0, huge_free_b = 0;
            if (verdict == ArenaRamVerdict::FallBack && hm.cgroup_limit == ~uint64_t{0} && !file_cache_off) {
                if (std::ifstream info("/proc/meminfo"); info) {
                    const std::string text((std::istreambuf_iterator<char>(info)), std::istreambuf_iterator<char>());
                    if (meminfo_free_and_droppable(text, memfree_b, droppable_b, &huge_free_b)) {
                        // the pool serves the arena only if the MAP_HUGETLB try is made (STRATA_NO_LARGEPAGES skips it) and
                        // the pool holds the whole mapping, which is the padded arena plus the spare blob, not `want + blob`
                        uint64_t map_bytes = want + (uint64_t) blob;
                        if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {
                            uint64_t at = 0;
                            for (int64_t l = 0; l < n_layers; ++l)
                                at += ((lay.blob_bytes(l) + 4095) & ~(uint64_t) 4095) * (uint64_t) n_expert;
                            map_bytes = at + (uint64_t) blob;
                        }
                        if (std::getenv("STRATA_NO_LARGEPAGES") != nullptr || huge_free_b < map_bytes) huge_free_b = 0;
                        file_cache_arena = arena_shortfall_served_by_file_cache(need, memfree_b, droppable_b, huge_free_b);
                    }
                }
            }
            if (file_cache_arena) {
                std::snprintf(buf, sizeof buf,
                              "the experts need %.2f GiB of RAM and %.2f GiB is free, but free memory, file cache and reserved huge "
                              "pages can hold them, so they load anyway (same answers). STRATA_ARENA_FILE_CACHE=0 reads them from "
                              "the file instead.",
                              (double) need / gib, (double) hm.available / gib);
                ram_warning_ = buf;   // the caller says it on stderr before the load's numbers
                if (notices_on_stdout) {   // --serve only: a service setup never sees stderr (#5327); a plain run keeps its token stream clean
                    std::printf("strata generate: WARNING: %s\n", buf);
                    std::fflush(stdout);
                }
            } else
#endif
            if (verdict == ArenaRamVerdict::FallBack) {
                // #4846 (owner 11-01): still short after the wait and the give-back.  Registering anyway can stall the whole host in
                // reclaim until it is power-cycled: nothing is allocated, the caller takes the --mmap-experts source for this run.
                std::snprintf(buf, sizeof buf,
                              "it needs %.2f GiB%s and %.2f GiB is available (%.2f GiB short%s)",
                              (double) need / gib, keep_note, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "");
                err = buf;
                ram_short_ = true;
                return false;
            }
            if (hm.available < need && ram_warning_.empty()) {
                std::snprintf(buf, sizeof buf,
                              "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short%s): the "
                              "load may swap or be stopped by the OS%s. Close other programs, or run with less RAM: "
                              "--mmap-experts with --resident-budget-gib N",
                              (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "",
                              hm.available < need / 2 ? " - with this little room the whole machine can stall in "
                                                        "memory reclaim until it is restarted (#4051); on Linux a "
                                                        "systemd MemoryHigh= below the RAM keeps one program from "
                                                        "taking all of it" : "");
                ram_warning_ = buf;
            }
        }
    }

    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() &&
        !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    // Pin by need: the arena gets a page-aligned blob STRIDE (blob rounded up to 4 KiB, ~+0.15 %), so every blob starts
    // on a page and any set of blobs can be registered exactly (a canonical blob is 337.5 pages: packed, an isolated
    // blob could never be registered without its neighbours' bytes).  Not with the mapped arena file (STRATA_ARENA_MMAP
    // writes experts.bin from the arena).  The file offsets (loff) stay packed; only the destination moves.
    padded_ = false;
    pad_ = PadMap{};
    if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {   // (a shared arena file has one layout for every process: the packed one)
        padded_ = true;
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t b = lay.blob_bytes(l), s = (b + 4095) & ~(uint64_t) 4095;
            pad_.dst_off.push_back(at);
            pad_.blob.push_back(b);
            pad_.stride.push_back(s);
            at += s * (uint64_t) n_expert;
        }
        pad_.total = at;
    }
    const uint64_t arena_bytes = padded_ ? pad_.total : want;   // the spare blob below comes on top, as before
    // Pin by need: the pairs set_pin_priority gave, as byte ranges in priority order.  Neighbours (adjacent blobs) merge
    // into one range that takes the best rank of its members, so the hottest experts are registered first and the
    // number of cudaHostRegister calls stays far below the number of pairs.
    std::vector<std::pair<uint64_t, uint64_t>> need_ranges;
    const bool by_need = padded_;
    if (by_need) {
        // every blob starts on a page and owns its whole stride (pad included), so a run of adjacent blobs is one exact
        // range: [first start, last start + stride).  The best rank of a run's members is its priority.
        struct Ext { uint64_t off, len; size_t rank; int tier; };
        std::vector<Ext> ex;
        ex.reserve(pin_pairs_.size());
        std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
        for (size_t i = 0; i < pin_pairs_.size(); ++i) {
            const int64_t l = pin_pairs_[i].first, e = pin_pairs_[i].second;
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) (l * n_expert + e)]) continue;
            seen[(size_t) (l * n_expert + e)] = 1;
            ex.push_back({arena_off(l, e), pad_.stride[(size_t) l], i, i < pin_first_ ? 0 : 1});
        }
        std::sort(ex.begin(), ex.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
        std::vector<Ext> merged;
        for (const Ext& x : ex) {
            if (!merged.empty() && merged.back().off + merged.back().len == x.off && merged.back().tier == x.tier) {
                merged.back().len += x.len;
                merged.back().rank = std::min(merged.back().rank, x.rank);
            } else {
                merged.push_back(x);
            }
        }
        std::stable_sort(merged.begin(), merged.end(), [](const Ext& a, const Ext& b) { return a.rank < b.rank; });
        for (const Ext& x : merged) need_ranges.emplace_back(x.off, x.len);
    }
    // #285: on Windows the per-layer registration runs on a thread ahead of the readers, which wait for their
    // layer's slice (the whole arena registered before the load cost ~2.5 s at 33 GiB of 4 KB pages, not hidden).
    // Only where the whole arena would be registered: no cap (STRATA_ARENA_PIN_GIB, multi-GPU), no shared arena.
    // Linux keeps the whole-arena pin (#253). OPT-IN (STRATA_DEFERRED_REGISTER=1): on the RTX 5070 / Windows the
    // arena registered per layer before it is filled decoded ~10% slower than the old order (whole-arena try, sliced
    // fallback after the load) with identical output; the start-time gain does not pay for that.
#ifdef _WIN32
    const char* defer_env = std::getenv("STRATA_DEFERRED_REGISTER");
    const bool deferred = !by_need && max_pinned_bytes == 0 && arena_pin_cap_gib() == -1 && shared_arena_file.empty() &&
                          (defer_env != nullptr && defer_env[0] != 0 && defer_env[0] != '0');
#else
    const bool deferred = false;
#endif
    PinnedArena* a = by_need ? new PinnedArena(arena_bytes + (uint64_t) blob, PinnedArena::ByNeed{}, need_ranges,
                                               max_pinned_bytes, shared_arena_file, pack_hash)
                   : deferred ? new PinnedArena(want + (uint64_t) blob, bounds, PinnedArena::Deferred{})
                              : new PinnedArena(want + (uint64_t) blob, bounds, max_pinned_bytes,
                                                shared_arena_file, pack_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // #285: unbuffered when the drive is read anyway and the file cache could not keep the experts for the next
    // start either (a 64 GB PC); otherwise the buffered readers, which a warm restart serves from the cache
    std::vector<std::string> files;
    if (from_gguf) {
        for (int64_t l = 0; l < n_layers; ++l)
            for (int r = 0; r < 3; ++r) {
                const std::string f = expert_gguf_file(gguf_, lay, l, r);
                if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
            }
    } else {
        files.push_back(path);
    }
    std::string why;
    const bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);
    const int readers = unbuffered ? std::max(threads, 16) : threads;   // 16 keep a PCIe 5 drive's queue full
    LoadStats st;
    // A shared arena (--shared-expert-arena, the replicas): ONE engine reads the experts into it, the others wait and skip the
    // read.  The state word in the file's header says who: 0 nobody, a pid loading, ~0 filled.  An engine that finds a
    // pid that is gone takes the load over (the previous one died mid-read: the arena is read again from the start), so a
    // dead loader never leaves the others waiting, and an engine that waits too long loads it itself.
    constexpr uint64_t kArenaFilled = ~uint64_t{0};
    std::atomic<uint64_t>* arena_state = padded_ ? nullptr : a->shared_state;
    bool arena_leader = false, arena_skip = false;
    if (arena_state != nullptr) {
        const uint64_t me = arena_this_pid();
        const auto t_begin = std::chrono::steady_clock::now();
        bool said = false;
        for (;;) {
            uint64_t cur = arena_state->load(std::memory_order_acquire);
            if (cur == kArenaFilled) { arena_skip = true; break; }
            if (cur == 0 || cur == me) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) { arena_leader = true; break; }
                continue;
            }
            const bool alive = arena_pid_alive(cur);
            if (!alive) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) {
                    std::fprintf(stderr, "strata generate: shared expert arena: engine %llu died while reading it; reading it again\n",
                                 (unsigned long long) cur);
                    arena_leader = true;
                    break;
                }
                continue;
            }
            if (std::chrono::steady_clock::now() - t_begin > std::chrono::minutes(45)) break;   // (loads it on its own)
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata generate: shared expert arena: engine %llu is reading the experts; waiting for it "
                                     "instead of reading them again\n", (unsigned long long) cur);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    std::atomic<int> ready{0};
    std::thread reg;
    if (deferred) {
        int dev = 0;
        cudaGetDevice(&dev);
        reg = std::thread([a, &ready, dev] {
            cudaSetDevice(dev);
            a->register_slices(ready);
        });
    }
    const std::atomic<int>* rp = deferred ? &ready : nullptr;
    if (arena_skip) {
        st.ok = true;
        st.bytes = want;
        st.seconds = 0.0;
        std::fprintf(stderr, "strata generate: shared expert arena: already filled by another engine; the read is skipped\n");
    } else if (from_gguf) {
        st = load_experts_gguf(gguf_, a->data(), lay, readers, unbuffered, rp, padded_ ? &pad_ : nullptr);
    } else {
        if (unbuffered && !padded_) st = load_experts_direct(path, a->data(), loff, lbytes, readers, /*chunk=*/8u << 20, rp);
        if (!unbuffered || padded_ || (!st.ok && st.error.empty()))   // unaligned ranges / the padded layout: the buffered reader
            st = load_experts_ranges(path, a->data(), loff, lbytes, threads, /*chunk=*/8u << 20, rp, padded_ ? &pad_ : nullptr,
                                     /*drop_behind=*/strata::core::page_cache_drop::enabled());   // integrated gfx11 under Linux
    }
    if (reg.joinable()) reg.join();
    std::fprintf(stderr, "strata generate: expert arena read %s (%s)\n", unbuffered ? "unbuffered" : "through the file cache",
                 why.c_str());
    if (!st.ok) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);   // (somebody else may try)
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    if (arena_leader) arena_state->store(kArenaFilled, std::memory_order_release);   // the others may use (and skip reading) it
    if (std::getenv("STRATA_VERIFY_ARENA") != nullptr) {   // tests: the loaded arena's checksum, any loader
        std::fprintf(stderr, "strata generate: expert arena checksum %016llx (%.2f GiB)\n",
                     (unsigned long long) fnv1a64(a->data(), want), (double) want / (1ull << 30));
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before
    std::error_code space_ec;
    const uint64_t free_disk = arena_mmap && from_gguf ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (arena_mmap && from_gguf && !room)
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(a->data(), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    pin_start_.clear(); pin_end_.clear(); pin_dev_.clear(); layer_pcie_.clear();
    ranges_ = false;
    if (a->by_need) {
        // device alias of each registered range's start (device_alias adds the blob's distance from it); one
        // refusal drops the whole table: no PCIe share rather than a wrong pointer
        ranges_ = true;
        for (const auto& r : a->pin_ranges) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + r.first), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ranges_ = false;
                break;
            }
            pin_start_.push_back(r.first);
            pin_end_.push_back(r.first + r.second);
            pin_dev_.push_back((const uint8_t*) d);
        }
        if (!ranges_) {
            pin_start_.clear(); pin_end_.clear(); pin_dev_.clear();
            pinned_bytes_ = 0;
        } else {
            layer_pcie_.assign((size_t) n_layers, 0);
            n_expert_ = n_expert;   // pinned() reads it; the common tail below sets the same value
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert && !layer_pcie_[(size_t) l]; ++e)
                    layer_pcie_[(size_t) l] = pinned(l, e) ? 1 : 0;
        }
    } else if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

void ArenaExpertSource::close() {
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer);
    madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
    return 0;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = (lay.blob_offset(layer, expert) + 4095) & ~(uint64_t) 4095;
    const uint64_t end = (lay.blob_offset(layer, expert) + lay.blob_bytes(layer)) & ~(uint64_t) 4095;
    if (end <= off) return 0;
    if (madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#endif
}

int64_t ArenaExpertSource::pin_range_of(uint64_t off, uint64_t len) const {
    // last range starting at or before the blob; it must also end after it (a blob is inside ONE range: merged
    // neighbours are contiguous, and a blob split by a trimmed page is reported unpinned - the safe answer)
    const auto it = std::upper_bound(pin_start_.begin(), pin_start_.end(), off);
    if (it == pin_start_.begin()) return -1;
    const size_t i = (size_t) (it - pin_start_.begin()) - 1;
    return off + len <= pin_end_[i] ? (int64_t) i : -1;
}

uint64_t ArenaExpertSource::arena_off(int64_t layer, int64_t expert) const {
    return padded_ ? pad_.blob_off(layer, expert) : strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!ranges_) return device_alias(layer, 0) != nullptr;   // the prefix rule (ExpertSource's default)
    return layer >= 0 && (size_t) layer < layer_pcie_.size() && layer_pcie_[(size_t) layer] != 0;
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (ranges_) return pin_range_of(arena_off(layer, expert), lay.blob_bytes(layer)) >= 0;   // the whole blob inside ONE registered range
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (ranges_) {   // pin by need: the range's device base + the blob's offset inside it
        if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
        const auto& rl = strata::kernels::cpu::expert_layout();
        const uint64_t off = arena_off(layer, expert);
        const int64_t i = pin_range_of(off, rl.blob_bytes(layer));
        return i < 0 ? nullptr : pin_dev_[(size_t) i] + (off - pin_start_[(size_t) i]);
    }
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + arena_off(layer, expert);
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    return base_ + arena_off(layer, expert);   // (the padded layout of pin by need too)
}

}  // namespace strata::core

// ---- Foresight swap space (see include/strata/core/foresight_swap.hpp) ------------------------------------------

// Exact sample/filter for the gfx906 Prefill dispatcher in qsa_select.cu.
constexpr int SampleThreads = 256;
constexpr int SampleItems = 1024;
constexpr int SampleTarget = 1280;
constexpr int SampleCap = 2048;
constexpr int SampleMaxBlocks = 1 << 16;
constexpr int SampleWave = 64;
constexpr int SampleBins = 64;
using SampleHistogram = int[SampleThreads / SampleWave][SampleBins];

__device__ __forceinline__ uint64_t sample_key(uint32_t score, int b) {
    return ((uint64_t) score << 16) | (SampleMaxBlocks - 1 - b);
}

struct SampleCut {
    uint64_t lo;
    int shift;
    int trim;
};

// Rank is 1-based and measured in cells (sample probes have unit weight).
// A bin of <= R cells in the exact search holds only one block: only the
// causal tail can have fewer than R cells. It may need a partial selection.
template <bool Probe, int Items>
__device__ __forceinline__ SampleCut sample_rank(const uint64_t (&keys)[Items], int count, int rank,
                                                  int full, int tail, SampleHistogram& hist, int* bin) {
    constexpr int digit_bits = 6;
    const int t = threadIdx.x, lane = t % SampleWave, wave = t / SampleWave;
    uint64_t prefix = 0;
    for (int shift = 48 - digit_bits; shift >= 0; shift -= digit_bits) {
        hist[wave][lane] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (t + j * SampleThreads >= count) break;
            const uint64_t k = keys[j];
            if ((k >> (shift + digit_bits)) != (prefix >> (shift + digit_bits))) continue;
            const int weight = Probe ? 1 : ((int) (0xffffu - (k & 0xffffu)) < full ? R : tail);
            atomicAdd(&hist[wave][(k >> shift) & (SampleBins - 1)], weight);
        }
        __syncthreads();
        if (wave == 0) {
            const int d = SampleBins - 1 - lane;
            int n = 0;
#pragma unroll
            for (int w = 0; w < SampleThreads / SampleWave; ++w) n += hist[w][d];
            int sum = n;
#pragma unroll
            for (int offset = 1; offset < SampleWave; offset *= 2) {
                const int prev = __shfl_up(sum, offset, SampleWave);
                if (lane >= offset) sum += prev;
            }
            if (sum >= rank && sum - n < rank) {
                bin[0] = d;
                bin[1] = rank - (sum - n);
                bin[2] = n;
            }
        }
        __syncthreads();
        prefix |= (uint64_t) bin[0] << shift;
        rank = bin[1];
        const int n = bin[2];
        if (rank == n || n <= (Probe ? 1 : R)) return {prefix, shift, n - rank};
    }
    // The full composite key is unique because it contains the block ID.
    return {prefix, 0, 0};
}

struct SampleCandidates {
    uint32_t score[SampleCap];
    uint16_t id[SampleCap];
};

// The sample proposes a lower cutoff, not a prediction we have to trust. If
// the full scan certifies sufficient cells and all survivors fit, a discarded
// block cannot outrank any selected block. Otherwise the wide kernel retries
// this row. Including the ID in the cutoff also bounds the cache on tied rows.
__global__ void __launch_bounds__(SampleThreads)
block_topk_sample_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                        int64_t cap, int32_t* __restrict__ ids) {
    static_assert(SampleItems % SampleThreads == 0 && SampleCap % SampleThreads == 0);
    __shared__ union {
        SampleCandidates candidates;
        uint32_t bits[SampleMaxBlocks / 32];
    } scratch;
    __shared__ SampleHistogram hist;
    __shared__ int bin[3], found, cut_block, scan[33];
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], full = st[kStepNBid], width = st[kStepWidth];
    const int tail = n_kv - R * full, nb = full + (tail != 0);
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t % SampleWave;
    if (n_kv <= width) {
        for (int i = t; i < n_kv; i += SampleThreads) out[i] = i;
        return;
    }
    // active_blocks includes the possibly empty tail; only nonempty IDs
    // must fit the 16-bit key suffix and bitmap.
    if (full < SampleItems || nb > SampleMaxBlocks) {
        if (t == 0) out[0] = -1;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    uint64_t probes[SampleItems / SampleThreads];
#pragma unroll
    for (int j = 0; j < SampleItems / SampleThreads; ++j) {
        const int i = t + j * SampleThreads;
        const int lo = i * full / SampleItems, hi = (i + 1) * full / SampleItems;
        uint32_t h = (uint32_t) (i + 1) * 0x9e3779b9u;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        const int b = lo + (h ^ (h >> 13)) % (hi - lo);
        probes[j] = sample_key(order_key(sc[b]), b);
    }
    const int rank = min(SampleItems, (SampleTarget * SampleItems + full - 1) / full);
    const uint64_t lower = sample_rank<true>(probes, SampleItems, rank, full, tail, hist, bin).lo;
    if (t == 0) found = 0;
    __syncthreads();

    // One coalesced pass over the live row; one allocation per nonempty wave.
    for (int first = 0; first < nb; first += SampleThreads) {
        const int b = first + t;
        const uint32_t k = b < nb ? order_key(sc[b]) : 0u;
        const bool keep = b < nb && sample_key(k, b) >= lower;
        const uint64_t mask = __ballot(keep);
        if (mask == 0) continue;
        const int leader = __builtin_ctzll(mask);
        const int add = lane == leader ? atomicAdd(&found, __popcll(mask)) : 0;
        const int base = __shfl(add, leader, SampleWave);
        const int i = base + __popcll(mask & ((uint64_t{1} << lane) - 1));
        if (keep && i < SampleCap) {
            scratch.candidates.score[i] = k;
            scratch.candidates.id[i] = b;
        }
    }
    __syncthreads();
    const int count = found;
    // At most one survivor has fewer than R cells; charge the tail deficit
    // even if the tail was not kept. This can only cause a safe retry.
    const bool enough = count * R - (tail ? R - tail : 0) >= width;
    if (!enough || count > SampleCap) {
        if (t == 0) out[0] = -1;    // On this stream the next kernel repairs only marked rows.
        return;
    }
    uint64_t keys[SampleCap / SampleThreads];
#pragma unroll
    for (int j = 0; j < SampleCap / SampleThreads; ++j) {
        const int i = t + j * SampleThreads;
        keys[j] = i < count ? sample_key(scratch.candidates.score[i], scratch.candidates.id[i]) : 0;
    }
    const auto cut = sample_rank<false>(keys, count, width, full, tail, hist, bin);

    // Reuse the candidate buffer for a bitmap. This restores logical order
    // without a second visit to the score row or an ID sort.
    const int words = (nb + 31) / 32;
    for (int i = t; i < words; i += SampleThreads) scratch.bits[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < SampleCap / SampleThreads; ++j) {
        const uint64_t k = keys[j];
        if (t + j * SampleThreads >= count || k < cut.lo) continue;
        const int b = 0xffffu - (k & 0xffffu);
        atomicOr(scratch.bits + b / 32, 1u << (b % 32));
        if (cut.trim && (k >> cut.shift) == (cut.lo >> cut.shift)) cut_block = b;
    }
    __syncthreads();
    const int partial = cut.trim ? cut_block : -1;
    const int words_per_thread = (words + SampleThreads - 1) / SampleThreads;
    const int first = t * words_per_thread, last = min(first + words_per_thread, words);
    int cells = 0;
    for (int i = first; i < last; ++i) {
        const uint32_t mask = scratch.bits[i];
        cells += R * __popc(mask);
        if (tail && i == full / 32 && (mask & (1u << (full % 32)))) cells -= R - tail;
        if (partial >= 0 && i == partial / 32) cells -= cut.trim;
    }
    int total;
    int offset = block_excl_scan<SampleThreads>(cells, scan, total);
    for (int i = first; i < last; ++i) {
        for (uint32_t mask = scratch.bits[i]; mask; mask &= mask - 1) {
            const int b = 32 * i + __ffs(mask) - 1;
            const int w = (b < full ? R : tail) - (b == partial ? cut.trim : 0);
            for (int c = 0; c < w; ++c) out[offset++] = b * R + c;
        }
    }
}

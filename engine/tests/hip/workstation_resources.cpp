#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/executor/prefill/expert_loan.hpp"
#include "strata/state/resident_sequence.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace strata;
namespace {
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
void check(hipError_t e) { require(e == hipSuccess, hipGetErrorString(e)); }
void same(const core::SavedConversation& a, const core::SavedConversation& b) {
    require(a.live.ids == b.live.ids && a.live.gdn() == b.live.gdn() && a.live.ple == b.live.ple &&
            a.live.tails == b.live.tails && a.live.dead == b.live.dead && a.live.block_pos == b.live.block_pos,
            "running state changed across restore");
    for (size_t j = 0; j < a.kv.size(); ++j) {
        const std::array<const core::ConversationBuffer*, 5> x{&a.kv[j].k, &a.kv[j].v, &a.kv[j].k_scale, &a.kv[j].v_scale, &a.kv[j].pooled};
        const std::array<const core::ConversationBuffer*, 5> y{&b.kv[j].k, &b.kv[j].v, &b.kv[j].k_scale, &b.kv[j].v_scale, &b.kv[j].pooled};
        for (size_t i = 0; i < x.size(); ++i) {
            require(x[i]->size() == y[i]->size(), "KV extent changed");
            std::vector<uint8_t> bytes(x[i]->size());
            require(x[i]->visit(0, bytes.size(), [&](const uint8_t* p, size_t n, size_t at) {
                std::memcpy(bytes.data() + at, p, n); return true;
            }), "read source segments");
            require(y[i]->visit(0, bytes.size(), [&](const uint8_t* p, size_t n, size_t at) {
                return !std::memcmp(bytes.data() + at, p, n);
            }), "KV payload changed");
        }
    }
}
void sequence(bool streamed) {
    const auto g = core::kCompiledGeometry;
    const int64_t count = streamed ? 32817 : 273;
    const int64_t capacity = streamed ? 33024 : 512;
    state::ResidentSequence seq(state::ResidentSequenceLayout(g, capacity, streamed ? 32768 : 0), nullptr);
    std::vector<int32_t> ids(count, 42);
    const auto s = core::qsa_shapes(g);
    const state::Int8KvLayout image(s, (count + s.page_size - 1) / s.page_size);
    const auto recurrence = (g.ssm_state_size * g.ssm_state_size * g.ssm_v_heads + g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
    for (int64_t j = 0; j < g.n_gdn_layers(); ++j) check(hipMemset(seq.gdn(j), 0x3c + j, recurrence));
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        const auto q = seq.qsa(j);
        const std::array<void*, 4> pools = streamed ? std::array<void*, 4>{q.host_cpu.k_q, q.host_cpu.v_q, q.host_cpu.k_scale, q.host_cpu.v_scale}
            : std::array<void*, 4>{q.k, q.v, q.k_scale, q.v_scale};
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto bytes = i < 2 ? image.code_bytes() : image.scale_bytes();
            if (streamed) std::memset(pools[i], 31 + j + i, bytes);
            else check(hipMemset(pools[i], 31 + j + i, bytes));
        }
        check(hipMemset(q.index_tail, 0x3a, (s.idx_block - 1) * s.idx_dim * sizeof(float)));
        check(hipMemset(q.index_dead, 0x3b, s.idx_dim * sizeof(float)));
        check(hipMemset(q.index_pooled, 0x3b, (count / s.idx_block + 1) * s.idx_dim * sizeof(float)));
        const int32_t position = count % s.idx_block;
        check(hipMemcpy(q.index_position, &position, sizeof position, hipMemcpyHostToDevice));
    }
    std::string error;
    core::ConversationCheckpoint prefix;
    prefix.ids.assign(ids.begin(), ids.end() - 7);
    seq.publish(prefix.ids);
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        const int32_t position = prefix.ids.size() % s.idx_block;
        check(hipMemcpy(seq.qsa(j).index_position, &position, sizeof position, hipMemcpyHostToDevice));
    }
    require(core::conversation_checkpoint_save(prefix, seq, g, error), error);
    for (int64_t j = 0; j < g.n_gdn_layers(); ++j) {
        const auto first = prefix.gdn().begin() + j * recurrence;
        require(std::all_of(first, first + recurrence, [j](uint8_t v) { return v == 0x3c + j; }),
                "captured recurrence slices are out of order or incomplete");
    }
    seq.publish(std::span(ids).last(7));
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        const auto q = seq.qsa(j);
        check(hipMemset(q.index_dead, 0x3d, s.idx_dim * sizeof(float)));
        check(hipMemset(q.index_pooled + count / s.idx_block * s.idx_dim, 0x3d, s.idx_dim * sizeof(float)));
        const int32_t position = count % s.idx_block;
        check(hipMemcpy(q.index_position, &position, sizeof position, hipMemcpyHostToDevice));
    }
    const std::vector<core::ConversationImageKey> images;
    const std::vector<core::ConversationCheckpoint> checkpoints{prefix};
    const core::ConversationView view{ids, images, checkpoints};
    core::SavedConversation original, restored;
    require(core::conversation_snapshot_save(original, view, seq, g, error), error);
    seq.clear(nullptr);
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        const auto q = seq.qsa(j);
        const std::array<void*, 4> pools = streamed ? std::array<void*, 4>{q.host_cpu.k_q, q.host_cpu.v_q, q.host_cpu.k_scale, q.host_cpu.v_scale}
            : std::array<void*, 4>{q.k, q.v, q.k_scale, q.v_scale};
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto bytes = i < 2 ? image.code_bytes() : image.scale_bytes();
            if (streamed) std::memset(pools[i], 0xef, bytes);
            else check(hipMemset(pools[i], 0xef, bytes));
        }
    }
    require(core::conversation_snapshot_restore(original, seq, g, error) == core::ConversationRestore::restored, error);
    require(seq.committed() == count && seq.ple_previous()[0] == 42 && seq.ple_previous()[1] == 42, "token publication");
    require(core::conversation_snapshot_save(restored, view, seq, g, error), error);
    same(original, restored);
    // A malformed final layer must be rejected before any earlier layer or
    // recurrence write. Poison the saved recurrence to make early writes visible.
    auto malformed = original;
    malformed.live.edit_gdn()[0] ^= 1;
    require(malformed.kv.front().k.visit(0, 1, [](uint8_t* p, size_t, size_t) { *p ^= 1; return true; }), "alter malformed first layer");
    malformed.kv.back().k.resize(0);
    require(core::conversation_snapshot_restore(malformed, seq, g, error) == core::ConversationRestore::invalid,
            "malformed later layer was not rejected");
    require(core::conversation_snapshot_save(restored, view, seq, g, error), error);
    same(original, restored);
    core::ConversationKvReuse reuse;
    reuse.kv = std::move(restored.kv);
    reuse.captured_tokens = reuse.unchanged_tokens = count;
    size_t kept = 0;
    require(core::conversation_snapshot_save(restored, view, seq, g, error, std::move(reuse), &kept), error);
    require(kept > 0, "unchanged pages were not retained");
    same(original, restored);
    // The resident sequence still holds the shared prefix. Damage the tail
    // page to make an incorrect skip visible in the saved image below.
    auto lineage = core::conversation_snapshot_borrow_kv(original, seq, g, count);
    const int64_t whole_pages = prefix.ids.size() / s.page_size;
    const auto q = seq.qsa(0);
    const auto offset = state::Int8KvLayout(s, whole_pages).code_bytes();
    if (offset < image.code_bytes()) {
        if (streamed) std::memset(q.host_cpu.k_q + offset, 0xed, 1);
        else check(hipMemset(q.k + offset, 0xed, 1));
    }
    const auto shared = core::conversation_snapshot_shared_kv(original, lineage, seq, g, prefix.ids.size());
    require(shared.front()[0] == offset && offset > 0, "incorrect shared whole-page extent");
    const auto unrelated = core::conversation_snapshot_shared_kv(restored, lineage, seq, g, prefix.ids.size());
    require(unrelated.front()[0] == 0, "equal data without allocation identity must be copied");
    core::ConversationRestoreTiming transfers;
    require(core::conversation_snapshot_restore_at(original, original.checkpoints.front(), seq, g, error, shared, &transfers) ==
            core::ConversationRestore::restored, error);
    require(transfers.shared > 0 && transfers.device > 0, "missing shared or moving index bytes");
    require(seq.committed() == count - 7, "prefix checkpoint did not publish tokens");
    core::SavedConversation short_image;
    require(core::conversation_snapshot_save(short_image, {prefix.ids, images, checkpoints}, seq, g, error), error);
    if (!streamed) {
        // An auxiliary request may fit the shared checkpoint but not the donor's later turns.
        state::ResidentSequence lane(state::ResidentSequenceLayout(g, prefix.ids.size(), 0), nullptr);
        require(core::conversation_snapshot_restore(original, lane, g, error) == core::ConversationRestore::invalid,
                "oversized full restore accepted");
        require(core::conversation_snapshot_restore_at(malformed, malformed.checkpoints.front(), lane, g, error) ==
                core::ConversationRestore::invalid, "malformed donor accepted for prefix restore");
        require(lane.committed() == 0, "invalid restore published tokens");
        require(core::conversation_snapshot_restore_at(original, original.checkpoints.front(), lane, g, error) ==
                core::ConversationRestore::restored, error);
        core::SavedConversation lane_image;
        lineage.unchanged_tokens = prefix.ids.size();
        require(core::conversation_snapshot_save(lane_image, {prefix.ids, images, checkpoints}, lane, g, error,
                                                 std::move(lineage)), error);
        same(short_image, lane_image);
    }
    require(short_image.live.gdn() == prefix.gdn() && short_image.live.ple == prefix.ple &&
            short_image.live.tails == prefix.tails && short_image.live.dead == prefix.dead &&
            short_image.live.block_pos == prefix.block_pos, "prefix running state not recovered");
    for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
        std::vector<uint8_t> row(s.idx_dim * sizeof(float));
        check(hipMemcpy(row.data(), seq.qsa(j).index_pooled + prefix.ids.size() / s.idx_block * s.idx_dim,
                        row.size(), hipMemcpyDeviceToHost));
        require(std::equal(row.begin(), row.end(), prefix.dead.begin() + j * row.size()), "moving pooled row not recovered");
        for (const auto pair : {std::pair{&original.kv[j].k, &short_image.kv[j].k},
                               std::pair{&original.kv[j].v, &short_image.kv[j].v},
                               std::pair{&original.kv[j].k_scale, &short_image.kv[j].k_scale},
                               std::pair{&original.kv[j].v_scale, &short_image.kv[j].v_scale}}) {
            std::vector<uint8_t> expected(pair.second->size()), got(expected.size());
            require(pair.first->read(expected.data(), 0, expected.size()) && pair.second->read(got.data(), 0, got.size()) && expected == got,
                    "prefix KV not recovered");
        }
    }
    std::cout << (streamed ? "streamed" : "resident") << " INT8 snapshot: " << count
              << " rows, valid state round-trip, retained pages, prefix restore and whole-image prevalidation passed\n";
}
void expert_loan() {
    core::ExpertCache cache;
    std::string error;
    std::vector<int64_t> sizes{769, 1025, 1281};
    require(cache.open_sized(sizes, 1, sizes.size(), error), error);
    std::vector<std::vector<uint8_t>> payloads;
    payloads.reserve(sizes.size());
    std::vector<executor::ExpertSlotBacking> backing;
    for (size_t i = 0; i < sizes.size(); ++i) {
        payloads.emplace_back(sizes[i], 20 + i);
        require(cache.admit(0, i) == static_cast<int32_t>(i), "slot admission");
        backing.push_back({payloads.back().data(), sizes[i]});
        require(cache.fill_slot_queued(i, payloads.back().data(), error, sizes[i]), error);
    }
    require(cache.sync_queued(error), error);
    require(!cache.fill_slot_queued(0, payloads[0].data(), error, cache.slot_room(0) + 1), "oversized copy accepted");
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    {
        executor::ExpertSlotLoan loan(cache, backing, 1500, stream);
        check(hipMemsetAsync(loan.base(), 0xff, loan.capacity(), stream));
        loan.return_slots();
    }
    for (size_t i = 0; i < sizes.size(); ++i) require(cache.verify_slot(i, payloads[i].data(), error, sizes[i]), error);
    check(hipStreamDestroy(stream));
    std::cout << "expert tail loan: async overwrite/refill, stable slots and payload bounds passed\n";
}
}  // namespace

int main() try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    sequence(false);
    sequence(true);
    expert_loan();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

// Real-weight attention-half checks with an expert-cache loan.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/executor/prefill/chunk_workspace.hpp"
#include "strata/executor/prefill/expert_loan.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/state/resident_sequence.hpp"

#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

void check(hipError_t status) { require(status == hipSuccess, hipGetErrorString(status)); }

struct Stream {
    hipStream_t handle = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking)); }
    ~Stream() { (void) hipStreamDestroy(handle); }
};

struct Result {
    std::vector<float> values;
    std::vector<uint8_t> kv;
};

Result run_halves(void* arena, uint64_t bytes, const strata::executor::ChunkWorkspace& workspace,
                  const strata::core::ModelGeometry& g, const strata::core::WeightTable& weights,
                  const strata::core::NativeEmbed& embed, const std::vector<int32_t>& tokens,
                  const strata::kernels::RopeScaling& rope, hipStream_t stream) {
    using namespace strata;
    state::ResidentSequence sequence(state::ResidentSequenceLayout(g, 33024), stream);
    prefill::Gemm gemm;
    auto chunk = workspace.bind(arena, bytes, stream, gemm);
    auto* d_tokens = workspace.tokens(arena);
    auto* embedding = workspace.embedding(arena);
    check(hipMemcpyAsync(d_tokens, tokens.data(), tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    embed.gather_dev(d_tokens, tokens.size(), embedding, stream);
    prefill::gr_broadcast(embedding, chunk.residual, tokens.size(), stream);
    const auto recurrence = g.ssm_state_size * g.ssm_state_size * g.ssm_v_heads;
    const auto convolution = g.ssm_conv_channels * (g.ssm_d_conv - 1);
    model::qwen4::gdn_attention_half(*weights.qwen4_layer(0), g, tokens.size(), sequence.gdn(0),
                                    sequence.convolution(0), chunk, gemm);
    const size_t cols = tokens.size() * g.hc_dim();
    Result result;
    result.values.resize(2 * cols + recurrence + convolution);
    check(hipMemcpyAsync(result.values.data(), chunk.residual, cols * sizeof(float), hipMemcpyDeviceToHost, stream));

    // Exercise a real QSA layer on fixed, finite residuals. This handoff
    // deliberately omits the intervening Qwen4 blocks; it is not model parity.
    auto qsa = workspace.qsa(arena);
    const auto shapes = core::qsa_shapes(g);
    std::vector<int32_t> steps(tokens.size() * kernels::kStepCount);
    for (size_t t = 0; t < tokens.size(); ++t)
        kernels::qsa_step_fill(steps.data() + t * kernels::kStepCount, t, shapes);
    check(hipMemcpyAsync(qsa.steps, steps.data(), steps.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    const auto layer = sequence.qsa(0);
    model::qwen4::qsa_attention_half(*weights.qwen4_layer(g.qsa_interval - 1), g, 0, tokens.size(), sequence.capacity(),
                                    layer, rope, chunk, qsa, gemm);
    check(hipMemcpyAsync(result.values.data() + cols, chunk.residual, cols * sizeof(float), hipMemcpyDeviceToHost, stream));
    check(hipMemcpyAsync(result.values.data() + 2 * cols, sequence.gdn(0), (recurrence + convolution) * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    const auto pages = (tokens.size() + shapes.page_size - 1) / shapes.page_size;
    const size_t codes = pages * shapes.page_size * shapes.n_head_kv * shapes.head_dim;
    const size_t scales = codes / 64 * sizeof(uint16_t);
    result.kv.resize(2 * (codes + scales));
    check(hipMemcpyAsync(result.kv.data(), layer.k, codes, hipMemcpyDeviceToHost, stream));
    check(hipMemcpyAsync(result.kv.data() + codes, layer.v, codes, hipMemcpyDeviceToHost, stream));
    check(hipMemcpyAsync(result.kv.data() + 2 * codes, layer.k_scale, scales, hipMemcpyDeviceToHost, stream));
    check(hipMemcpyAsync(result.kv.data() + 2 * codes + scales, layer.v_scale, scales, hipMemcpyDeviceToHost, stream));
    check(hipStreamSynchronize(stream));
    bool state_changed = false, kv_changed = false;
    for (size_t i = 0; i < result.values.size(); ++i) {
        require(std::isfinite(result.values[i]), "non-finite attention result");
        if (i >= 2 * cols && result.values[i] != 0) state_changed = true;
    }
    for (const auto value : result.kv) kv_changed |= value != 0;
    require(state_changed && kv_changed, "attention did not update resident state");
    return result;
}

}  // namespace

int main(int argc, char** argv) try {
    using namespace strata;
    require(argc == 4, "usage: workstation_chunk_attention PACK TRUNK_GGUF TOKENS_FILE");
    // An odd chunk above the WY dispatch threshold exercises the actual
    // compact QKV and pitched output consumers in the same layer.
    constexpr size_t rows = 257;
    std::vector<int32_t> tokens(rows);
    std::ifstream input(argv[3]);
    for (auto& token : tokens) require(static_cast<bool>(input >> token), "token file is too short");
    const auto shards = gguf_split_paths(argv[2]);
    const GgufFile meta(shards.front());
    core::ModelGeometry g;
    int64_t top_k;
    std::string err;
    require(core::geometry_from_gguf(meta, g, top_k, err), err);
    require(core::compiled_geometry_mismatch(g).empty(), "wrong model geometry");
    for (auto token : tokens) require(token >= 0 && token < g.n_vocab, "token is outside the vocabulary");
    std::set<std::string> skip;
    require(core::NativeDense::served_names(shards, true, skip, err), err);
    skip.insert("token_embd.weight");
    skip.insert("output.weight");
    uint64_t bytes = 0;
    require(core::WeightTable::pool_bytes(argv[1], bytes, err, &skip), err);
    core::DeviceArena canonical(bytes);
    core::WeightTable weights;
    core::NativeDense dense;
    core::NativeEmbed embed;
    require(weights.load(argv[1], canonical.base(), bytes, err, &skip), err);
    require(dense.load(shards, weights, err, true), err);
    require(weights.bind_qwen4(g, err), err);
    require(embed.load(shards, g.n_embd, g.n_vocab, err), err);
    require(kernels::cpu::expert_layout_load(argv[1], g.n_layers, g.n_expert, err), err);
    const auto& expert_layout = kernels::cpu::expert_layout();
    require(expert_layout.native, "not a native expert pack");

    Stream stream;
    executor::ChunkWorkspace workspace(g, rows, 33024, prefill::gemm_dequant_side());
    const kernels::RopeScaling rope;
    state::RopeTables tables(g.n_rot, 33024, rope);
    Result reference;
    {
        core::DeviceArena arena(workspace.bytes());
        reference = run_halves(arena.base(), arena.capacity(), workspace, g, weights, embed, tokens, rope, stream.handle);
    }
    core::ArenaExpertSource source;
    source.set_gguf(argv[2]);
    require(source.open(argv[1], g.n_layers, g.n_expert, 8, err), err);
    core::ExpertCache cache;
    std::vector<int64_t> slot_bytes{static_cast<int64_t>(expert_layout.blob_bytes(0))};
    uint64_t loan_bytes = 0;
    for (int64_t i = 1; loan_bytes < workspace.bytes(); ++i) {
        require(i < g.n_layers * g.n_expert, "not enough experts for the workspace");
        const auto blob_bytes = static_cast<int64_t>(expert_layout.blob_bytes(i / g.n_expert));
        slot_bytes.push_back(blob_bytes);
        loan_bytes += core::ExpertCache::slot_stride(blob_bytes);
    }
    const auto slots = slot_bytes.size();
    require(cache.open_sized(slot_bytes, g.n_layers, g.n_expert, err), err);
    std::vector<executor::ExpertSlotBacking> backing;
    for (size_t i = 0; i < slots; ++i) {
        const int64_t layer = i / g.n_expert, expert = i % g.n_expert;
        const auto* blob = source.blob_at(layer, expert);
        const auto slot = cache.admit(layer, expert);
        require(blob && slot == static_cast<int64_t>(i), "wrong expert slot assignment");
        backing.push_back({blob, slot_bytes[i]});
        require(cache.fill_slot_queued(slot, blob, err, slot_bytes[i]), err);
    }
    require(cache.sync_queued(err), err);
    executor::ExpertSlotLoan loan(cache, backing, workspace.bytes(), stream.handle);
    require(loan.resident_slots() >= 1, "the cache loan took the resident prefix");
    const auto got = run_halves(loan.base(), loan.capacity(), workspace, g, weights, embed, tokens, rope, stream.handle);
    loan.return_slots();
    require(std::memcmp(got.values.data(), reference.values.data(), got.values.size() * sizeof(float)) == 0 &&
            got.kv == reference.kv, "attention or persistent state changed under expert loan");
    for (size_t i = 0; i < slots; ++i)
        require(cache.verify_slot(i, backing[i].blob, err, backing[i].bytes), err);
    std::cout << "Qwen4 GDN and QSA attention halves, " << rows << " fixed tokens: " << got.values.size()
              << " residual and GDN state values and " << got.kv.size()
              << " KV bytes bitwise equal on owned and borrowed workspace; " << slots << " expert slots verified\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

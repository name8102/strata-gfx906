#include "strata/ops/moe.hpp"

#include "strata/diagnostics/operator_trace.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/prefill/kernels.hpp"

#include <cassert>

namespace strata::ops {
namespace {

template<ActivationFormat format>
void check_quantize([[maybe_unused]] F32Rows input, [[maybe_unused]] QuantizedRows<format, true> output) {
    assert(input.data && output.data && input.rows == output.rows && input.columns == output.columns);
    assert(input.stride == input.columns && output.row_bytes == activation_row_bytes(format, input.columns));
}

template<ActivationFormat format>
void check_experts([[maybe_unused]] const ExpertWeights& w, [[maybe_unused]] ExpertBatch batch,
                   [[maybe_unused]] QuantizedRows<format> input, [[maybe_unused]] ExpertScratch scratch,
                   [[maybe_unused]] F32Output output) {
    assert(batch.blobs && batch.starts && batch.groups && batch.destination && batch.token);
    assert(input.data && input.columns == w.n_embd && input.row_bytes == activation_row_bytes(format, w.n_embd));
    assert(reinterpret_cast<uintptr_t>(input.data) % alignof(Q8_1Block) == 0);
    assert(scratch.data && reinterpret_cast<uintptr_t>(scratch.data) % alignof(float) == 0);
    assert(output.data && output.rows >= batch.entry_capacity && output.columns == w.n_embd && output.stride == w.n_embd);
}

template<ActivationFormat format>
void describe_experts(const ExpertWeights& w, ExpertBatch b, QuantizedRows<format> input) {
    diagnostics::operator_dispatch("expert gate_up_type=%d down_type=%d blob=gate/up/down gate_up_row_bytes=%zu down_row_bytes=%zu up_offset=%zu down_offset=%zu K=%lld FF=%lld T=%lld groups_cap=%lld entries_cap=%lld x=%s x_row_bytes=%zu dot=i32 sum=f32 y=f32 dst=%s",
        w.gu_type, w.d_type, w.gu_row, w.d_row, w.up_off, w.down_off, (long long) w.n_embd, (long long) w.n_ff,
        (long long) input.rows, (long long) b.group_capacity, (long long) b.entry_capacity,
        format == ActivationFormat::q8_1 ? "q8_1" : "i8-f32-scale", input.row_bytes,
        w.decode_window ? "token/rank" : "grouped");
}

}  // namespace

ActivationFormat prompt_expert_input(const BoundExpertWeights& weights, int64_t entries, int64_t experts) {
    // Retain the verified density crossover. Test the format independently of
    // the density: a supported tile may run for a tail group with fewer rows.
    if (experts <= 0 || entries < 7 * experts || !weights.tiled_i8)
        return ActivationFormat::q8_1;
    return ActivationFormat::i8;
}

void quantize_expert_input(F32Rows input, Q8Output output, void* stream) {
    check_quantize(input, output);
    kernels::quantize_q8_1_rows(input.data, input.rows, input.columns, output.data, stream);
}

void quantize_expert_input(F32Rows input, QuantizedRows<ActivationFormat::i8, true> output, void* stream) {
    check_quantize(input, output);
    kernels::native_expert_i8_quantize(input.data, input.rows, input.columns, output.data, stream);
}

void routed_experts(const ExpertWeights& w, ExpertBatch b, Q8Rows input,
                    ExpertScratch scratch, F32Output output, void* stream) {
    check_experts(w, b, input, scratch, output);
    describe_experts(w, b, input);
    assert(scratch.bytes >= kernels::native_expert_scratch_bytes(b.entry_capacity, w.n_ff));
    kernels::native_expert_grouped(w, b.blobs, b.starts, b.groups, b.destination, b.token,
                                   b.group_capacity, b.entry_capacity, input.data, scratch.data, output.data, stream);
}

void routed_experts(const ExpertWeights& w, ExpertBatch b, I8Rows input,
                    ExpertScratch scratch, F32Output output, void* stream) {
    check_experts(w, b, input, scratch, output);
    describe_experts(w, b, input);
    assert(scratch.bytes >= kernels::native_expert_i8_scratch_bytes(w, b.entry_capacity, b.group_capacity));
    kernels::native_expert_i8(w, b.blobs, b.starts, b.groups, b.destination, b.token,
                              b.group_capacity, b.entry_capacity, input.data, scratch.data, output.data, stream);
}

void combine_experts(F32Rows routed, F32Rows weights, F32Rows shared, F32Output y, void* stream) {
    assert(routed.rows == weights.rows * weights.columns && y.rows == weights.rows && shared.rows == y.rows);
    assert(routed.columns == y.columns && shared.columns == y.columns);
    assert(routed.stride == y.columns && shared.stride == y.columns && y.stride == y.columns);
    assert(weights.stride == weights.columns);
    if (y.rows == 1) kernels::native_moe_combine(routed.data, weights.data, shared.data, y.data, y.columns, weights.columns, stream);
    else kernels::native_moe_combine_multi(routed.data, weights.data, shared.data, y.data, y.columns, weights.columns, y.rows, stream);
}

void combine_experts(GroupedReduction r, F32Rows shared, F32Output y, void* stream) {
    assert(r.routed.rows == r.route_weights.rows * r.route_weights.columns && y.rows == r.route_weights.rows);
    assert(r.routed.stride == y.columns && shared.stride == y.columns && y.stride == y.columns);
    prefill::moe_combine(r.routed.data, r.row_for_route, r.route_weights.data, shared.data,
                         r.shared_gate_logits, y.data, y.rows, stream);
}

void combine_experts(GroupedReduction r, F16Rows shared, F32Output y, void* stream) {
    assert(r.routed.rows == r.route_weights.rows * r.route_weights.columns && y.rows == r.route_weights.rows);
    assert(r.routed.stride == y.columns && shared.stride == 2 * y.columns && y.stride == y.columns);
    prefill::moe_combine4_f16shared(r.routed.data, r.row_for_route, r.route_weights.data, shared.data,
                                    r.shared_gate_logits, y.data, y.rows, stream, nullptr, false);
}

}  // namespace strata::ops

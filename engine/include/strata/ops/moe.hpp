#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include "strata/ops/matrix.hpp"
#include "strata/ops/quantized_rows.hpp"

namespace strata::ops {

// The tables are device data produced by the executor. For each group, its
// blob contains Gate, Up and Down GGUF matrices, in that order. Each entry
// reads input[token[entry]] and writes output[destination[entry]]. Bounds are
// local to this launch, not to the whole layer.
struct ExpertBatch {
    const unsigned long long* blobs;
    const int32_t* starts;
    const int32_t* groups;
    const int32_t* destination;
    const int32_t* token;
    int64_t group_capacity, entry_capacity;
};

struct ExpertScratch { void* data; size_t bytes; };

// Quantization is explicit: Prefill's sparse fallback and Window both read
// Q8_1, but keep their original quantizers (different FP16 sum rounding).
// The tiled Prefill path uses FP32-scale INT8, then H15 for IQ Down or INT8
// otherwise. Both paths use INT32 block dots, FP32 scaled sums and FP32 output.
inline constexpr int64_t prompt_i8_min_entries_per_expert = 7;
ActivationFormat prompt_expert_input(const BoundExpertWeights& weights, int64_t entries, int64_t experts);
void quantize_expert_input(F32Rows input, Q8Output output, void* stream);
void quantize_expert_input(F32Rows input, QuantizedRows<ActivationFormat::i8, true> output, void* stream);
void routed_experts(const ExpertWeights& weights, ExpertBatch batch, Q8Rows input,
                    ExpertScratch scratch, F32Output output, void* stream);
void routed_experts(const ExpertWeights& weights, ExpertBatch batch, I8Rows input,
                    ExpertScratch scratch, F32Output output, void* stream);

// Compute router logits from FP32 rows and pack the input for both expert paths.
void project_expert_router(F32Rows x, BF16Rows w, F32Output scores, Q8Output q, void* stream);

struct SharedExpertWeights {
    QuantWeightRows gate, up, down;
    BF16Rows scale; // One gate logit per token, not one per output channel.
};
struct SharedExpertScratch {
    F32Output gate, up, scale;
    Q8Output hidden;
};
// Project the ungated shared row and its separate gate logit. The epilogue
// can apply the gate while consuming the row, or materialize it for fallback.
void project_shared_expert(F32Rows input, Q8Rows quantized, const SharedExpertWeights& weights,
                           const SharedExpertScratch& scratch, F32Output output, void* stream);
void apply_shared_expert_gate(F32Output output, const float* gate_logits, void* stream);

// Window outputs are already in token-major, then rank order.
void combine_experts(F32Rows routed, F32Rows route_weights, F32Rows shared, F32Output output, void* stream);

// Prefill writes the routed products in expert order. These device indices
// map a token-major route to its row in the grouped output.
struct GroupedReduction {
    F32Rows routed;
    F32Rows route_weights;
    const int32_t* row_for_route;
    const float* shared_gate_logits;
};
void combine_experts(GroupedReduction routes, F32Rows shared, F32Output output, void* stream);
void combine_experts(GroupedReduction routes, F16Rows shared, F32Output output, void* stream);

struct HcWrite {
    F32Output residual;
    F32Rows inject;
};
// Fused epilogue for compact residual/inject views in the compiled geometry.
// Return false without launching if the vector path is not available.
bool try_combine_experts_hc(F32Rows routed, F32Rows weights, F32Rows ungated_shared,
                            const float* shared_gate_logits, HcWrite hc, void* stream);
bool try_combine_experts_hc(GroupedReduction routes, F32Rows shared, HcWrite hc, void* stream);
bool try_combine_experts_hc(GroupedReduction routes, F16Rows shared, HcWrite hc, void* stream);

}  // namespace strata::ops

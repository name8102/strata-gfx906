#pragma once
#include <cstdint>

namespace strata::kernels {
// Pinned CUDA weighted-reduction contract for one token, k in [1, 15].
// The backend fuses k=2..15; k=1 is its ordinary multiply/contiguous/add path.
// parts: k contiguous F32 rows of n_embd; weights: k F32 values. The first
// product rounds to F32, following products accumulate with FMA in expert order,
// and optional shared is added once afterward. Shared is not router weighted.
// Requires a nonnull ordered stream and disjoint output. No allocation or sync.
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream);
/// n_tok rows (parts [n,k,N], weights [n,k], shared/output [n,N]) in one launch, each as the single call.
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream);

/// Compiled geometry, compact rows and 16-byte aligned parts/shared/residual.
/// Gate shared with one logit per token and update the FP32 residual in place.
void native_moe_combine_hc(const float* parts, const float* weights, const float* shared,
                           const float* shared_gate_logits, float* residual, const float* inject,
                           int n_tok, void* stream);

}  // namespace strata::kernels

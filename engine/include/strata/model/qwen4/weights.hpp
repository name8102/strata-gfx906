#pragma once

#include <array>
#include <cstddef>

namespace strata::core { struct WeightRef; }

namespace strata::model::qwen4 {

// Roles are independent of the representation chosen by the GGUF/pack loader.
// The order makes the attention and FFN HC groups indexable by half.
enum class Role : std::size_t {
    AttnNorm, AttnDown, AttnUp, AttnInject,
    FfnNorm, FfnDown, FfnUp, FfnInject,
    Router, SharedScale, SharedGate, SharedUp, SharedDown,
    GdnQkv, GdnGate, GdnOutput, GdnAlpha, GdnBeta, GdnConv, GdnNorm, GdnDt, GdnA,
    QsaQ, QsaK, QsaV, QsaOutput, QsaQNorm, QsaKNorm, IdxQ, IdxK, IdxQNorm, IdxKNorm,
    Count,
};

inline constexpr std::array<const char*, std::size_t(Role::Count)> role_names{
    "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight",
    "ssm_norm.weight", "ssm_dt.bias", "ssm_a",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
    "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
};

constexpr const char* name(Role role) { return role_names[std::size_t(role)]; }
constexpr Role hc_role(int half, Role attn_role) { return Role(std::size_t(attn_role) + 4 * half); }

struct LayerWeights {
    std::array<const core::WeightRef*, role_names.size()> refs{};
    const core::WeightRef* get(Role role) const { return refs[std::size_t(role)]; }
};

}  // namespace strata::model::qwen4

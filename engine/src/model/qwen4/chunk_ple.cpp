#include "strata/model/qwen4/chunk_ple.hpp"

#include "strata/core/weights.hpp"
#include "strata/diagnostics/operator_trace.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/ops/projection.hpp"
#include "strata/prefill/kernels.hpp"

#include <stdexcept>

namespace strata::model::qwen4 {

kernels::PleWeights bind_ple(const core::WeightTable& weights) {
    const auto weight = [&](const char* suffix) -> const core::WeightRef& {
        const std::string name = std::string("blk.1.ple_") + suffix;
        const auto* w = weights.find(name);
        if (!w || (!w->data && !w->native_data)) throw std::runtime_error("missing PLE weight: " + name);
        return *w;
    };
    const auto require = [&](const char* suffix, core::WeightKind form) {
        const auto& w = weight(suffix);
        if (!w.data || w.kind != form) throw std::runtime_error(std::string("wrong PLE weight storage: ") + suffix);
        return w.data;
    };
    kernels::PleWeights ple;
    const auto& key = weight("key.weight");
    if (key.kind == core::WeightKind::Bf16InF32 && key.data) {
        ple.key_bf16 = static_cast<const uint16_t*>(key.data);
    } else {
        if (!key.native_data) throw std::runtime_error("PLE requires a BF16 or native key projection");
        ple.key_native_data = key.native_data;
        ple.key_native_type = key.native_type;
    }
    using core::WeightKind;
    ple.value_bf16 = static_cast<const uint16_t*>(require("value.weight", WeightKind::Bf16InF32));
    ple.norm_key = static_cast<const float*>(require("norm_key.weight", WeightKind::F32));
    ple.norm_query = static_cast<const float*>(require("norm_query.weight", WeightKind::F32));
    ple.norm_conv = static_cast<const float*>(require("norm_conv.weight", WeightKind::F32));
    const auto& conv = weight("conv1d.weight");
    if (!conv.data || conv.bytes != static_cast<uint64_t>(conv.elements) * sizeof(uint16_t) ||
        (conv.kind != WeightKind::F16InF32 && (conv.kind != WeightKind::Verbatim || conv.quantized())))
        throw std::runtime_error("PLE convolution requires FP16 weights");
    ple.conv1d_f16 = static_cast<const uint16_t*>(conv.data);
    return ple;
}

void ple_chunk(const kernels::PleWeights& w, const core::ModelGeometry& g, int64_t rows,
               const float* embedding, float* history, ChunkAttention& x, ops::Projection& gemm) {
    diagnostics::operator_dispatch("ple rows=%lld embedding=f32 key=%s value=bf16 projection=f32 accum=projection-policy query/key/history=f32 conv-weight=f16 order=oldest-to-newest update=chunk",
                                   (long long)rows, w.key_bf16 ? "bf16" : "native-gguf");
    const auto n = g.n_embd, d = g.hc_dim();
    auto* stream = gemm.stream();
    // PLE runs before either attention half, so the attention workspace is idle.
    if (w.key_bf16) {
        prefill::to_bf16(embedding, x.normalized, rows * n, stream);
        gemm.bf16(x.normalized, w.key_bf16, x.qkv, rows, d, n);
    } else {
        prefill::to_f16(embedding, x.normalized, rows * n, stream);
        gemm.native(x.normalized, w.key_native_type, w.key_native_data, x.qkv, rows, d, n);
        prefill::to_bf16(embedding, x.normalized, rows * n, stream);
    }
    gemm.bf16(x.normalized, w.value_bf16, x.output, rows, n, n);
    kernels::native_ple_postops_batch(x.qkv, x.residual, x.output, history, w, x.convolved, x.up,
                                     x.row_scale, static_cast<int>(rows), stream);
}

}  // namespace strata::model::qwen4

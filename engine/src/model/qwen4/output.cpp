#include "strata/model/qwen4/output.hpp"

#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace strata::model::qwen4 {

HeadWeights bind_head(const core::WeightTable& weights) {
    const auto bind = [&](const char* name, core::WeightKind kind) {
        const auto* w = weights.find(name);
        if (!w || !w->data || w->kind != kind) throw std::runtime_error(std::string("invalid LM head weight: ") + name);
        return w->data;
    };
    return {static_cast<const float*>(bind("output_hc_norm.weight", core::WeightKind::F32)),
            static_cast<const uint16_t*>(bind("output_hc_down.weight", core::WeightKind::Bf16InF32)),
            static_cast<const uint16_t*>(bind("output_hc_up.weight", core::WeightKind::Bf16InF32))};
}

uint64_t prefill_head_scratch_bytes(const core::ModelGeometry& g) {
    return kernels::gr_workspace_bytes({g.n_embd, g.hc, g.hc_lr});
}

void prefill_head_mix(const HeadWeights& w, const core::ModelGeometry& g, const float* residual,
                      void* scratch, float* mixed, float* inject, void* stream) {
    const kernels::GrShapes shapes{g.n_embd, g.hc, g.hc_lr};
    kernels::GrWorkspace work;
    kernels::gr_workspace_init(shapes, scratch, work);
    kernels::gr_read(residual, w.norm, w.down, w.up, nullptr, static_cast<float>(g.rms_eps), shapes, work, mixed, inject, stream);
}

void window_head_mix(const HeadWeights& w, const core::ModelGeometry& g, const float* residual,
                     float* scratch, float* low, float* scales, float* mixed, int width, void* stream) {
    if (width > kernels::kFusedGrMaxT) {
        for (int first = 0; first < width; first += kernels::kFusedGrMaxT)
            window_head_mix(w, g, residual+first*g.hc_dim(), scratch, low+first*g.hc_lr,
                            scales+first*g.hc, mixed+first*g.n_embd,
                            std::min(kernels::kFusedGrMaxT, width-first), stream);
        return;
    }
    std::array<kernels::FusedGrArgs, kernels::kFusedGrMaxT> args;
    for (int t = 0; t < width; ++t) {
        auto& head = args[t];
        head.R = residual + t * g.hc_dim();
        head.w_norm = w.norm;
        head.w_down = w.down;
        head.w_up = w.up;
        head.eps = g.rms_eps;
        head.lo = low + t * g.hc_lr;
        head.rs = scales + t * g.hc;
        head.mixed = mixed + t * g.n_embd;
    }
    kernels::fused_gr_read_multi(args.data(), width, scratch, stream);
}

}  // namespace strata::model::qwen4

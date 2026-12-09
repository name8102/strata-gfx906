#include "strata/model/qwen4/output.hpp"

#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"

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
                     float* scratch, float* low, float* scales, float* mixed, void* stream) {
    kernels::FusedGrArgs head;
    head.R = residual;
    head.w_norm = w.norm;
    head.w_down = w.down;
    head.w_up = w.up;
    head.eps = g.rms_eps;
    head.lo = low;
    head.rs = scales;
    head.mixed = mixed;
    kernels::fused_gr_read_multi(&head, 1, scratch, stream);
}

}  // namespace strata::model::qwen4

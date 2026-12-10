#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/model/qwen4/output.hpp"
#include "strata/ops/expert_weights.hpp"

#include <span>
#include <string_view>

namespace strata::core { class NativeEmbed; class NativeHead; class WeightTable; }
namespace strata::kernels { class PleTable; struct PleConsts; struct RopeScaling; }

namespace strata::model::qwen4 {

// Borrowed immutable model bindings and the host PLE reader. Neither the
// model nor this view owns an active sequence or any executor workspace.
struct ModelView {
    const core::ModelGeometry& geometry;
    const core::WeightTable& weights;
    const core::NativeEmbed& embed;
    const core::NativeHead& head;
    kernels::PleTable& ple;
    const kernels::PleConsts& ple_constants;
    const kernels::RopeScaling& rope;
    const kernels::PleWeights& ple_weights;
    HeadWeights head_weights;
    std::span<const ops::BoundExpertWeights> experts;
    bool trace_operators;
    std::string_view qsa_fixture;
    int qsa_fixture_layer = -1;
    bool qsa_fixture_last = false;
    std::string_view moe_fixture;
    int moe_fixture_layer = -1;
};

}  // namespace strata::model::qwen4

#pragma once

namespace strata::runtime { class InferenceEngine; }

namespace strata::app {
int serve(runtime::InferenceEngine& engine, int width, double draft_confidence);
}

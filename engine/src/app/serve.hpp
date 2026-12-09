#pragma once

#include <string>

namespace strata::runtime { class InferenceEngine; }

namespace strata::app {
int serve(runtime::InferenceEngine& engine, int width, double draft_confidence, const std::string& dump_logits);
}

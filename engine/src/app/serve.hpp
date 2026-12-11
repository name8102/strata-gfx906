#pragma once

#include <string>

namespace strata::runtime { struct EngineConfig; }

namespace strata::app {
int serve(const runtime::EngineConfig& config, int width, double draft_confidence, const std::string& dump_logits);
}

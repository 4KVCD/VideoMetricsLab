// CLI adapter for quality gates (vml/quality_gates.h: `--require`, `--fail-on-segments`).
// Any failed gate causes `compare` to exit with exit_gate_failed (3).
#pragma once

#include <string>
#include <vector>

#include "vml/quality_gates.h"

namespace vml::cli {

struct TestVideo;

// Builds a GateVideo view of `video` for quality-gate evaluation.
GateVideo gate_video(const TestVideo& video);

// Formats per-video quality-gate pass/fail summaries printed after the score tables.
std::string gate_text(const std::vector<TestVideo>& videos);

}  // namespace vml::cli

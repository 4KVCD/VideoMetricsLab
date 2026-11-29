// The command line's quality gates (vml/quality_gates.h: --require,
// --fail-on-segments): a video below a bar makes the command's exit code
// exit_gate_failed.
#pragma once

#include <string>
#include <vector>

#include "vml/quality_gates.h"

namespace vml::cli {

struct TestVideo;

// What the checks read of `video`.
GateVideo gate_video(const TestVideo& video);

// The checks of each video that has any, as text after the tables.
std::string gate_text(const std::vector<TestVideo>& videos);

}  // namespace vml::cli

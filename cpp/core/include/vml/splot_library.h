// Process-wide loader for the splot AV2 decoder library (native/av2/splot_api.h),
// used for AV2 probing (av2_probe.cpp) and Video Compare playback. GPU-metric
// software decoders receive the loaded handle via decoder_library.cpp.
#pragma once

#include <optional>
#include <string>

#include "av2/splot_api.h"
#include "vml/platform/library.h"

namespace vml {

struct SplotLibrary {
    std::optional<platform::DynamicLibrary> library;  // nullopt if unavailable
    SplotCalls calls;
    std::string problem;  // reason unavailable (e.g. "splot is not bundled")
};

const SplotLibrary& splot_library();

// Builds default splot decoder settings: CPU thread count, default in-flight
// frames, and film-grain synthesis toggled by `apply_grain`.
SplotSettings splot_settings(const SplotCalls& calls, bool apply_grain);

}  // namespace vml

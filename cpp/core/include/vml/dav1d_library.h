// Process-wide loader for the dav1d AV1 decoder library (native/dav1d/dav1d_api.h),
// shared by Video Compare playback and self-tests. GPU-metric software decoders
// receive the loaded handle via decoder_library.cpp.
#pragma once

#include <optional>
#include <string>

#include "dav1d/dav1d_api.h"
#include "vml/platform/library.h"

namespace vml {

struct Dav1dLibrary {
    std::optional<platform::DynamicLibrary> library;  // nullopt if unavailable
    Dav1dCalls calls;
    std::string problem;  // reason unavailable (e.g. "dav1d is not bundled")
};

const Dav1dLibrary& dav1d_library();

}  // namespace vml

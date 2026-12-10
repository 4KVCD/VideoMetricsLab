// What a run needs to know about this PC.
#pragma once

#include <string>

#include "vml/hardware_decoding.h"

namespace vml {

// What a run needs to know about this PC, found once.
struct RunEnvironment {
    std::string ffmpeg;          // the program
    std::string ffmpeg_version;  // "9.0.1", or "unknown"
    std::string ffmpeg_build;    // "9.1-full_build-www.gyan.dev" (ToolStatus::build), or ""
    std::string ffprobe;         // the program, which reads a stream's configuration for the app's decoders
    DecodingCapabilities decoding;
    unsigned cores = 1;          // libvmaf's threads for "Auto"
};

}  // namespace vml

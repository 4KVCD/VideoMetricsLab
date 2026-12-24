// Host environment snapshot passed into scoring runs (tools, capabilities, cores).
#pragma once

#include <string>

#include "vml/hardware_decoding.h"

namespace vml {

// Machine/tool configuration gathered once before starting a run.
struct RunEnvironment {
    std::string ffmpeg;          // path to ffmpeg executable
    std::string ffmpeg_version;  // e.g. "9.0.1", or "unknown"
    std::string ffmpeg_build;    // ToolStatus::build, or ""
    std::string ffprobe;         // path to ffprobe executable
    DecodingCapabilities decoding;
    unsigned cores = 1;           // logical cores used for libvmaf "Auto" threads
    unsigned physical_cores = 0;  // 0 = unknown (automatic_cpu_threads)
};

}  // namespace vml

// Backend queries for the application and front ends. Keep engine types inside core.
#pragma once

#include <optional>
#include <string>

#include "vml/backend_facts.h"
#include "vml/cancel.h"

namespace vml {

struct VideoInfo;

// Probes and caches the GPU VMAF backend (isolated child process when configured).
// Cancelled probes throw Cancelled without caching.
GpuVmafBackend gpu_vmaf_backend(const CancelToken& cancel, bool check_12_bit = false);

// Cached probe_v1() result, executed in an isolated child process when configured.
V1Probe v1_available(const CancelToken& cancel);

// Returns the bundled libvmaf-fast release tag (e.g. "v1.5"), or "unknown".
std::string libvmaf_fast_version();

// Same colour validation as scoring, without exposing the conversion descriptors.
std::optional<std::string> hdr_colour_error(const VideoInfo& source, const VideoInfo& test);

}  // namespace vml

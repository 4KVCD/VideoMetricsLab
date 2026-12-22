// Probes AV2 files (unsupported by ffprobe) in an isolated child process using
// splot to extract dimensions, bit depth, color tags, film grain, frame count, and fps.
#pragma once

#include <filesystem>
#include <span>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// True if `path` is a supported AV2 container (IVF, Matroska/WebM, or Section 5 OBU).
bool is_av2_file(const std::filesystem::path& path);

// Probes `path` via isolated task "av2-probe" (codec "av2", format "ivf"/"matroska"/"obu").
// Throws ProbeError on decode/read failure or Cancelled if cancelled.
VideoInfo probe_av2(const std::filesystem::path& path, const CancelToken& cancel);

// Isolated child-process handler for task "av2-probe" (`{"path"}` -> metadata JSON).
nlohmann::json av2_probe_task(const nlohmann::json& request);

// Returns how many pictures are shown before the last packet's first one. `packet_times` are the packets' container
// times, in order; `decoded` is how many pictures were decoded before the last packet, which is more where a stream
// ends with pictures decoded early and shown without a packet of their own. Returns `decoded` where no count fits
// evenly spaced pictures (variable frame rate).
long long pictures_before_last_packet(std::span<const long long> packet_times, long long decoded);

// Converts `av2_probe_task()` JSON output into a VideoInfo.
VideoInfo av2_info_from(const std::filesystem::path& path, const nlohmann::json& result);

}  // namespace vml

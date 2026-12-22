// Probes AV2 files (unsupported by ffprobe) in an isolated child process using
// splot to extract dimensions, bit depth, color tags, film grain, frame count, and fps.
#pragma once

#include <filesystem>
#include <span>

#include <nlohmann/json.hpp>

#include "vml/av2_stream.h"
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

// The frame rate of `pictures` shown in `ticks` of `time_base`. A container's times are rounded (to 1 ms in
// Matroska), so the frame duration it states, `stated_ns` (0: none), gives the rate where the times agree with it.
double av2_frame_rate(long long pictures, long long ticks, Rational time_base, long long stated_ns);

// The colour a video has: what its `stream` states, and what only its container's `track` states for the rest.
av2::Colour av2_colour(const av2::Colour& stream, const av2::Colour& track);

// Converts `av2_probe_task()` JSON output into a VideoInfo.
VideoInfo av2_info_from(const std::filesystem::path& path, const nlohmann::json& result);

}  // namespace vml

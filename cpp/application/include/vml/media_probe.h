// Application-layer facade for single-file ffprobe metadata probing.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml::media_probe {

// Probes `path` via `ffprobe`. Throws ProbeError or Cancelled.
VideoInfo probe(const std::filesystem::path& path, const std::string& ffprobe,
                const CancelToken& cancel = CancelToken());

// Completes a raw stream's VideoInfo by counting frames and applying its header frame rate.
VideoInfo raw_stream_as_found(VideoInfo info, const std::string& ffprobe, const CancelToken& cancel,
                              std::string* prefix = nullptr);

// Reads the frame rate stored in a raw stream's headers, or std::nullopt if absent/unverified.
std::optional<double> frame_rate_in_stream(const VideoInfo& info, const std::string& ffprobe,
                                           const CancelToken& cancel);

}  // namespace vml::media_probe

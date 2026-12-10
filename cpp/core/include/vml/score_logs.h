// The scores FFmpeg's libvmaf and xpsnr filters write.
#pragma once

#include <filesystem>
#include <optional>

#include "vml/results.h"

namespace vml {

// The per-frame scores in libvmaf's JSON log, and XPSNR's from the xpsnr
// filter's stats file when there is one, timed at `fps`.
FrameScores parse_libvmaf_log(const std::filesystem::path& log, double fps,
                              const std::optional<std::filesystem::path>& xpsnr_log);

}  // namespace vml

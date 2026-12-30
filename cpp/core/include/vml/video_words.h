// Formats structured VideoView and BackupUsed values into user-facing text
// (golden reference in tests/reference/video_words.txt).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "vml/run_status.h"
#include "vml/video_view.h"
#include "vml/wording.h"

namespace vml {

// Formatted progress lines for a running video (excluding its name and bar), e.g.:
//     38.2%   0:02:10 remaining
//     CPU metrics: PSNR, SSIM, XPSNR   52.0% (212.4 fps, 0:00:20 remaining)
//     GPU metrics 1–2 of 4: VMAF NEG, SSIMULACRA2   31.5% (158.9 fps, 0:00:41 remaining)
//     Decoder: Source: GPU, test video: GPU
// Ordinal ranges ("1–2 of 4") appear only when a device runs metrics sequentially.
struct VideoProgressText {
    std::string percent;              // percentage or "<N> frames done"; empty before first frame
    std::string beside;               // ETA or activity text; empty if unknown
    std::vector<std::string> places;  // CPU and/or GPU summary lines
    std::string decoder;              // decode placement line; empty if unknown
    bool operator==(const VideoProgressText&) const = default;
};

// Formats `view` into VideoProgressText (`source_only` for resolution tests decoding only the source).
VideoProgressText format_video_progress(const VideoView& view, bool source_only = false, const Wording& wording = english());

// Formats a single-line CLI progress string for `name` fitting within `width`
// characters, progressively eliding details, middle of `name`, and per-device stats.
std::string video_line(const std::string& name, const VideoView& view, std::size_t width, bool source_only = false);

// Formats a fallback note for display under finished scores, e.g.
// "VMAF NEG: calculated on the CPU because of a GPU error (device lost)".
std::string format_fallback_note(const BackupUsed& backup, const Wording& wording = english());

}  // namespace vml

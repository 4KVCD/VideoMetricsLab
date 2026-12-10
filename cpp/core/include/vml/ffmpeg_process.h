// A run's FFmpegs side by side, each decoding one video into a pipe of the app's, and
// how they ended.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/run_status.h"

namespace vml {

// Whether an FFmpeg that wrote frames into a pipe of the app's ended because
// a write into it failed under heavy load: on Windows, which refuses writes
// into a full pipe, its exit code, -22, and its output's word that writing
// had failed; on macOS and Linux, its muxer's word that a write failed with
// "No buffer space available" (ENOBUFS, from the socket-pair pipe).
bool refused_frame_write(int exit_code, std::string_view ffmpeg_errors);

// How an FFmpeg of a run ended.
struct FfmpegOutcome {
    int exit_code = 0;
    std::string errors;
    std::size_t command = 0;  // which of the run's commands it is
};

// Runs two FFmpegs side by side, each decoding one video into a pipe of the
// app's: the first reports the progress (none without `on_progress`), and
// one that fails ends the other. Returns the outcome of the first to fail of
// those whose pipe the app did not close (`closed_by_app`, by command), else
// of the first to fail, or the first's. `take_descriptors` gives what a
// command inherits, asked as it starts: a command that never starts leaves
// its pipe to be closed by its owner. Throws Cancelled, platform::ProcessError
// when one cannot start, and VideoSizeChanged when one rebuilt its filters,
// naming its video of `videos`, the one each command decodes (both are ended
// then).
FfmpegOutcome run_ffmpeg_pair(const std::vector<std::vector<std::string>>& commands,
                              const std::vector<std::filesystem::path>& videos,
                              const std::function<std::vector<int>(std::size_t)>& take_descriptors,
                              const std::function<bool(std::size_t)>& closed_by_app, long long total_frames,
                              const ProgressCallback& on_progress, const CancelToken& cancel,
                              const std::filesystem::path& folder);

}  // namespace vml

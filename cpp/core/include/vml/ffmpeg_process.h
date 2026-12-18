// Concurrent FFmpeg pair runner for dual-pipe video decoding.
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

// Returns true if an FFmpeg pipe-writer exited due to pipe backpressure under
// heavy load: exit code -22 + write error on Windows, or ENOBUFS
// ("No buffer space available") from the socket-pair pipe on macOS/Linux.
bool refused_frame_write(int exit_code, std::string_view ffmpeg_errors);

// Exit status and captured stderr of a single FFmpeg process.
struct FfmpegOutcome {
    int exit_code = 0;
    std::string errors;
    std::size_t command = 0;  // index into the launched command list
};

// Runs two FFmpeg processes concurrently, each writing decoded frames into an
// app-owned pipe. Command 0 drives `on_progress`; if either fails, the other
// is terminated. Returns the first failure whose pipe was not intentionally
// closed by the app (`closed_by_app`), else the first failure, else command 0's
// outcome. `take_descriptors` supplies inherited FDs at launch time. Throws
// Cancelled, platform::ProcessError on spawn failure, or VideoSizeChanged
// (terminating both) if either FFmpeg reconfigures its filtergraph mid-stream.
FfmpegOutcome run_ffmpeg_pair(const std::vector<std::vector<std::string>>& commands,
                              const std::vector<std::filesystem::path>& videos,
                              const std::function<std::vector<int>(std::size_t)>& take_descriptors,
                              const std::function<bool(std::size_t)>& closed_by_app, long long total_frames,
                              const ProgressCallback& on_progress, const CancelToken& cancel,
                              const std::filesystem::path& folder);

}  // namespace vml

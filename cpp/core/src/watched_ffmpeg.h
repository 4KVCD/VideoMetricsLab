// An FFmpeg program as the app's runs watch theirs (ffmpeg_process.cpp):
// its error output read for FFmpeg rebuilding its filters partway (a video's
// size changed: size_changes.h), and the program attached to a run's Cancel
// and Pause while this lives. FFmpeg's runs (run_ffmpeg, run_ffmpeg_pair),
// Vship's FrameStream and the black-bar detection start theirs so; each
// keeps its own reading of the output, its ending and its error text.
// Private to vml_core.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "vml/cancel.h"
#include "vml/platform/process.h"
#include "vml/size_changes.h"

namespace vml {

class WatchedFfmpeg {
public:
    // Starts `command` with `options`, whose on_error_line is the watch's,
    // and attaches it to `cancel`; with no token it is not attached, and the
    // caller ends it itself. Throws platform::ProcessError if it cannot be
    // started.
    WatchedFfmpeg(const std::vector<std::string>& command, platform::ProcessOptions options,
                  const CancelToken* cancel);
    // Neither copied nor moved: the token holds the program by its address.
    WatchedFfmpeg(const WatchedFfmpeg&) = delete;
    WatchedFfmpeg& operator=(const WatchedFfmpeg&) = delete;

    platform::ChildProcess& process() { return process_; }

    // What FFmpeg has said of rebuilding its filters: true once it did. Its
    // lines are read on a thread of their own, so this can turn true at any
    // time; once the program has ended and standard_error() returned, every
    // line has been read.
    const FilterRebuild& rebuild() const { return *rebuild_; }

private:
    std::shared_ptr<FilterRebuild> rebuild_;  // shared with the thread reading the error output
    platform::ChildProcess process_;
    // Last, so that it lets go of the program before the program is ended.
    std::optional<CancelToken::Attached> attached_;
};

}  // namespace vml

// RAII wrapper for an FFmpeg child process (ffmpeg_process.cpp): monitors stderr for
// mid-stream filter graph rebuilds (size_changes.h) and attaches the process to an optional
// CancelToken for cancel/pause handling. Used by run_ffmpeg, run_ffmpeg_pair, FrameStream,
// and black-bar detection. Private to vml_core.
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
    // Starts `command` with `options` (wiring on_error_line to `rebuild_`) and attaches to
    // `cancel` if non-null. Throws platform::ProcessError on launch failure.
    WatchedFfmpeg(const std::vector<std::string>& command, platform::ProcessOptions options,
                  const CancelToken* cancel);
    // Non-copyable/non-movable: CancelToken::Attached holds a pointer to `process_`.
    WatchedFfmpeg(const WatchedFfmpeg&) = delete;
    WatchedFfmpeg& operator=(const WatchedFfmpeg&) = delete;

    platform::ChildProcess& process() { return process_; }

    // Filter-rebuild tracker updated on the stderr reader thread; guaranteed complete once
    // the process exits and standard_error() returns.
    const FilterRebuild& rebuild() const { return *rebuild_; }

private:
    std::shared_ptr<FilterRebuild> rebuild_;  // Shared with stderr reader thread
    platform::ChildProcess process_;
    // Declared last so CancelToken detaches before ChildProcess destroys.
    std::optional<CancelToken::Attached> attached_;
};

}  // namespace vml

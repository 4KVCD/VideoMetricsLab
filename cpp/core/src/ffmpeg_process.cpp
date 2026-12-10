// FFmpeg's processes (ffmpeg_process.h): one FFmpeg run to its end, or a
// pair of them, watched for their progress, for Cancel and Pause, and for
// a video whose size changes (WatchedFfmpeg, watched_ffmpeg.h).

#include "vml/ffmpeg_process.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <regex>

#include "ffmpeg_run_parts.h"
#include "vml/ffmpeg_log.h"
#include "vml/joining_thread.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"
#include "watched_ffmpeg.h"

namespace vml {

namespace {

// FFmpeg's -progress output, which writes each update as key=value lines:
// the latest fps is reported with every frame= line, and the last frame
// with the line that ends the last update.
class ProgressLines {
public:
    void read(const std::string& line, long long total_frames, const ProgressCallback& on_progress) {
        static const std::regex frame_line(R"(^frame=(\d+))");
        static const std::regex fps_line(R"(^fps=\s*([\d.]+))");
        std::smatch match;
        if (std::regex_search(line, match, fps_line)) {
            last_fps_ = python_float(match[1].str()).value_or(last_fps_);
        } else if (std::regex_search(line, match, frame_line) && on_progress) {
            frames_ = std::stoll(match[1].str());
            on_progress(frames_, whole_so_far(frames_, total_frames), last_fps_);
        } else if (line.starts_with("progress=end") && on_progress) {
            on_progress(frames_, frames_, last_fps_);
        }
    }

private:
    double last_fps_ = 0.0;
    long long frames_ = 0;
};

// The options of an FFmpeg run in `folder` which inherits `inherited` (its
// pipes' ends).
platform::ProcessOptions run_options(const std::filesystem::path& folder, std::vector<int> inherited = {}) {
    platform::ProcessOptions options{folder};
    options.inherited_descriptors = std::move(inherited);
    return options;
}

// `options` with FFmpeg's error lines told to `rebuild`.
platform::ProcessOptions watched_by(const std::shared_ptr<FilterRebuild>& rebuild,
                                    platform::ProcessOptions options) {
    options.on_error_line = rebuild_watcher(rebuild);
    return options;
}

}  // namespace

WatchedFfmpeg::WatchedFfmpeg(const std::vector<std::string>& command, platform::ProcessOptions options,
                             const CancelToken* cancel)
    : rebuild_(std::make_shared<FilterRebuild>()),
      process_(platform::ChildProcess::start(command, watched_by(rebuild_, std::move(options)))) {
    if (cancel != nullptr) {
        attached_.emplace(cancel->attach(process_));
    }
}

namespace run_parts {

// Runs one FFmpeg command, reporting its progress. Throws Cancelled, and
// VideoSizeChanged when FFmpeg rebuilt its filters (it is ended then: what it
// scores after is not the run's).
FfmpegOutcome run_ffmpeg(const std::vector<std::string>& command, long long total_frames,
                         const ProgressCallback& on_progress, const CancelToken& cancel,
                         const std::filesystem::path& folder) {
    cancel.throw_if_cancelled();  // not one more FFmpeg after a Cancel
    WatchedFfmpeg watched(command, run_options(folder), &cancel);
    platform::ChildProcess& ffmpeg = watched.process();
    ProgressLines progress;
    while (const std::optional<std::string> line = ffmpeg.read_line()) {
        if (cancel.cancelled() || watched.rebuild()) {
            ffmpeg.terminate();
            break;
        }
        progress.read(*line, total_frames, on_progress);
    }
    const int code = ffmpeg.wait();
    cancel.throw_if_cancelled();
    // Waits for the error output's end, and so its lines. As a failure gives
    // it: without what differs from run to run.
    std::string errors = repeatable_ffmpeg_text(ffmpeg.standard_error());
    if (watched.rebuild()) {
        throw VideoSizeChanged(std::nullopt, watched.rebuild().size());
    }
    return FfmpegOutcome{code, std::move(errors)};
}

}  // namespace run_parts

FfmpegOutcome run_ffmpeg_pair(const std::vector<std::vector<std::string>>& commands,
                              const std::vector<std::filesystem::path>& videos,
                              const std::function<std::vector<int>(std::size_t)>& take_descriptors,
                              const std::function<bool(std::size_t)>& closed_by_app, long long total_frames,
                              const ProgressCallback& on_progress, const CancelToken& cancel,
                              const std::filesystem::path& folder) {
    cancel.throw_if_cancelled();
    // Held by pointer: a WatchedFfmpeg stays where it was made.
    std::vector<std::unique_ptr<WatchedFfmpeg>> ffmpegs;
    for (std::size_t index = 0; index < commands.size(); ++index) {
        ffmpegs.push_back(
            std::make_unique<WatchedFfmpeg>(commands[index], run_options(folder, take_descriptors(index)), &cancel));
    }
    const auto any_rebuilt = [&ffmpegs] {
        return std::any_of(ffmpegs.begin(), ffmpegs.end(),
                           [](const auto& ffmpeg) { return static_cast<bool>(ffmpeg->rebuild()); });
    };
    std::vector<FfmpegOutcome> outcomes(ffmpegs.size());
    std::vector<char> done(ffmpegs.size(), 0);
    std::vector<char> ended_here(ffmpegs.size(), 0);  // ended because of the other, or Cancel
    std::mutex mutex;
    std::condition_variable changed;
    // The FFmpegs that failed, in the order they did. The first is the
    // cause, unless the app closed its pipe: once one video's frames stop,
    // the app closes both, and the other FFmpeg can fail of that before the
    // one that stopped them has ended.
    std::vector<std::size_t> failed;
    const auto read = [&](std::size_t index) {
        platform::ChildProcess& ffmpeg = ffmpegs[index]->process();
        ProgressLines progress;
        while (const std::optional<std::string> line = ffmpeg.read_line()) {
            if (index == 0) {
                progress.read(*line, total_frames, on_progress);
            }
        }
        const int code = ffmpeg.wait();
        // As a failure gives it: without what differs from run to run.
        std::string errors = repeatable_ffmpeg_text(ffmpeg.standard_error());
        {
            const std::lock_guard lock(mutex);
            outcomes[index] = FfmpegOutcome{code, std::move(errors), index};
            done[index] = 1;
            if (code != 0) {
                failed.push_back(index);
            }
        }
        changed.notify_all();
    };
    std::vector<JoiningThread> readers;
    try {
        for (std::size_t index = 0; index < ffmpegs.size(); ++index) {
            readers.emplace_back([&read, index] { read(index); });
        }
    } catch (const std::exception& error) {
        // Each needs its reader: both are ended, which ends a reader that
        // started, joined as this throws on.
        for (const std::unique_ptr<WatchedFfmpeg>& ffmpeg : ffmpegs) {
            ffmpeg->process().terminate();
        }
        throw platform::ProcessError(std::string("no thread to read its output: ") + error.what());
    }
    {
        // Cancel ends both, and one failing ends the other: its frames would
        // have nothing to be paired with.
        std::unique_lock lock(mutex);
        while (std::find(done.begin(), done.end(), 0) != done.end()) {
            changed.wait_for(lock, std::chrono::milliseconds(100));
            if (cancel.cancelled() || !failed.empty() || any_rebuilt()) {
                for (std::size_t index = 0; index < ffmpegs.size(); ++index) {
                    if (done[index] == 0 && ended_here[index] == 0) {
                        ffmpegs[index]->process().terminate();
                        ended_here[index] = 1;
                    }
                }
            }
        }
    }
    readers.clear();  // waits for them
    cancel.throw_if_cancelled();
    for (std::size_t index = 0; index < ffmpegs.size(); ++index) {
        if (const FilterRebuild& rebuild = ffmpegs[index]->rebuild()) {
            throw VideoSizeChanged(videos.at(index), rebuild.size());
        }
    }
    const auto cause = std::find_if(failed.begin(), failed.end(),
                                    [&closed_by_app](std::size_t index) { return !closed_by_app(index); });
    return outcomes[cause != failed.end() ? *cause : failed.empty() ? 0 : failed.front()];
}

bool refused_frame_write(int exit_code, std::string_view ffmpeg_errors) {
    // EINVAL as ChildProcess::wait gives FFmpeg's exit code on Windows
    // (0xFFFFFFEA): a write that Windows refused for want of resources
    // (ERROR_NO_SYSTEM_RESOURCES, 1450) reaches FFmpeg as EINVAL.
    constexpr int einval_exit_code = -22;
    // What FFmpeg writes as it closes an output whose writes failed (each of
    // the 39 refused writes logged under load had both lines).
    const bool windows_refused =
        exit_code == einval_exit_code &&
        (ffmpeg_errors.find("Error writing trailer: Invalid argument") != std::string_view::npos ||
         ffmpeg_errors.find("Error closing file: Invalid argument") != std::string_view::npos);
    // On macOS and Linux the pipe is a socket pair, whose writes can fail
    // with ENOBUFS when several FFmpegs write at once. Only the muxer's line
    // counts: the same words on an input or a filter are no pipe of ours. Any
    // exit code: FFmpeg exits with -ENOBUFS & 0xFF, 201 on macOS (55) and 151
    // on Linux (105).
    const bool socket_refused =
        ffmpeg_errors.find("Error submitting a packet to the muxer: No buffer space available") !=
        std::string_view::npos;
    return windows_refused || socket_refused;
}

}  // namespace vml

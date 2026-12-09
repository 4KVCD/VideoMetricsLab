// FFmpeg's processes (ffmpeg_run.h): one FFmpeg run to its end, or a
// pair of them, watched for their progress, for Cancel and Pause, and for
// a video whose size changes.

#include "vml/ffmpeg_run.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <regex>
#include <thread>

#include "ffmpeg_run_parts.h"
#include "vml/ffmpeg_log.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"

namespace vml {

namespace {

// FFmpeg's -progress output, which writes each update as key=value lines:
// the latest fps is reported with every frame= line.
class ProgressLines {
public:
    void read(const std::string& line, long long total_frames, const ProgressCallback& on_progress) {
        static const std::regex frame_line(R"(^frame=(\d+))");
        static const std::regex fps_line(R"(^fps=\s*([\d.]+))");
        std::smatch match;
        if (std::regex_search(line, match, fps_line)) {
            last_fps_ = python_float(match[1].str()).value_or(last_fps_);
        } else if (std::regex_search(line, match, frame_line) && on_progress) {
            on_progress(std::stoll(match[1].str()), total_frames, last_fps_);
        }
    }

private:
    double last_fps_ = 0.0;
};

// The options of an FFmpeg run in `folder` whose error output is watched for
// FFmpeg rebuilding its filters (a video's size changed: size_changes.h),
// told to `rebuild`, and which inherits `inherited` (its pipes' ends).
platform::ProcessOptions watched_options(const std::filesystem::path& folder,
                                         const std::shared_ptr<FilterRebuild>& rebuild,
                                         std::vector<int> inherited = {}) {
    platform::ProcessOptions options{folder};
    options.on_error_line = rebuild_watcher(rebuild);
    options.inherited_descriptors = std::move(inherited);
    return options;
}

}  // namespace

namespace run_parts {

// Runs one FFmpeg command, reporting its progress. Throws Cancelled, and
// VideoSizeChanged when FFmpeg rebuilt its filters (it is ended then: what it
// scores after is not the run's).
FfmpegOutcome run_ffmpeg(const std::vector<std::string>& command, long long total_frames,
                         const ProgressCallback& on_progress, const CancelToken& cancel,
                         const std::filesystem::path& folder) {
    cancel.throw_if_cancelled();  // not one more FFmpeg after a Cancel
    const auto rebuilt = std::make_shared<FilterRebuild>();
    platform::ChildProcess ffmpeg = platform::ChildProcess::start(command, watched_options(folder, rebuilt));
    const CancelToken::Attached attached = cancel.attach(ffmpeg);
    ProgressLines progress;
    while (const std::optional<std::string> line = ffmpeg.read_line()) {
        if (cancel.cancelled() || *rebuilt) {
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
    if (*rebuilt) {
        throw VideoSizeChanged(std::nullopt, rebuilt->size());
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
    std::vector<std::shared_ptr<FilterRebuild>> rebuilt;
    std::vector<platform::ChildProcess> processes;
    for (std::size_t index = 0; index < commands.size(); ++index) {
        rebuilt.push_back(std::make_shared<FilterRebuild>());
        processes.push_back(platform::ChildProcess::start(
            commands[index], watched_options(folder, rebuilt.back(), take_descriptors(index))));
    }
    const auto any_rebuilt = [&rebuilt] {
        return std::any_of(rebuilt.begin(), rebuilt.end(), [](const auto& rebuild) { return static_cast<bool>(*rebuild); });
    };
    // Attached once all are in place: the vector moves them as it grows.
    std::vector<CancelToken::Attached> attached;
    for (platform::ChildProcess& process : processes) {
        attached.push_back(cancel.attach(process));
    }
    std::vector<FfmpegOutcome> outcomes(processes.size());
    std::vector<char> done(processes.size(), 0);
    std::vector<char> ended_here(processes.size(), 0);  // ended because of the other, or Cancel
    std::mutex mutex;
    std::condition_variable changed;
    // The FFmpegs that failed, in the order they did. The first is the
    // cause, unless the app closed its pipe: once one video's frames stop,
    // the app closes both, and the other FFmpeg can fail of that before the
    // one that stopped them has ended.
    std::vector<std::size_t> failed;
    std::vector<std::thread> readers;
    for (std::size_t index = 0; index < processes.size(); ++index) {
        readers.emplace_back([&, index] {
            platform::ChildProcess& ffmpeg = processes[index];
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
        });
    }
    {
        // Cancel ends both, and one failing ends the other: its frames would
        // have nothing to be paired with.
        std::unique_lock lock(mutex);
        while (std::find(done.begin(), done.end(), 0) != done.end()) {
            changed.wait_for(lock, std::chrono::milliseconds(100));
            if (cancel.cancelled() || !failed.empty() || any_rebuilt()) {
                for (std::size_t index = 0; index < processes.size(); ++index) {
                    if (done[index] == 0 && ended_here[index] == 0) {
                        processes[index].terminate();
                        ended_here[index] = 1;
                    }
                }
            }
        }
    }
    for (std::thread& reader : readers) {
        reader.join();
    }
    cancel.throw_if_cancelled();
    for (std::size_t index = 0; index < processes.size(); ++index) {
        if (*rebuilt[index]) {
            throw VideoSizeChanged(videos.at(index), rebuilt[index]->size());
        }
    }
    const auto cause = std::find_if(failed.begin(), failed.end(),
                                    [&closed_by_app](std::size_t index) { return !closed_by_app(index); });
    return outcomes[cause != failed.end() ? *cause : failed.empty() ? 0 : failed.front()];
}

}  // namespace vml

// Single-preview frame extraction (crop_previews.h) via FFmpeg or the app's
// built-in decoders (VVdeC/splot) piped into FFmpeg.

#include "crop_previews.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/joining_thread.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "watched_ffmpeg.h"

namespace vml {

using namespace crop_parts;

namespace {

// Fast luma hash (every 8th row) used to detect duplicate keyframes across previews.
std::size_t luma_digest(const LumaPicture& picture) {
    const auto width = static_cast<std::size_t>(std::max(1, picture.width));
    const std::string_view luma(reinterpret_cast<const char*>(picture.luma.data()), picture.luma.size());
    std::size_t digest = 0;
    for (std::size_t at = 0; at < luma.size(); at += 8 * width) {
        digest = digest * 31 + std::hash<std::string_view>{}(luma.substr(at, width));
    }
    return digest;
}

// Output of a single FFmpeg preview command, including mid-stream filter rebuild info.
struct DetectionOutput {
    int code = 0;
    std::string tail;
    bool rebuilt = false;
    std::optional<std::pair<int, int>> rebuilt_for;
    Pictures pictures;
    std::string read_error;
};

// Reads Y4M luma frames from `process` stdout into `pictures`. On read error,
// drains remaining output so FFmpeg never deadlocks on a full pipe.
void read_pictures(platform::ChildProcess& process, Pictures& pictures, std::string& error, Keep keep) {
    const auto read = [&process](void* into, std::size_t bytes) { return process.read(into, bytes); };
    try {
        Y4mLumaReader reader(read);
        while (std::optional<LumaPicture> picture = reader.next()) {
            add_picture(pictures, std::move(*picture), keep);
        }
    } catch (const std::exception& failure) {
        error = failure.what();
        char drained[65536];
        while (read(drained, sizeof drained) > 0) {
        }
    }
}

// Runs an FFmpeg preview command with an active-time timeout (`limit`, excluding
// paused time), reading Y4M frames concurrently on a worker thread.
DetectionOutput run_ffmpeg(const std::vector<std::string>& command, const CancelToken& cancel,
                           std::chrono::seconds limit, Keep keep = Keep::edges) {
    logger.info("FFmpeg: " + python_list2cmdline(command));
    try {
        DetectionOutput output;
        WatchedFfmpeg watched(command, {}, &cancel);
        platform::ChildProcess& ffmpeg_process = watched.process();
        {
            // Join reader before ffmpeg_process is destroyed (process has exited, so stdout is closed).
            const JoiningThread reader(
                [&] { read_pictures(ffmpeg_process, output.pictures, output.read_error, keep); });
            auto running = std::chrono::steady_clock::duration::zero();  // paused time not counted
            while (!ffmpeg_process.wait_for(200ms)) {
                if (cancel.cancelled()) {
                    ffmpeg_process.terminate();
                }
                if (!cancel.paused()) {
                    running += 200ms;
                }
                if (running >= limit) {
                    ffmpeg_process.terminate();
                    ffmpeg_process.wait();
                    throw DetectionTimedOut("Crop detection timed out");
                }
            }
            output.code = ffmpeg_process.wait();
        }
        cancel.throw_if_cancelled();
        // Collect stderr after exit, stripping run-specific timestamps/paths.
        output.tail = repeatable_ffmpeg_text(ffmpeg_process.standard_error());
        output.rebuilt = static_cast<bool>(watched.rebuild());
        output.rebuilt_for = watched.rebuild().size();
        return output;
    } catch (const platform::ProcessError& error) {
        throw CropDetectError(std::string("Could not run crop detection: ") + error.what());
    }
}

// Returns the last non-blank line of FFmpeg stderr, or empty if none.
std::string last_error_line(const std::string& errors) {
    const std::size_t first = errors.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos) {
        return {};
    }
    const std::string stripped = errors.substr(first, errors.find_last_not_of(" \t\r\n\f\v") - first + 1);
    const std::size_t line_break = stripped.find_last_of("\r\n");
    return line_break == std::string::npos ? stripped : stripped.substr(line_break + 1);
}

// Formats a failure reason from DetectionOutput (read error, last stderr line, or exit code).
std::string failure_of(const DetectionOutput& output) {
    if (output.code == 0) {
        return "its pictures could not be read (" + output.read_error + ")";
    }
    const std::string line = last_error_line(output.tail);
    return line.empty() ? "FFmpeg exited with code " + platform::exit_code_text(output.code) : line;
}

// Splits concatenated `pictures` into per-window Pictures using `counts`.
std::vector<Pictures> split_previews(Pictures pictures, const std::vector<long long>& counts) {
    long long total = 0;
    for (const long long count : counts) {
        total += count;
    }
    const bool lumas = !pictures.lumas.empty();
    if (total != static_cast<long long>(pictures.edges.size()) ||
        (lumas && pictures.lumas.size() != pictures.edges.size())) {
        throw CropDetectError("the app fed " + std::to_string(total) + " pictures, FFmpeg gave " +
                              std::to_string(pictures.edges.size()));
    }
    std::vector<Pictures> previews;
    std::size_t at = 0;
    for (const long long count : counts) {
        const auto from = static_cast<std::ptrdiff_t>(at);
        const auto to = static_cast<std::ptrdiff_t>(at + static_cast<std::size_t>(count));
        Pictures preview{pictures.width, pictures.height, {}, {}, {}};
        preview.edges.assign(pictures.edges.begin() + from, pictures.edges.begin() + to);
        preview.digests.assign(pictures.digests.begin() + from, pictures.digests.begin() + to);
        if (lumas) {
            preview.lumas.assign(std::make_move_iterator(pictures.lumas.begin() + from),
                                 std::make_move_iterator(pictures.lumas.begin() + to));
        }
        previews.push_back(std::move(preview));
        at += static_cast<std::size_t>(count);
    }
    return previews;
}

// Decodes `windows` via the app's own decoder (VVdeC/splot) and pipes them into
// a single FFmpeg process to extract luma. Throws FilmGrainRefusal, CropDetectError, or Cancelled.
std::vector<Pictures> run_fed_previews(const std::string& ffmpeg, const VideoInfo& info,
                                       const std::vector<FeedWindow>& windows, const CancelToken& cancel, Keep keep) {
    // Decode coded frames without film grain synthesis (not needed for bar detection).
    VideoInfo coded = info;
    coded.with_film_grain = false;
    PictureFeed feed(coded, ffmpeg, "", cancel, windows);
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    append(command, feed.input_arguments());
    command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-vf", BeforeSampling{}.luma({})});
    append(command, luma_output);
    // 60s for the first preview plus 5s per additional window.
    const std::chrono::seconds limit = 55s + 5s * static_cast<long long>(windows.size());
    DetectionOutput output = run_ffmpeg(command, cancel, limit, keep);
    feed.finish();  // a window fed in part gives no pictures
    if (output.code != 0 || !output.read_error.empty()) {
        throw CropDetectError("Crop detection failed for " + platform::path_text(info.path) + ": " +
                              failure_of(output));
    }
    try {
        const std::vector<long long> fed = feed.fed_per_window();
        if (fed.size() != windows.size()) {
            throw CropDetectError("FFmpeg stopped reading after " + std::to_string(fed.size()) + " of " +
                                  std::to_string(windows.size()) + " previews");
        }
        return split_previews(std::move(output.pictures), fed);
    } catch (const CropDetectError& error) {
        throw CropDetectError("Crop detection failed for " + platform::path_text(info.path) + ": " + error.what());
    }
}

// Builds a FeedWindow for `frames` pictures starting at `start` (rounded to ms to match -ss).
FeedWindow preview_window(const VideoInfo& info, double start, int frames) {
    const double frame = info.fps > 0 ? 1.0 / info.fps : 1.0 / 24;
    return FeedWindow{python_round(start, 3), frame * (frames - 1)};
}

// Runs one preview via the app's decoder, falling back to FFmpeg if allowed.
Pictures run_preview_through_the_app(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                                     const CancelToken& cancel, std::optional<std::string>& hwaccel,
                                     const BeforeSampling& before, Keep keep = Keep::edges) {
    try {
        return std::move(run_fed_previews(ffmpeg, info, {preview_window(info, start, frames)}, cancel, keep).front());
    } catch (const FilmGrainRefusal& refusal) {
        if (const std::optional<std::string> failure = unfed_failure(info, refusal)) {
            throw CropDetectError("Crop detection failed for " + platform::path_text(info.path) + ": " + *failure);
        }
        logger.info("Black bars in " + platform::path_text(info.path.filename()) + ": a preview decoded by FFmpeg, " +
                    "as the app's decoder could not feed it (" + refusal.what() + ")");
    }
    return run_preview(ffmpeg, info, start, frames, cancel, hwaccel, before, keep);
}

}  // namespace

namespace crop_parts {

// Returns true if `pix_fmt` is planar YUV or gray at 8/9/10/12/16-bit LE so
// extractplanes=y can be piped directly to Y4M without bit-depth conversion
// (excludes semi-planar nv12/p010, packed formats, and 14-bit).
bool luma_in_its_own_depth(const std::string& pix_fmt) {
    static const std::regex planar("(gray|yuvj?4[0-9]{2}p|yuva4[0-9]{2}p)((9|10|12|16)le)?");
    return std::regex_match(pix_fmt, planar);
}

// Builds an FFmpeg command to decode the first `frames` pictures of `input`.
std::vector<std::string> first_pictures_command(const std::string& ffmpeg, const std::vector<std::string>& input,
                                                int frames, const std::optional<std::string>& hwaccel,
                                                const BeforeSampling& before) {
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    const std::vector<std::string> decoding = hwaccel_args(hwaccel);
    append(command, decoding);
    append(command, input);
    command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-frames:v", std::to_string(frames), "-vf",
                                   before.luma(hwaccel)});
    append(command, luma_output);
    return command;
}

// Builds an FFmpeg command to decode `frames` pictures starting at `start` seconds (-ss).
std::vector<std::string> preview_command(const std::string& ffmpeg, const std::string& path,
                                         std::vector<std::string> input, double start, int frames,
                                         const std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    input.insert(input.end(), {"-ss", format_fixed(start, 3), as_stored, "-i", path});
    return first_pictures_command(ffmpeg, input, frames, hwaccel, before);
}

// Evaluates black-bar edges and digest for `picture`, retaining luma if `keep == Keep::luma`.
void add_picture(Pictures& pictures, LumaPicture&& picture, Keep keep) {
    pictures.width = picture.width;
    pictures.height = picture.height;
    BarEdges passed_over;
    const std::optional<BarEdges> bars = picture_edges(picture, &passed_over);
    pictures.edges.push_back(bars ? std::optional(JudgedPicture{*bars, passed_over}) : std::nullopt);
    pictures.digests.push_back(luma_digest(picture));
    if (keep == Keep::luma) {
        pictures.lumas.push_back(std::move(picture));
    }
}

// Runs a preview command with `hwaccel` and falls back to software on failure
// (clearing `hwaccel` for subsequent previews). Throws CropDetectError or VideoSizeChanged.
Pictures run_detection(const std::function<std::vector<std::string>(const std::optional<std::string>&)>& command,
                       const std::string& path, const CancelToken& cancel, std::optional<std::string>& hwaccel,
                       std::chrono::seconds limit, Keep keep) {
    cancel.throw_if_cancelled();
    DetectionOutput output;
    while (true) {
        std::string failure;
        try {
            output = run_ffmpeg(command(hwaccel), cancel, limit, keep);
            if ((output.code == 0 && output.read_error.empty()) || !hwaccel) {
                break;
            }
            failure = failure_of(output);
        } catch (const CropDetectError& error) {
            if (!hwaccel) {
                const std::string message = std::string(error.what()) + " (" + path + ")";
                if (dynamic_cast<const DetectionTimedOut*>(&error) != nullptr) {
                    throw DetectionTimedOut(message);  // still a timeout, for KeyframePrefetch::take
                }
                throw CropDetectError(message);
            }
            failure = error.what();  // a GPU decoder that hung (timed out) or could not start
        }
        // Retry hardware failures in software; info-level since unsupported GPU formats are expected.
        logger.info("Black bars in " + platform::path_text(platform::path_from_text(path).filename()) + ": " +
                    failure + " decoding with " + *hwaccel + "; sampling in software from here");
        hwaccel.reset();
    }
    if (output.rebuilt) {
        throw VideoSizeChanged(platform::path_from_text(path), output.rebuilt_for);
    }
    if (output.code != 0 || !output.read_error.empty()) {
        throw CropDetectError("Crop detection failed for " + path + ": " + failure_of(output));
    }
    return std::move(output.pictures);
}

// Runs one FFmpeg preview of `frames` pictures from `start`.
Pictures run_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                     const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                     Keep keep) {
    const std::string path = platform::path_text(info.path);
    return run_detection(
        [&](const std::optional<std::string>& attempt) {
            return preview_command(ffmpeg, path, info.input_options(), start, frames, attempt, before);
        },
        path, cancel, hwaccel, 60s, keep);
}

// Decodes all `times` in one app-decoder pass; returns nullopt on failure so
// the caller can retry previews individually. Throws Cancelled.
std::optional<std::vector<Pictures>> fed_previews_at(const std::string& ffmpeg, const VideoInfo& info,
                                                     const std::vector<double>& times, int frames,
                                                     const CancelToken& cancel, Keep keep) {
    std::vector<FeedWindow> windows;
    for (const double time : times) {
        windows.push_back(preview_window(info, time, frames));
    }
    std::string failure;
    try {
        return run_fed_previews(ffmpeg, info, windows, cancel, keep);
    } catch (const FilmGrainRefusal& error) {
        failure = error.what();
    } catch (const CropDetectError& error) {
        failure = error.what();
    }
    logger.info("Black bars in " + platform::path_text(info.path.filename()) + ": previews one by one (" + failure +
                ")");
    return std::nullopt;
}

// Decodes `frames` exact-time pictures from `start` via the app's decoder or FFmpeg.
Pictures exact_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                       const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                       Keep keep) {
    return samples_through_the_app(info)
               ? run_preview_through_the_app(ffmpeg, info, start, frames, cancel, hwaccel, before, keep)
               : run_preview(ffmpeg, info, start, frames, cancel, hwaccel, before, keep);
}

}  // namespace crop_parts

}  // namespace vml

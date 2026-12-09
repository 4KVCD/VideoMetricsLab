// The checks around a run (ffmpeg_run.h): whether the pair can be compared,
// the range and frames a run covers, and why a run came out short.
#include "vml/ffmpeg_run.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <thread>
#include <variant>

#include "ffmpeg_run_parts.h"
#include "vml/app_log.h"
#include "vml/chroma_vmaf.h"
#include "vml/colour.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/isolated.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

// The log of the runs, as ffmpeg_run.cpp's (its name a constant: no state).
const app_log::Logger logger("vml.vmaf_runner");

}  // namespace

void validate_video_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options) {
    if (const std::optional<std::string> problem =
            pair_problem(source, distorted, options.compared_range(), options.source_lead_frames,
                         options.test_lead_frames)) {
        throw VmafRunError(*problem);
    }
}

void validate_display_geometry(const VideoInfo& source, const VideoInfo& distorted,
                               const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    if (const std::optional<std::string> problem = shape_problem(source, distorted, source_crop, distorted_crop)) {
        throw VmafRunError(*problem);
    }
}

FrameRange run_range(const VmafOptions& options, const VideoInfo& source) {
    // VMAF's motion (HDR VMAF's and VMAF U and V's too) and XPSNR look at the frames around the one they
    // score. U and V can be in a pass without VMAF (plan_tasks puts them in one of their own on the CPU).
    const bool looks_around = options.compute_vmaf || options.compute_vmaf_neg || options.compute_vmaf_v1 ||
                              options.compute_vmaf_hdr || options.compute_vmaf_yuv_u ||
                              options.compute_vmaf_yuv_v || options.compute_xpsnr;
    return run_range(options, source, looks_around);
}

FrameRange run_range(const VmafOptions& options, const VideoInfo& source, bool looks_around) {
    const FrameRange range = frame_range(options.compared_range(), source.fps, options.n_subsample, looks_around);
    if (options.resample_test) {
        return range;
    }
    return with_leads(range, options.source_lead_frames, options.test_lead_frames, options.n_subsample);
}

namespace {

// Where the pairs end, as far as the lengths are known, in the reference's
// frames: the shorter video's end, the test video's moved by the leads.
long long shorter_frame_count(const VideoInfo& reference, const VideoInfo* other, const VmafOptions& options) {
    const long long frames = reference.estimated_frame_count();
    if (other == nullptr) {
        return frames;
    }
    const long long shift = options.resample_test ? 0
                                                  : std::max(0LL, options.test_lead_frames) -
                                                        std::max(0LL, options.source_lead_frames);
    return std::max(0LL, std::min(frames, other->estimated_frame_count() - shift));
}

}  // namespace

long long estimate_total_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other) {
    const long long frames = shorter_frame_count(reference, other, options);
    const FrameRange range = run_range(options, reference);
    return std::max(0LL, std::min(frames, range.end.value_or(frames)) - range.start);
}

long long estimate_decoded_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other) {
    const long long frames = shorter_frame_count(reference, other, options);
    const FrameRange range = run_range(options, reference);
    return std::max(0LL, std::min(frames, range.decode_end.value_or(frames)) - range.decode_start);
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

std::optional<std::string> short_comparison(long long expected, long long compared, long long first_frame,
                                            double fps, int step) {
    // Short by at most half a second (at least three frames), plus one step
    // of subsampling, still covers the video.
    const long long slack = std::max(3LL, static_cast<long long>(std::ceil(0.5 * fps))) + std::max(1, step);
    if (expected <= 0 || compared >= expected - slack) {
        return std::nullopt;
    }
    return "Only " + std::to_string(compared) + " of the " + std::to_string(expected) +
           " frames expected could be compared: one of the videos ends after " +
           format_hms(static_cast<double>(first_frame + compared) / std::max(fps, 1.0), 1) +
           ", though its file says it is longer. It may have been cut short: an encode that stopped early, or a "
           "copy that did not finish.";
}

std::optional<std::string> short_of_its_frames(long long compared, long long first_frame, double fps, int step,
                                               long long test_shift, std::optional<long long> source_frames,
                                               std::optional<long long> test_frames, bool has_test) {
    if (!source_frames || (has_test && !test_frames)) {
        return std::nullopt;
    }
    // The reference's frame N pairs with the test video's N + test_shift.
    const long long ends_at = has_test ? std::min(*source_frames, *test_frames - test_shift) : *source_frames;
    const long long held = ends_at - first_frame;
    // The same slack as short_comparison: a rounding, a step of subsampling.
    if (held <= 0 || !short_comparison(held, compared, first_frame, fps, step)) {
        return std::nullopt;
    }
    return "Only " + std::to_string(compared) + " of the " + std::to_string(held) +
           " frames the videos hold could be compared: no picture could be decoded for some of them. One of the "
           "files may be damaged: a copy or download with errors.";
}

bool compares_to_the_end(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted) {
    // A resolution test has no lead: its range alone.
    return options.resample_test ? options.compared_range().whole()
                                 : compares_to_the_end(source, distorted, options.compared_range(),
                                                       options.source_lead_frames, options.test_lead_frames);
}

bool runs_to_its_length(std::optional<double> last_end, double stated_end, double fps) {
    if (!last_end || stated_end <= 0.0) {
        return false;
    }
    const double slack = std::max(0.5, 2.0 / std::max(fps, 1.0));
    return *last_end >= stated_end - slack;
}

namespace {

// Whether `video`'s last frame comes where its stated length says it ends
// (runs_to_its_length), both on its file's timeline (length_counts_from);
// nothing where it starts or its last frame could not be read, twice
// (a probe that reads nothing says nothing of the file's end).
std::optional<bool> video_runs_to_its_length(const VideoInfo& video, const std::string& ffprobe,
                                             const CancelToken& cancel) {
    if (video.length_seconds() <= 0.0) {
        return std::nullopt;
    }
    for (int attempt = 1; attempt <= 2; ++attempt) {
        const std::optional<double> origin = length_counts_from(video, video_start_time(video.path, ffprobe, cancel));
        if (!origin) {
            continue;  // why, in ffprobe's log
        }
        const double stated_end = *origin + video.length_seconds();
        const std::optional<double> last_end = last_frame_end(video.path, stated_end, ffprobe, cancel);
        if (!last_end) {
            continue;
        }
        const bool runs = runs_to_its_length(last_end, stated_end, video.fps);
        if (!runs) {
            // What says the file ends early, for a log that shows it
            logger.warning(platform::path_text(video.path) + ": its last frame ends at " + format_fixed(*last_end, 3) +
                           " s, its stated length at " + format_fixed(stated_end, 3) + " s");
        }
        return runs;
    }
    logger.warning(platform::path_text(video.path) +
                   ": where it starts or its last frame could not be read, twice: whether it reaches its end is "
                   "not known");
    return std::nullopt;
}

}  // namespace

std::optional<std::string> short_of_its_videos(long long expected, long long compared, long long first_frame,
                                               double fps, int step, const FrameRange& range, bool to_the_end,
                                               const VideoInfo& source, const VideoInfo* distorted,
                                               const std::string& ffprobe, const CancelToken& cancel) {
    const auto stated = [&](const VideoInfo& video) -> std::optional<long long> {
        try {
            return trusted_frame_count(video.path, ffprobe, cancel);
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            return std::nullopt;  // not known: as a file that states none
        }
    };
    const ShortRunChecks checks{
        .stated_frames = [&](bool test) { return stated(test ? *distorted : source); },
        .runs_to_its_end =
            [&](bool test) { return video_runs_to_its_length(test ? *distorted : source, ffprobe, cancel); },
    };
    std::optional<std::string> reason =
        short_run_reason(expected, compared, first_frame, fps, step, range, to_the_end, distorted != nullptr, checks);
    if (!reason && short_comparison(expected, compared, first_frame, fps, step)) {
        logger.info("Only " + std::to_string(compared) + " of the " + std::to_string(expected) +
                    " frames expected were compared, but the videos run to their ends: gaps in their timestamps "
                    "(a variable frame rate), not a video cut short");
    }
    return reason;
}

std::optional<std::string> short_run_reason(long long expected, long long compared, long long first_frame, double fps,
                                            int step, const FrameRange& range, bool to_the_end, bool has_test,
                                            const ShortRunChecks& checks) {
    std::optional<std::string> short_run = short_comparison(expected, compared, first_frame, fps, step);
    if (!short_run || !to_the_end) {
        return short_run;
    }
    // First the counts the files state, which alone say it: fewer pairs than both hold is a file a decoder gave
    // no picture for some frames of, whatever its end looks like (it is read again by another probe, which can
    // fail where the counts were read).
    const std::optional<long long> source_frames = checks.stated_frames(false);
    const std::optional<long long> test_frames = has_test ? checks.stated_frames(true) : std::nullopt;
    if (std::optional<std::string> undecoded = short_of_its_frames(compared, first_frame, fps, step, range.test_shift(),
                                                                   source_frames, test_frames, has_test)) {
        return undecoded;
    }
    // Then, a video read to end before its stated length: cut short. Both reaching their ends, or one whose end
    // could not be read (not known, never short): gaps, and the frame pairing's verdict follows.
    const auto ends_early = [&checks](bool test) { return checks.runs_to_its_end(test) == std::optional(false); };
    if (ends_early(false) || (has_test && ends_early(true))) {
        return short_run;
    }
    return std::nullopt;
}

}  // namespace vml

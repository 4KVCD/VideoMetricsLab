// Run validation, frame-range/count estimation, and short-run diagnostics (run_checks.h).
#include "vml/run_checks.h"

#include <algorithm>
#include <cmath>
#include <functional>

#include "vml/app_log.h"
#include "vml/ffprobe.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/run_errors.h"
#include "vml/time_format.h"

namespace vml {

namespace {

// Shares the "vml.vmaf_runner" logger name with ffmpeg_run.cpp.
const app_log::Logger logger("vml.vmaf_runner");

}  // namespace

void validate_video_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options) {
    if (const auto problem = pair_problem(source, distorted, options.compared_range(), options.pair_leads())) {
        throw VmafRunError(problem->text);
    }
}

void validate_display_geometry(const VideoInfo& source, const VideoInfo& distorted,
                               const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    if (const std::optional<std::string> problem = shape_problem(source, distorted, source_crop, distorted_crop)) {
        throw VmafRunError(*problem);
    }
}

FrameRange run_range(const VmafOptions& options, const VideoInfo& source) {
    // Temporal metrics (VMAF, HDR VMAF, VMAF U/V, XPSNR) need neighbor frames around the range.
    const std::vector<std::string> asked = options.requested_metrics();
    const bool looks_around = std::ranges::any_of(
        asked, [](const std::string& key) { return metric_definition(key).looks_around; });
    return run_range(options, source, looks_around);
}

FrameRange run_range(const VmafOptions& options, const VideoInfo& source, bool looks_around) {
    return with_leads(frame_range(options.compared_range(), source.fps, options.n_subsample, looks_around),
                      options.pair_leads(), options.n_subsample);
}

namespace {

// Estimated pair count in reference frames, accounting for pair lead offsets.
long long shorter_frame_count(const VideoInfo& reference, const VideoInfo* other, const VmafOptions& options) {
    const long long frames = reference.estimated_frame_count();
    return other == nullptr
               ? frames
               : std::max(0LL, options.pair_leads().pairs_end(frames, other->estimated_frame_count()));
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

std::optional<std::string> short_comparison(long long expected, long long compared, long long first_frame,
                                            double fps, int step) {
    // Allow up to 0.5 s (minimum 3 frames) plus one subsampling step of slack.
    const long long slack = std::max(3LL, static_cast<long long>(std::ceil(0.5 * fps))) + std::max(1, step);
    if (expected <= 0 || compared >= expected - slack) {
        return std::nullopt;
    }
    return "Only " + std::to_string(compared) + " of the " + std::to_string(expected) +
           " frames expected could be compared: one of the videos ends after " +
           format_hms(static_cast<double>(first_frame + compared) / frame_rate_or_one(fps), 1) +
           ", though its file says it is longer. It may have been cut short: an encode that stopped early, or a "
           "copy that did not finish.";
}

std::optional<std::string> short_of_its_frames(long long compared, long long first_frame, double fps, int step,
                                               const Leads& leads, std::optional<long long> source_frames,
                                               std::optional<long long> test_frames, bool has_test) {
    if (!source_frames || (has_test && !test_frames)) {
        return std::nullopt;
    }
    const long long ends_at = has_test ? leads.pairs_end(*source_frames, *test_frames) : *source_frames;
    const long long held = ends_at - first_frame;
    // Reuse short_comparison()'s slack for rounding and subsampling step.
    if (held <= 0 || !short_comparison(held, compared, first_frame, fps, step)) {
        return std::nullopt;
    }
    return "Only " + std::to_string(compared) + " of the " + std::to_string(held) +
           " frames the videos hold could be compared: no picture could be decoded for some of them. One of the "
           "files may be damaged: a copy or download with errors.";
}

bool compares_to_the_end(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted) {
    return compares_to_the_end(source, distorted, options.compared_range(), options.pair_leads());
}

bool runs_to_its_length(std::optional<double> last_end, double stated_end, double fps) {
    if (!last_end || stated_end <= 0.0) {
        return false;
    }
    const double slack = std::max(0.5, 2.0 / frame_rate_or_one(fps));
    return *last_end >= stated_end - slack;
}

namespace {

// Checks whether `video`'s last frame reaches its container-stated duration (retries once
// if probing fails; returns nullopt if still unreadable).
std::optional<bool> video_runs_to_its_length(const VideoInfo& video, const std::string& ffprobe,
                                             const CancelToken& cancel) {
    if (video.length_seconds() <= 0.0) {
        return std::nullopt;
    }
    for (int attempt = 1; attempt <= 2; ++attempt) {
        const std::optional<double> origin = length_counts_from(video, video_start_time(video.path, ffprobe, cancel));
        if (!origin) {
            continue;  // reason logged by ffprobe helper
        }
        const double stated_end = *origin + video.length_seconds();
        const std::optional<double> last_end = last_frame_end(video.path, stated_end, ffprobe, cancel);
        if (!last_end) {
            continue;
        }
        const bool runs = runs_to_its_length(last_end, stated_end, video.fps);
        if (!runs) {
            // Log timestamps showing early termination.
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
            return std::nullopt;  // treat probe failure as unknown frame count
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
    // First check container-stated frame counts: fewer compared frames than both streams hold
    // indicates undecodable/damaged frames regardless of container end timestamps.
    const std::optional<long long> source_frames = checks.stated_frames(false);
    const std::optional<long long> test_frames = has_test ? checks.stated_frames(true) : std::nullopt;
    if (std::optional<std::string> undecoded = short_of_its_frames(compared, first_frame, fps, step, range.leads,
                                                                   source_frames, test_frames, has_test)) {
        return undecoded;
    }
    // Otherwise check whether either video's last frame ends before its stated duration;
    // if both reach their end (or are unreadable), the difference is VFR/timestamp gaps, not truncation.
    const auto ends_early = [&checks](bool test) { return checks.runs_to_its_end(test) == std::optional(false); };
    if (ends_early(false) || (has_test && ends_early(true))) {
        return short_run;
    }
    return std::nullopt;
}

}  // namespace vml

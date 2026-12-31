// Resolution test scoring (run_resample_test): downscales the reference to a
// target width and scales it back up, running via GPU/in-app shared pass when
// supported and falling back to FFmpeg's single-decode split filtergraph.
#include "vml/ffmpeg_run.h"

#include <algorithm>
#include <ranges>
#include <span>
#include <stdexcept>

#include "ffmpeg_run_parts.h"
#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/metrics.h"
#include "vml/run_again.h"
#include "vml/size_changes.h"

namespace vml {

namespace {

using namespace run_parts;

const app_log::Logger logger("vml.vmaf_runner");

// Runs a resolution test via score_pair() using a synthetic resample_via test
// video so GPU VMAF and in-app CPU metrics share one pass. Returns nullopt to
// fall back to FFmpeg's single-decode split filtergraph when unsupported.
std::optional<ComparisonResult> resample_test_on_gpu(const RunEnvironment& environment, const VideoInfo& source,
                                                     const VmafOptions& options,
                                                     const std::optional<CropBox>& source_crop,
                                                     const ProgressCallback& on_progress,
                                                     const StatusCallback& on_status, const CancelToken& cancel) {
    const ResampleTarget& target = *options.resample_test;
    if (source.scaled_to) {
        return std::nullopt;
    }
    const auto [width, height] = resample_analysis_dimensions(source, source_crop);
    VideoInfo test = source;
    test.resample_via = resample_via_size(source, source_crop, target.width);
    const HardwareDecoding decoding = run_decoding(environment, options, source, source, on_status);
    const std::optional<std::pair<std::string, std::string>> decoders = decoders_here(decoding);
    const auto vmaf_on_gpu = [&options] {
        return std::ranges::any_of(options.requested_metrics(), [&options](const std::string& key) {
            return is_vmaf_model_key(key) && options.devices.on_gpu(key);
        });
    };
    if (decoders && gpu_decoder(decoders->first).scales_in_two_steps &&
        gpu_decoder(decoders->second).scales_in_two_steps) {
        try {
            const DecodePlan plan =
                plan_decode(test, source_crop, 6, true, std::pair(width, height), options.scale_algorithm);
            if (const std::optional<std::string> refusal = scaling_refusal(plan, environment.ffmpeg)) {
                logger.info("Resolution test made by FFmpeg: " + *refusal);
                return std::nullopt;
            }
        } catch (const GpuDecodeUnavailableError& error) {
            logger.info(std::string("Resolution test made by FFmpeg: ") + error.what());
            return std::nullopt;
        }
    } else if ((!vmaf_on_gpu() || gpu_vmaf_backend(cancel).backend == GpuApi::none) && !cpu_metrics_in_app()) {
        return std::nullopt;
    }
    try {
        ComparisonResult result =
            score_pair(environment, source, test, options, source_crop, source_crop, decoding, on_progress, on_status,
                       cancel, synthetic_resample_distorted_path(source.path, target), std::nullopt);
        result.distorted_info = source;  // after the round trip, it is back at the source's own size
        result.resample_target = options.resample_test;
        return result;
    } catch (const Cancelled&) {
        throw;
    } catch (const VideoSizeChanged&) {
        throw;  // run_resample_test refuses it
    } catch (const GpuDecodingWrong&) {
        throw;  // and makes the test again on the CPU
    } catch (const std::exception& error) {
        logger.warning(std::string("The resolution test on the GPU failed; FFmpeg makes it: ") + error.what());
        return std::nullopt;
    }
}

// resample_test_run's run through FFmpeg, as its reading of the video is set.
ComparisonResult resample_test_by_ffmpeg(const RunEnvironment& environment, const VideoInfo& source,
                                         VmafOptions options, const std::optional<CropBox>& source_crop,
                                         const HardwareDecoding& decoding, const ProgressCallback& on_progress,
                                         const StatusCallback& on_status, const CancelToken& cancel) {
    // The comparison is at the source's own size, the downscale being undone
    // before it: Auto's VMAF models come from that.
    const auto [width, height] = resample_analysis_dimensions(source, source_crop);
    const std::string model = resolve_run_models(options, width, height);
    const long long total_frames = estimate_total_frames(source, options, nullptr);
    const long long decoded_frames = estimate_decoded_frames(source, options, nullptr);
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt}));
    const FrameRange range = run_range(options, source);
    ParsedScores scores = without_app_only(options, depth, [&](const VmafOptions& scored) {
        VmafOptions seeking = scored;
        seeking.range_seeks.source =
            ffmpeg_range_seek(source, range.decode_start, environment.ffmpeg, environment.ffprobe, cancel);
        const auto build_command = [&](const HardwareDecoding& plan, const std::string& run_model,
                                       const std::optional<std::string>& xpsnr_log_name, const PairFeeds& feeds) {
            const std::string graph = build_resample_filtergraph(source, seeking, source_crop, plan.source,
                                                                 "vmaf_log.json", run_model, xpsnr_log_name,
                                                                 environment.cores);
            if (const PictureFeed* fed = feeds.source()) {
                return build_resample_command(environment.ffmpeg, source.path, graph, plan.source, {},
                                              fed->input_arguments());
            }
            return build_resample_command(environment.ffmpeg, source.path, graph, plan.source,
                                          with_seek(source.decode_options(), seeking.range_seeks.source));
        };
        return execute_run(build_command, scored, model, source.fps, decoded_frames, decoding, "vmaf_resample_",
                           on_progress, on_status, cancel, environment, &source, nullptr);
    });

    if (!scores.order.empty() || scores.failed.empty()) {
        const long long compared = scores.frame.empty() ? 0 : static_cast<long long>(scores.frame.back()) + 1 - range.start;
        if (const std::optional<std::string> short_run = short_of_its_videos(
                total_frames, compared, range.start, source.fps, options.n_subsample, range,
                compares_to_the_end(options, source, source), source, nullptr, environment.ffprobe, cancel)) {
            throw VmafCutShortError(*short_run);
        }
    }
    // Both branches come from the same source, and after the round trip the test
    // video is back at the source's own size.
    ComparisonResult result = result_of_pair(source, source, options, model, source_crop, source_crop, total_frames);
    result.distorted = synthetic_resample_distorted_path(source.path, *options.resample_test);
    result.resample_target = options.resample_test;
    result.metric_failures = std::move(scores.failed);
    count_scored_frames(result, std::span(&scores, 1), options.n_subsample);
    for (const std::string& key : scores.order) {
        MetricProvenance provenance = current_ffmpeg_provenance(
            key, environment.ffmpeg_version, scored_with(key, model, options), environment.ffmpeg_build);
        mark_range(provenance, range);
        result.metric_results.add(take_column(scores, key, std::move(provenance)));
    }
    return result;
}

// run_resample_test's run. Throws VideoSizeChanged when FFmpeg rebuilt its
// filters (size_changes.h).
ComparisonResult resample_test_run(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel) {
    if (!options.resample_test) {
        throw std::invalid_argument("not a resolution test");
    }
    if (!options.compared_range().whole()) {
        if (const std::optional<PairProblem> problem = pair_problem(source, source, options.compared_range())) {
            throw VmafRunError(problem->text);
        }
    }
    // Every scaling of the run, and its result, with the test's own
    // scaling algorithm.
    options.scale_algorithm = options.resample_test->scaler;
    // One file, for the black bars and FFmpeg's route: there is no test
    // video file to plan GPU decoding for.
    HardwareDecoding decoding;
    if (options.gpu_decode) {
        decoding.source = pick_decode(environment.decoding.get(), options.gpu_vendor, source);
    }
    std::optional<CropBox> source_crop;
    try {
        const auto detecting = DetectionStatus::for_crop(on_status, options.crop_mode, source);
        source_crop = source_own_crop(options.crop_choice(), environment.ffmpeg, source, cancel, decoding.source,
                                      options.scale_algorithm);
    } catch (const CropEntryError& error) {
        throw VmafRunError(error.what());
    }
    // A size chosen against the whole frame: with its bars cut, the picture
    // may be no larger, and the test would scale it up or not at all.
    const Size dimensions = resample_analysis_dimensions(source, source_crop);
    if (options.resample_test->width >= dimensions.first) {
        throw VmafRunError(resample_not_smaller);
    }
    refuse_too_small(options, dimensions);
    VideoInfo test = source;  // as resample_test_on_gpu makes it
    test.resample_via = resample_via_size(source, source_crop, options.resample_test->width);
    const std::map<std::string, std::string> unfit =
        refuse_unfit_metrics(options, dimensions,
                             bit_depth(analysis_pix_fmt({source.pix_fmt})), cambi_input(source, test, source_crop));
    const auto with_unfit = [&unfit](ComparisonResult result) {
        result.metric_failures.insert(unfit.begin(), unfit.end());
        return result;
    };
    if (std::optional<ComparisonResult> on_gpu =
            resample_test_on_gpu(environment, source, options, source_crop, on_progress, on_status, cancel)) {
        return with_unfit(std::move(*on_gpu));
    }
    // Made again from the video's start where FFmpeg read the range from a seek, as score_pair's
    return with_unfit(again_from_start_if_seeked(
        [&] {
            return resample_test_by_ffmpeg(environment, source, options, source_crop, decoding, on_progress,
                                           on_status, cancel);
        },
        [&] {
            return ffmpeg_range_seek(source, run_range(options, source).decode_start, environment.ffmpeg,
                                     environment.ffprobe, cancel)
                .has_value();
        },
        on_status));
}

}  // namespace

ComparisonResult run_resample_test(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel) {
    // A resolution test makes its test video in FFmpeg's filters, which HDR
    // VMAF's conversion is not part of: it fails alone, the others stand.
    const bool hdr_refused = options.switches.on("vmaf_hdr");
    options.switches.set("vmaf_hdr", false);
    if (hdr_refused && options.requested_metrics().empty()) {
        throw VmafRunError(hdr_vmaf_in_resolution_tests);
    }
    const auto with_hdr_refusal = [hdr_refused](ComparisonResult result) {
        if (hdr_refused) {
            result.metric_failures["vmaf_hdr"] = hdr_vmaf_in_resolution_tests;
        }
        return result;
    };
    // Scored again on the CPU where the GPU's video decoding is found wrong (run_vmaf)
    const DistrustedDecoding resolution_test{
        .from_gpu =
            [&] {
                return options.gpu_decode && pick_decode(environment.decoding.get(), options.gpu_vendor, source).has_value();
            },
        .to_cpu = [&](const std::string& reason,
                      Restart restart) { decode_on_cpu(options, reason, restart, {&source}, on_status); },
        .on_size_change = [](const VideoSizeChanged&) { throw VmafRunError(size_change_in_resample_test); },
    };
    return with_hdr_refusal(rescored_on_cpu_if_distrusted(
        [&] { return resample_test_run(environment, source, options, on_progress, on_status, cancel); }, resolution_test,
        cancel));
}

}  // namespace vml

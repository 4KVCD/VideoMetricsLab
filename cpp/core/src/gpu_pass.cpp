// The GPU's pass of a run (ffmpeg_run.h): its scores, its plan as the
// pass decodes and scores it, the app's own PSNR, SSIM and XPSNR planned
// for it, and the pass in a process of its own, with the GPU's metrics
// moved to the CPU where the GPU fails.

#include "vml/ffmpeg_run.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>

#include "ffmpeg_run_parts.h"
#include "vship_beside.h"
#include "vml/app_log.h"
#include "vml/decode_fallback.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/isolated.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/pair_pass.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/temp_files.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace run_parts;

namespace {

// The log of the runs, as ffmpeg_run.cpp's (its name a constant: no state).
const app_log::Logger logger("vml.vmaf_runner");

}  // namespace

namespace run_parts {

// The GPU's scores as the run's: each kept as a 32-bit float, as FFmpeg's are, the frames timed at `fps`, with a ranged
// run's frames numbered as in the whole videos and only those in `range` kept (keep_range). Throws when no frame was
// scored or a requested metric has none.
ParsedScores gpu_scores(const PairScores& scored, double fps, const VmafOptions& options, const FrameRange& range) {
    if (scored.frames.empty()) {
        throw LibvmafError("GPU VMAF scored no frames");
    }
    ParsedScores scores;
    scores.frame.assign(scored.frames.begin(), scored.frames.end());
    scores.time = times_of(scores.frame, fps);
    scores.features_on_gpu = scored.features_on_gpu;
    scores.exact = scored.exact;
    for (const auto& [key, values] : scored.by_metric) {
        std::vector<float>& column = scores.metrics[key];
        for (const double value : values) {
            column.push_back(static_cast<float>(value));
        }
    }
    scores.order = in_column_order(scores.metrics);
    keep_range(scores, range, fps);
    std::vector<std::string> missing;
    for (const std::string& key : options.requested_metrics()) {
        // Only the columns in `order` are kept (a child sends no others): a key column_keys lacks counts as missing.
        if (std::find(scores.order.begin(), scores.order.end(), key) == scores.order.end()) {
            missing.push_back(key);
        }
    }
    if (!missing.empty()) {
        throw VmafRunError("No scores for requested metrics: " + join(missing, ", "));
    }
    return scores;
}

// The plan's metrics in the run's own words: "VMAF v0.6.1, PSNR and SSIM".
std::string metric_names(const GpuPlan& plan) {
    std::vector<std::string> names;
    for (const auto& [key, model] : plan.models) {
        names.push_back(key == "vmaf_hdr" ? "HDR VMAF" : std::string(metric_definition(key).short_label));
    }
    std::string text;
    for (std::size_t i = 0; i < names.size(); ++i) {
        text += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
    }
    return text;
}

}  // namespace run_parts

namespace {

// What a plan's run is doing, for its statuses: "VMAF on the GPU", or
// "PSNR and SSIM in the app", or "HDR VMAF in the app".
std::string doing(const GpuPlan& plan) {
    return plan.backend == PlanRoute::cpu || plan.backend == PlanRoute::hdr ? metric_names(plan) + " in VideoMetricsLab"
                                                                            : "VMAF on the GPU";
}

// `plan`, with its CPU scorers saying which of their metrics the GPU
// calculates as each starts, as a metrics_on_gpu status.
GpuPlan reporting_gpu_metrics(const GpuPlan& plan, const StatusCallback& on_status) {
    GpuPlan reporting = plan;
    if (on_status) {
        reporting.on_gpu_metrics = [on_status](const std::vector<std::string>& metrics,
                                               const std::vector<std::string>& on_gpu) {
            on_status({metrics_on_gpu_text(metrics, on_gpu), StatusKind::metrics_on_gpu});
        };
    }
    return reporting;
}

// The plan's metrics scored outside FFmpeg's filters, each video decoded by
// an FFmpeg of its own whose frames the app pairs and the plan's scorer
// scores (GpuAttempt): VMAF, NEG and VMAF v1 on the GPU, or PSNR, SSIM and
// XPSNR in the app. Falls back to other decode plans when hardware decoding
// fails.
ParsedScores execute_gpu_run(const RunFrames& run, const VmafOptions& options, const GpuPlan& planned,
                             const ProgressCallback& on_progress, const StatusCallback& on_status) {
    const RunEnvironment& environment = run.environment;
    const VideoInfo& source = run.source;
    const VideoInfo& distorted = run.distorted;
    const CancelToken& cancel = run.cancel;
    const GpuPlan plan = reporting_gpu_metrics(planned, on_status);
    if (options.requested_metrics().empty()) {
        throw VmafRunError("Select at least one metric to calculate.");
    }
    const TempFolder folder = run_folder(
        plan.backend == PlanRoute::cpu || plan.backend == PlanRoute::hdr ? "vmaf_cpu_run_" : "vmaf_gpu_run_");
    const VmafOptions seeking = reading_near_range(options, environment, source, distorted, cancel);
    const std::vector<HardwareDecoding> ladder = fallback_ladder(run.decoding, &source, &distorted);
    std::optional<PairScores> scored;
    HardwareDecoding scored_from;  // FFmpeg's decoding in the attempt that gave the scores
    FfmpegOutcome outcome;
    std::size_t attempt_number = 0;
    // A write into the app's pipe that Windows refused is made again once a
    // run, with the same decoding: it may not happen again, and the next
    // plan would decode on the CPU for nothing.
    bool refusal_retried = false;
    bool same_again = false;  // this attempt is the last one's plan again
    while (attempt_number < ladder.size()) {
        // Before the FFmpegs, which it outlives.
        PairFeeds feeds(&source, &distorted, environment.ffmpeg, environment.ffprobe, cancel,
                        vvdec_wanted(options.gpu_decode, options.vvc_on_gpu), on_status);
        const HardwareDecoding decode = feeds.decoding(ladder[attempt_number]);
        if (on_status && !same_again) {
            on_status(attempt_number == 0
                          ? decoding_status("Running FFmpeg, " + doing(plan), decode)
                          : decoding_status("GPU decode failed, retrying", decode, Restart::other_decoder));
        }
        same_again = false;
        // Each attempt has its own scorer and pipes: a failed attempt's
        // cannot be used again.
        GpuAttempt attempt(plan, options.n_subsample);
        const auto abandon = [&attempt] {
            try {
                attempt.finish(false);
            } catch (const std::exception&) {
                // The failure that ends the attempt is the one to report.
            }
        };
        try {
            const std::vector<std::vector<std::string>> commands = build_stream_commands(
                environment.ffmpeg, distorted.path, source.path,
                build_stream_graphs(source, distorted, seeking, run.source_crop, run.distorted_crop, decode), decode,
                attempt.output_args(), run_inputs(feeds, source, distorted, seeking.range_seeks));
            for (const std::vector<std::string>& command : commands) {
                logger.info("FFmpeg: " + python_list2cmdline(command));
            }
            outcome = run_ffmpeg_pair(commands, {distorted.path, source.path},
                                      [&attempt](std::size_t command) {
                                          return attempt.take_output_descriptors(command);
                                      },
                                      [&attempt](std::size_t command) { return attempt.closed_pipe_of(command); },
                                      run.total_frames, on_progress, cancel, folder.path());
            // The scorer is built while the FFmpegs run; when it could not
            // start, that is the failure to report, not theirs.
            attempt.wait_started();
        } catch (const platform::ProcessError& error) {
            abandon();
            throw VmafRunError(std::string("FFmpeg could not be started: ") + error.what());
        } catch (...) {
            abandon();
            throw;
        }
        try {
            feeds.finish();  // a fed video decoded in part is no score
        } catch (const VvdecFeedFailed& error) {
            // vvdec-vulkan is off now (it cannot fail twice): the same attempt again, VVC decoded by VVdeC
            abandon();
            report_vvdec_feed_failed(error, on_status);
            same_again = true;
            continue;
        } catch (...) {
            abandon();
            throw;
        }
        // It throws when the scoring failed: FFmpeg's failure is then caused
        // by it, and no other decode plan would help.
        scored = attempt.finish(outcome.exit_code == 0);
        if (outcome.exit_code == 0) {
            scored_from = decode;
            break;
        }
        if (!refusal_retried && refused_frame_write(outcome.exit_code, outcome.errors)) {
            refusal_retried = true;
            same_again = true;
            report_refused_write(outcome, decode, on_status);
            continue;
        }
        log_failed_attempt(outcome, decode, attempt_number + 1 < ladder.size());
        ++attempt_number;
    }
    if (outcome.exit_code != 0) {
        throw VmafRunError("FFmpeg exited with code " + platform::exit_code_text(outcome.exit_code),
                           last_lines(outcome.errors, 25));
    }
    if (!scored) {
        throw LibvmafError("GPU VMAF scored no frames");
    }
    ParsedScores scores = gpu_scores(*scored, distorted.fps, options, run_range(options, source));
    note_ffmpeg_gpu_decoding(scored_from, on_status);
    return scores;
}

}  // namespace

namespace {

// What the passes that decode in the app call as vvdec-vulkan opens: a vvdec_used status, before it opens, so that a
// crash while it opens counts as its own (score_plan_apart).
std::function<void()> on_vvdec_opening(const StatusCallback& on_status) {
    return [on_status] {
        if (on_status) {
            on_status({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
        }
    };
}

// The plan's metrics with both videos decoded in this process, by the pass of its kind (pass_kind): VMAF and NEG on the
// GPU (score_decoded, or score_decoded_cuda with libvmaf's CUDA code), with VMAF v1 from whole frames
// (score_decoded_v1), HDR VMAF (score_decoded_hdr), or PSNR, SSIM and XPSNR (with VMAF on the CPU) in the app
// (score_decoded_cpu), over the same frames execute_gpu_run's FFmpegs would give the scorer.
ParsedScores score_decoded_here(const RunFrames& run, const VmafOptions& options, const GpuPlan& planned,
                                const std::pair<std::string, std::string>& decoders,
                                const ProgressCallback& on_progress, const StatusCallback& on_status) {
    const VideoInfo& source = run.source;
    const VideoInfo& distorted = run.distorted;
    const std::string& ffmpeg = run.environment.ffmpeg;
    const std::string& ffprobe = run.environment.ffprobe;
    const GpuPlan plan = reporting_gpu_metrics(planned, on_status);
    const FrameRange range = run_range(options, source);
    if (on_status) {
        on_status(decoding_status("Running " + doing(plan), run.decoding));
    }
    const bool want_vvdec = vvdec_wanted(options.gpu_decode, options.vvc_on_gpu);
    PairRequest request{.source = source,
                        .distorted = distorted,
                        .source_crop = run.source_crop,
                        .distorted_crop = run.distorted_crop,
                        .size = {plan.width, plan.height},
                        .bit_depth = plan.bit_depth,
                        .n_subsample = options.n_subsample,
                        .range = range,
                        .total_frames = run.total_frames,
                        .scale_algorithm = options.scale_algorithm,
                        .decoders = decoders,
                        .ffmpeg = ffmpeg,
                        .ffprobe = ffprobe,
                        .want_vvdec = want_vvdec,
                        .on_vvdec_opening = on_vvdec_opening(on_status),
                        .on_progress = on_progress,
                        .cancel = run.cancel};
    std::optional<VshipWork> vship;
    if (plan.vship) {
        request.vship = &vship.emplace(run.environment, options, *plan.vship, request);
    }
    const PairScores scored = [&] {
        switch (pass_kind(plan)) {
        case PassKind::cpu:
            return score_decoded_cpu(request, plan);
        case PassKind::hdr:
            return score_decoded_hdr(request, plan);
        case PassKind::v1:
            return score_decoded_v1(request, plan);
        case PassKind::cuda:
            return score_decoded_cuda(request, plan);
        case PassKind::vulkan:
            break;
        }
        return score_decoded(request, plan);
    }();
    if (vship) {
        run.vship->output = std::move(vship->output);
    }
    return gpu_scores(scored, distorted.fps, options, range);
}

// The plan's metrics outside FFmpeg's filters: where this process has a decoder for each video (decoders_here), the
// videos are decoded here, by the decoder FFmpeg would have used, or by the software decoder for a video FFmpeg would
// decode in software. The frames are the same, without FFmpeg's decoding and the CPU copies and pipes behind it.
// Otherwise, or when reading a video fails after it has started, FFmpeg decodes them; a GPU's decoder that fails ends
// the pass (GpuDecodingWrong). libvmaf's CUDA code takes only NVIDIA's decoder's pictures and the software decoder's,
// so with it VMAF and NEG without VMAF v1 are decoded here only by those. score_plan watches it for memory.
ParsedScores score_plan_unwatched(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                  const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::optional<std::pair<std::string, std::string>> decoders =
        app_decoders(run.source, run.distorted, run.decoding);
    if (decoders && packets_repeat_timestamps(run.environment.ffprobe, run.source.path, run.distorted.path)) {
        logger.info(doing(plan) + ": the videos are decoded by FFmpeg (a video's packets repeat timestamps)");
        refuse_app_decoding(run.source.path, run.distorted.path, on_status);
        decoders.reset();
    }
    const std::vector<std::string> keys = plan_keys(plan);
    if (decoders && (plan.backend != PlanRoute::cuda || std::find(keys.begin(), keys.end(), "vmaf_v1") != keys.end() ||
                     (libvmaf_cuda_takes(decoders->first) && libvmaf_cuda_takes(decoders->second)))) {
        try {
            return score_decoded_here(run, options, plan, *decoders, on_progress, on_status);
        } catch (const SeekRefused& error) {
            // Nothing scored yet: the same pass from the videos' start, with the decoders it had
            turn_off_range_seek(error.what());
            return score_plan_unwatched(run, options, plan, on_progress, on_status);
        } catch (const GpuDecodeUnavailableError& error) {
            if (decodes_with_vulkan(error.backend())) {
                // It refused: off for the run, and the same pass with the app's decoder on the CPU (vvdec_wanted is
                // false now, or decoder_here gives the software decoder: this runs once for each)
                turn_off_vulkan_decoder(error.backend(), error.what(), on_status);
                return score_plan_unwatched(run, options, plan, on_progress, on_status);
            }
            if (const std::optional<HardwareDecoding> other =
                    other_chroma_on_the_cpu(run.decoding, run.source, run.distorted, false)) {
                logger.info(doing(plan) + ": decoded on the CPU by the app instead (" + error.what() + ")");
                return score_plan_unwatched(run.with_decoding(*other), options, plan, on_progress, on_status);
            }
            // FFmpeg decodes the videos.
            logger.info(doing(plan) + ": the videos are decoded by FFmpeg (" + error.what() + ")");
        } catch (const GpuDecodeFailedError& error) {
            if (decodes_with_vulkan(error.backend())) {
                // It failed partway: the pass again from its first frame with the app's decoder on the CPU, not
                // FFmpeg's slower route
                fall_back_to_the_cpu(error, "the pass " + doing(plan), logger, on_status);
                return score_plan_unwatched(run, options, plan, on_progress, on_status);
            }
            if (error.gpu_decoder()) {
                // Scores made here another way would be thrown away: the run makes the whole task again on the CPU, its
                // black bars too, which may be found from the same decoder's pictures
                distrust_failed_decoder(error, on_status);
                throw GpuDecodingWrong(error.what());
            }
            const std::optional<HardwareDecoding> other =
                other_chroma_on_the_cpu(run.decoding, run.source, run.distorted, false);
            if (other && error.kind() != DecodeFailure::timestamps_repeat) {
                say_decoded_on_the_cpu(error, "the pass " + doing(plan), logger, on_status);
                return score_plan_unwatched(run.with_decoding(*other), options, plan, on_progress, on_status);
            }
            // FFmpeg decodes the videos; one whose packets repeat timestamps, in the pair's later passes too
            const std::pair videos(run.source.path, run.distorted.path);
            fall_back_to_ffmpeg(error,
                                "Decoding for " +
                                    (plan.backend == PlanRoute::cpu ? metric_names(plan) : "VMAF on the GPU") + " failed",
                                logger, on_status, &videos);
        }
    }
    if (plan.vship) {
        run.vship->refuse("FFmpeg decodes the videos of VMAF's pass");
    }
    return execute_gpu_run(run, options, plan, on_progress, on_status);
}

// The metrics a pass scores: its plan's own and those beside them, Vship's too.
std::vector<std::string> pass_keys(const GpuPlan& plan) {
    std::vector<std::string> keys = plan_keys(plan);
    for (const std::string& key : plan.beside) {
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
            keys.push_back(key);
        }
    }
    if (plan.vship) {
        keys.insert(keys.end(), plan.vship->keys.begin(), plan.vship->keys.end());
    }
    return keys;
}

// The metrics of the CPU's that the plan's GPU may calculate beside them (CpuPart::gpu): CIEDE2000, CAMBI, MS-SSIM and
// VMAF YUV's U and V.
std::vector<std::string> extra_gpu_metrics(const GpuPlan& plan) {
    return may_run_on_gpu(pass_keys(plan), plan.cpu.gpu.has_value(), plan.cpu.vmaf_on_vulkan, plan.cpu.kept_on_cpu);
}

// The pass's GPU's memory (MemoryWatch): the GPU the Vulkan engine scores
// its metrics on. None where it uses none (libvmaf's CUDA code alone, whose
// memory Vulkan's budget may not see, and the CPU).
MemoryWatch::GpuReader pass_gpu_memory(const GpuPlan& plan) {
    const std::optional<int> device = plan.backend == PlanRoute::vulkan ? std::optional(plan.device)
                                      : plan.cpu.gpu                    ? plan.cpu.gpu
                                                                        : plan.hdr.gpu;
    if (!device) {
        return nullptr;
    }
    return [device = *device] { return vulkan_memory(device); };
}

}  // namespace

namespace run_parts {

// A pass of `keys` that `score` scores (given the run and the progress
// callback to score it with), watched for memory (memory_fit.h) where its
// metrics could be split: a pass found not to fit as it starts is stopped,
// and it and one refused memory throw MemoryShort, for the run to score its
// metrics in halves (score_fitting). Its own token, a child of the run's
// (CancelToken::child), stops it alone. `gpu_memory`: the pass's GPU's, if any.
ParsedScores score_watched(const RunFrames& run, const std::vector<std::string>& keys,
                           MemoryWatch::GpuReader gpu_memory, const ProgressCallback& on_progress,
                           const StatusCallback& on_status,
                           const std::function<ParsedScores(const RunFrames&, const ProgressCallback&)>& score) {
    MemoryWatch watch(keys, std::move(gpu_memory), [] { return platform::memory_headroom(); });
    if (!watch.active()) {
        return score(run, on_progress);
    }
    CancelToken pass = run.cancel.child();
    const ProgressCallback progress = [&](long long done, long long whole, double fps) {
        // FFmpeg's reader threads report progress, which must not throw: a check that fails is no shortage.
        try {
            if (watch.check(done)) {
                pass.cancel();
                if (on_status) {  // now: it can take seconds to end
                    on_status(low_memory_status(watch.shortage()->text));
                }
            }
        } catch (const std::exception&) {
        }
        if (pass.cancelled()) {
            return;  // its frames count no more
        }
        if (on_progress) {
            on_progress(done, whole, fps);
        }
    };
    try {
        return score(run.with_cancel(pass), progress);
    } catch (const std::exception& error) {
        if (run.cancel.cancelled() || dynamic_cast<const MemoryShort*>(&error) != nullptr ||
            dynamic_cast<const GpuDecodingWrong*>(&error) != nullptr) {
            throw;
        }
        std::optional<MemoryShortage> shortage = watch.shortage();
        if (!shortage) {
            if (dynamic_cast<const GpuMetricsFailed*>(&error) != nullptr) {
                throw;  // refused memory too: the pass is made again whole (score_plan_or_again)
            }
            const std::optional<bool> on_gpu = memory_refused(error);
            if (!on_gpu || memory_split_groups(keys, *on_gpu) < 2) {
                throw;
            }
            shortage = MemoryShortage{*on_gpu, error.what()};
        }
        throw MemoryShort(*shortage);
    }
}

// score_plan_unwatched, watched for memory (score_watched).
ParsedScores score_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                        const ProgressCallback& on_progress, const StatusCallback& on_status) {
    return score_watched(run, pass_keys(plan), pass_gpu_memory(plan), on_progress, on_status,
                         [&](const RunFrames& watched, const ProgressCallback& progress) {
                             return score_plan_unwatched(watched, options, plan, progress, on_status);
                         });
}

}  // namespace run_parts

namespace {

// ----------------------------------------------- PSNR, SSIM and XPSNR in the app

// The metric FFmpeg's libvmaf feature is, where the app scores it itself.
std::optional<std::string> cpu_metric_of_feature(const std::string& feature) {
    if (feature == "name=psnr") {
        return "psnr";
    }
    if (feature == "name=float_ssim") {
        return "ssim";
    }
    return std::nullopt;
}

// XPSNR's frame rate, in whole frames per second, as FFmpeg's xpsnr filter
// takes it from its second input, the test video: FFmpeg gives an input the
// rate av_guess_frame_rate() returns, r_frame_rate when the average rate is
// known and within a tenth of it. Otherwise that rate cannot be predicted
// here, and FFmpeg's filter scores XPSNR (of 8 bits; of more, nothing does:
// ffmpeg_scores_xpsnr).
std::optional<int> xpsnr_frame_rate(const VideoInfo& info) {
    const double average = info.average_fps, nominal = info.nominal_fps;
    if (average <= 0 || nominal <= 0 || std::abs(1.0 - average / nominal) >= 0.09) {
        return std::nullopt;
    }
    return static_cast<int>(nominal);
}

// Whether libvmaf-fast's port of FFmpeg's xpsnr filter gives exactly
// FFmpeg's score for this comparison, as FFmpeg gives it for pictures whose
// rows are not padded (ffmpeg_scores_xpsnr): up to 12 bits, and an even size
// above 2048x1152 (FFmpeg's filter reads beyond the picture of an odd one).
bool xpsnr_in_app(int width, int height, int bit_depth) {
    if (bit_depth > 12 || (static_cast<long long>(width) * height > 2048LL * 1152 && is_odd_size(width, height))) {
        return false;
    }
    return cpu_scores_xpsnr();
}

// Whether the app will decode both videos itself (score_decoded_cpu), as far
// as can be known before it asks the decoders: a video compared at another
// size only with a decoder that scales it as `ffmpeg` would (scaling_refusal).
bool decoded_in_app(const VideoInfo& source, const VideoInfo& distorted, const std::optional<CropBox>& source_crop,
                    const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                    const std::string& scale_algorithm, const HardwareDecoding& decoding, const std::string& ffmpeg) {
    const std::optional<std::pair<std::string, std::string>> decoders =
        app_decoders(source, distorted, decoding);  // as score_plan
    if (!decoders || !decodes_codec(ascii_lower(source.codec_name), decoders->first) ||
        !decodes_codec(ascii_lower(distorted.codec_name), decoders->second) ||
        source.full_range() != distorted.full_range()) {  // as require_same_range
        return false;
    }
    const auto decodes_here = [&ffmpeg](const DecodePlan& plan) {
        return !plan.scaled() || !scaling_refusal(plan, ffmpeg);
    };
    try {
        return decodes_here(plan_decode(source, source_crop, 6, true, size, scale_algorithm)) &&
               decodes_here(plan_decode(distorted, distorted_crop, 6, true, size, scale_algorithm));
    } catch (const GpuDecodeUnavailableError&) {
        return false;
    }
}

}  // namespace

namespace run_parts {

// The model= value of the run's VMAF at the size compared: the one chosen, or, for Auto, the one for that size.
std::string run_vmaf_model(const VmafOptions& options, int width, int height) {
    return options.model_choice != auto_model_choice ? options.model : model_for_resolution(width, height);
}

// The plan for scoring VMAF, NEG and v1 on the CPU, PSNR, SSIM and XPSNR
// with the bundled libvmaf in the app (run_cpu_metrics) instead of with
// FFmpeg's libvmaf and xpsnr filters, or nothing to leave them to FFmpeg's
// filters. VMAF's models are FFmpeg's (libvmaf_options), each by its key's
// name. XPSNR of 8 bits stays with FFmpeg where libvmaf-fast's score would
// not be FFmpeg's exactly (xpsnr_frame_rate, xpsnr_in_app), while the others
// are still scored in the app; of more bits, FFmpeg's would be wrong
// (ffmpeg_scores_xpsnr): it is the app's, or nobody's, as the app's own
// metrics are always (app_only_metrics). `cores` are "Auto"'s threads;
// `ffmpeg` scales a video the decoders cannot (decoded_in_app).
std::optional<GpuPlan> cpu_metrics_plan(const VmafOptions& options, std::pair<int, int> size,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        const HardwareDecoding& decoding,
                                        const std::optional<CropBox>& source_crop,
                                        const std::optional<CropBox>& distorted_crop, unsigned cores,
                                        const std::string& ffmpeg) {
    if (!cpu_metrics_in_app()) {
        return std::nullopt;
    }
    const auto [width, height] = size;
    GpuModels models;  // VMAF's (CpuScorer's vmaf_models)
    if (options.switches.on("vmaf")) {
        models.emplace_back("vmaf", run_vmaf_model(options, width, height));
    }
    if (options.switches.on("vmaf_neg")) {
        models.emplace_back("vmaf_neg", "version=vmaf_v0.6.1neg");
    }
    if (options.switches.on("vmaf_v1")) {
        models.emplace_back("vmaf_v1", options.model_v1);  // its file (resolve_run_models)
    }
    std::vector<std::string> metrics;
    for (const std::string& feature : options.extra_features) {
        const std::optional<std::string> metric = cpu_metric_of_feature(feature);
        if (!metric) {
            return std::nullopt;
        }
        if (std::find(metrics.begin(), metrics.end(), *metric) == metrics.end()) {
            metrics.push_back(*metric);
        }
    }
    bool app_only = false;  // a metric FFmpeg's filters do not score
    for (const MetricDefinition& metric : vml::metrics()) {  // a plane right after its metric
        if (scored_in_app(metric.key) && options.metric_enabled(metric.key)) {
            metrics.emplace_back(metric.key);
            app_only = true;
        }
    }
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, distorted.pix_fmt}));
    const std::optional<int> frame_rate = options.switches.on("xpsnr") ? xpsnr_frame_rate(distorted) : std::nullopt;
    // Where FFmpeg's filter would score XPSNR wrongly, the speed it would
    // give is no reason to leave XPSNR to it.
    const bool ffmpeg_may_score = ffmpeg_scores_xpsnr(depth);
    if (frame_rate && xpsnr_in_app(width, height, depth)) {
        metrics.emplace_back("xpsnr");
    } else if (options.switches.on("xpsnr") && ffmpeg_may_score && !(decoding.source && decoding.distorted) &&
               !app_only && models.empty()) {
        // XPSNR's FFmpeg beside them would decode the videos again, and a
        // video the CPU decodes would then be decoded twice on the CPU: 70%
        // more CPU per frame for a 4K film against its encode, and slower for
        // a 4K film against a 1080p encode (97 fps against 112). FFmpeg's
        // single run decodes each video once for both libvmaf and XPSNR. The
        // app's own metrics are the app's alone, and VMAF is the app's where
        // it can (its SIMD), so XPSNR's FFmpeg is then run beside them.
        return std::nullopt;
    }
    if (metrics.empty() && models.empty()) {
        return std::nullopt;
    }
    if (metrics == std::vector<std::string>{"xpsnr"} && ffmpeg_may_score &&
        !decoded_in_app(source, distorted, source_crop, distorted_crop, size, options.scale_algorithm, decoding,
                        ffmpeg)) {
        // XPSNR alone, with its frames from FFmpeg's pipes: FFmpeg's own filter keeps up with FFmpeg's decoding and
        // uses far less than scoring it in the app (measured before v2.1, for a 4K film against a 1080p encode: half
        // the CPU, and 453 MB against 825).
        return std::nullopt;
    }
    GpuPlan plan;
    plan.models = std::move(models);
    for (const std::string& metric : metrics) {
        plan.models.emplace_back(metric, metric);
    }
    plan.width = width;
    plan.height = height;
    plan.bit_depth = depth;
    plan.backend = PlanRoute::cpu;
    plan.cpu.threads = options.n_threads > 0 ? options.n_threads : static_cast<int>(cores);
    plan.cpu.frame_rate = frame_rate.value_or(0);
    plan.cpu.cambi = cambi_input(source, distorted, distorted_crop);
    return plan;
}

}  // namespace run_parts

namespace {

// ------------------------------------------- the GPU's run in a process of its own

ParsedScores read_scores(const nlohmann::json& result, const std::filesystem::path& folder, double fps) {
    ParsedScores scores;
    const auto count = result.at("frames").get<std::size_t>();
    scores.order = result.at("order").get<std::vector<std::string>>();
    scores.features_on_gpu = result.value("features_on_gpu", std::vector<std::string>{});
    std::ifstream file(folder / scores_file, std::ios::binary);
    scores.frame.resize(count);
    file.read(reinterpret_cast<char*>(scores.frame.data()), static_cast<std::streamsize>(count * sizeof(int)));
    for (const std::string& key : scores.order) {
        std::vector<float>& values = scores.metrics[key];
        values.resize(count);
        file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    }
    for (const std::string& key : result.value("exact", std::vector<std::string>{})) {
        std::vector<double>& values = scores.exact[key];
        values.resize(count);
        file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(double)));
    }
    if (!file) {
        throw std::runtime_error("The scores could not be read back from the process that made them.");
    }
    scores.time = times_of(scores.frame, fps);
    return scores;
}

// One attempt of score_plan_apart: the child's run, `vvdec_used` set where it opened vvdec-vulkan.
ParsedScores run_plan_child(std::string_view task, const RunFrames& run, const VmafOptions& options,
                            const GpuPlan& plan, const ProgressCallback& on_progress, const StatusCallback& on_status,
                            bool& vvdec_used) {
    nlohmann::json request =
        pair_json(run.environment, run.source, run.distorted, options, {run.source_crop, run.distorted_crop});
    request["plan"] = plan_json(plan);
    request["total_frames"] = run.total_frames;
    request["decoding"] = decoding_json(run.decoding);
    add_pair_facts(request, run.environment.ffprobe, run.source.path, run.distorted.path);
    ParsedScores scores;
    run_isolated(
        task, "libvmaf", request,
        [&](const nlohmann::json& message) { take_child_report(message, on_progress, on_status, vvdec_used); },
        run.cancel,
        [&](const nlohmann::json& result, const std::filesystem::path& folder) {
            scores = read_scores(result, folder, run.distorted.fps);
            if (plan.vship) {
                run.vship->output = perceptual_output_from(result.at("vship"), folder);
            }
        },
        // VMAF's pass (the Vulkan engine or libvmaf's CUDA code), and the CPU metrics' where the engine scores some;
        // else the CPU metrics' decoding their videos on a GPU
        task == "gpu-run" || plan.cpu.gpu || plan.hdr.gpu ? ChildGpu::pass
        : decodes_on_gpu(run.decoding, run.source, run.distorted,
                         vvdec_wanted(options.gpu_decode, options.vvc_on_gpu))
            ? ChildGpu::decoder
            : ChildGpu::none);
    return scores;
}

// The plan's metrics scored in a process of its own (score_plan in the child, `task` "gpu-run" or "cpu-metrics", HDR
// VMAF's too), so that a crash in libvmaf, the GPU's code or its driver ends that process and not the run. A child that
// decoded with a Vulkan decoder and then failed or crashed, where it did not turn that off itself, is run once more with
// it off (the app's decoders on the CPU), still in the caller's GPU turn. Throws what run_isolated throws.
ParsedScores score_plan_apart(std::string_view task, const RunFrames& run, const VmafOptions& options,
                              const GpuPlan& plan, const ProgressCallback& on_progress,
                              const StatusCallback& on_status) {
    return again_without_vulkan_decoders(
        [&](bool& vvdec_used) {
            return run_plan_child(task, run, options, plan, on_progress, on_status, vvdec_used);
        },
        run.decoding, on_status);
}

// Whether the pass whose GPU metrics `failed` by `error` is made again as it was, on the GPU alone: where other GPU
// tasks ran beside it (retry_alone_on_gpu), as running side by side must never change a score. Otherwise it is made
// again with them on the CPU, which is logged and said here, calling them `them`.
bool again_alone_on_gpu(const std::exception& error, const std::vector<std::string>& failed, const std::string& them,
                        const CancelToken& cancel, const StatusCallback& on_status) {
    const std::string why = error.what();
    if (retry_alone_on_gpu(cancel, failed, on_status)) {
        logger.warning(why + ", beside other GPU tasks; the pass is made again alone");
        return true;
    }
    logger.warning(why + "; the pass is made again with " + them + " on the CPU");
    if (on_status) {
        on_status({.text = why + "; calculating " + them + " on the CPU\xE2\x80\xA6",
                   .restart = Restart::gpu_error,
                   .to_cpu = failed});
    }
    return false;
}

// `plan` scored, in a process of its own where a program to run it is set (score_plan_apart, `task`), else here, and
// made again where metrics the Vulkan engine scores beside VMAF or without it (CIEDE2000, CAMBI, MS-SSIM, VMAF YUV's
// U and V: CpuPart::gpu) fail: on the GPU alone, then with them in libvmaf on the CPU (again_alone_on_gpu). So is a
// "cpu-metrics" process that crashed with them or with HDR VMAF's features on the GPU (a driver crash or reset that
// ends it rather than losing the device): FFmpeg's filters, the caller's fallback, cannot score them. One with VMAF
// on the GPU is run_on_gpu's to answer.
ParsedScores score_plan_or_again(std::string_view task, const RunFrames& run, const VmafOptions& options,
                                 GpuPlan plan, const ProgressCallback& on_progress, const StatusCallback& on_status) {
    while (true) {
        try {
            return isolation_program() ? score_plan_apart(task, run, options, plan, on_progress, on_status)
                                       : score_plan(run, options, plan, on_progress, on_status);
        } catch (const GpuMetricsFailed& error) {
            if (!plan.cpu.gpu) {
                throw;
            }
            if (!again_alone_on_gpu(error, extra_gpu_metrics(plan), "them", run.cancel, on_status)) {
                plan.cpu.gpu.reset();  // VMAF YUV's U and V go with it (CpuScorer: vmaf_on_vulkan uses its GPU)
            }
        } catch (const IsolatedCrashError& error) {
            if (task != "cpu-metrics" || (!plan.cpu.gpu && !plan.hdr.gpu)) {
                throw;
            }
            std::vector<std::string> failed = extra_gpu_metrics(plan);
            if (plan.hdr.gpu) {
                failed.emplace_back("vmaf_hdr");
            }
            if (!again_alone_on_gpu(error, failed, metric_labels(failed, " and "), run.cancel, on_status)) {
                plan.cpu.gpu.reset();
                plan.hdr.gpu.reset();
            }
        }
    }
}

}  // namespace

namespace run_parts {

// The plan's CPU metrics (and HDR VMAF's) scored in the app (score_plan_or_again). Throws what that throws.
ParsedScores score_cpu_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                            const ProgressCallback& on_progress, const StatusCallback& on_status) {
    return score_plan_or_again("cpu-metrics", run, options, plan, on_progress, on_status);
}

void VshipWish::refuse(const std::string& why) {
    output = {};
    for (const std::string& key : keys) {
        set_failure(output.failures, key, why);
    }
}

}  // namespace run_parts

namespace {

// VMAF, NEG and VMAF v1 on the GPU (score_plan), with the plan's CPU metrics
// beside them, beside the video's other GPU tasks where they fit one pass
// (gpu_share.h; score_plan_or_again). Throws what that throws.
ParsedScores score_gpu_pass(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                            const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::string models;
    for (const auto& [key, model] : plan.models) {
        models += (models.empty() ? "" : ", ") + model;
    }
    std::string beside;
    if (!plan.beside.empty()) {
        // CIEDE2000, CAMBI and MS-SSIM may go to the GPU with one given them (not those set to the CPU), VMAF YUV's
        // U and V on the Vulkan engine's (cpu_plan); libvmaf on the CPU scores the others, HDR VMAF's on threads of
        // its own (log_hdr_vmaf).
        const std::vector<std::string> maybe_gpu =
            may_run_on_gpu(plan.beside, plan.cpu.gpu.has_value(), plan.cpu.vmaf_on_vulkan, plan.cpu.kept_on_cpu);
        const auto on_cpu = [&maybe_gpu](const std::string& key) {
            return std::find(maybe_gpu.begin(), maybe_gpu.end(), key) == maybe_gpu.end();
        };
        const bool cpu_library = std::any_of(plan.beside.begin(), plan.beside.end(), on_cpu);
        const bool cpu_metrics = std::any_of(plan.beside.begin(), plan.beside.end(), [&on_cpu](const std::string& key) {
            return is_cpu_metric(key) && on_cpu(key);
        });
        beside = ", with " + cpu_metrics_text(plan.beside, maybe_gpu) + " beside it from the same frames";
        if (cpu_library) {
            beside += " (" + cpu_library_build() +
                      (cpu_metrics ? ", the CPU's metrics on " + std::to_string(plan.cpu.threads) + " threads" : "") +
                      ")";
        }
    }
    logger.info("VMAF on the GPU (" + models +
                "): " + (plan.backend == PlanRoute::vulkan ? vulkan_library_build() : cuda_library_build()) + beside);
    return score_plan_or_again("gpu-run", run, options, plan, on_progress, on_status);
}

}  // namespace

namespace run_parts {

// score_gpu_pass, made again without Vship's metrics where it had them and failed, whatever failed it: a crash or a
// want of memory may be theirs. VMAF then keeps the GPU it would have had alone, and the run says why Vship's go to a
// pass of their own. A run that asks again (beside fewer tasks, or for its CPU metrics apart) asks without them.
ParsedScores score_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                          const ProgressCallback& on_progress, const StatusCallback& on_status) {
    GpuPlan alone = plan;
    alone.vship.reset();
    if (!plan.vship || run.vship->refused()) {
        return score_gpu_pass(run, options, alone, on_progress, on_status);
    }
    try {
        return score_gpu_pass(run, options, plan, on_progress, on_status);
    } catch (const std::exception& error) {
        const bool memory = dynamic_cast<const MemoryShort*>(&error) != nullptr;
        if (run.cancel.cancelled() || (ends_the_run(error) && !memory)) {
            throw;
        }
        const std::string failed = "VMAF with " + metric_labels(plan.vship->keys, " and ") + " beside it failed (" +
                                   std::string(without_full_stop(error.what())) + ")";
        logger.warning(failed + "; the pass is made again without " + metric_labels(plan.vship->keys, " and "));
        run.vship->refuse(failed);
        if (on_status) {
            on_status({.text = failed + "; calculating VMAF again without it\xE2\x80\xA6",
                       .restart = memory ? Restart::low_memory : Restart::gpu_error});
        }
    }
    return score_gpu_pass(run, options, alone, on_progress, on_status);
}

// score_on_gpu without metrics beside, or nothing when it fails for any
// reason but Cancel: the run is then made again with VMAF on the CPU, as on a
// PC without a GPU that scores it.
std::optional<ParsedScores> run_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                       const ProgressCallback& on_progress, const StatusCallback& on_status) {
    try {
        return score_on_gpu(run, options, plan, on_progress, on_status);
    } catch (const std::exception& error) {
        if (ends_the_run(error)) {
            throw;
        }
        if (retry_alone_on_gpu(run.cancel, plan_keys(plan), on_status)) {
            // Other tasks were on the GPU beside it (gpu_share.h): it runs again on the GPU alone, as it would have
            // without them, before the CPU, whose scores differ.
            logger.warning(std::string("VMAF on the GPU failed beside other GPU tasks; running it again alone: ") +
                           error.what());
            return run_on_gpu(run, options, plan, on_progress, on_status);
        }
        logger.error(std::string("VMAF on the GPU failed; calculating it on the CPU: ") + error.what());
        forget_gpu_checks();  // the saved check said this GPU works: check it again next start
        if (on_status) {
            on_status({.text = std::string(vmaf_gpu_failed) + " (" + error.what() + "); calculating it on the CPU…",
                       .kind = StatusKind::gpu_vmaf_failed,
                       .restart = Restart::gpu_error,
                       .to_cpu = plan_keys(plan),
                       .backup = BackupUsed{Backup::cpu_after_gpu_error, plan_keys(plan),
                                            std::string(without_full_stop(error.what()))}});
        }
        return std::nullopt;
    }
}

}  // namespace run_parts

}  // namespace vml

// GPU and in-app scoring passes (ffmpeg_run.h): score conversion, decode-and-score execution,
// CPU-metric planning, isolated child processes, and GPU-to-CPU fallback.

#include "vml/ffmpeg_run.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>

#include "ffmpeg_run_parts.h"
#include "structural_beside.h"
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

// Shared run logger (same channel as ffmpeg_run.cpp).
const app_log::Logger logger("vml.vmaf_runner");

}  // namespace

namespace run_parts {

// Converts PairScores to ParsedScores (32-bit floats timed at `fps`, filtered to `range`).
// Throws if no frames were scored or any requested metric is missing.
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
        // Only columns present in `order` are retained across child processes.
        if (std::find(scores.order.begin(), scores.order.end(), key) == scores.order.end()) {
            missing.push_back(key);
        }
    }
    if (!missing.empty()) {
        throw VmafRunError("No scores for requested metrics: " + join(missing, ", "));
    }
    return scores;
}

// Formats the plan's metrics for status messages (e.g. "VMAF v0.6.1, PSNR and SSIM").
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

// Short phase description for status updates ("VMAF on the GPU" or "<metrics> in VideoMetricsLab").
std::string doing(const GpuPlan& plan) {
    return plan.backend == PlanRoute::cpu || plan.backend == PlanRoute::hdr ? metric_names(plan) + " in VideoMetricsLab"
                                                                            : "VMAF on the GPU";
}

// Attaches a metrics_on_gpu status callback to `plan`.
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

// Scores `planned` by piping two FFmpeg decode processes into GpuAttempt, walking the
// hardware-decoding fallback ladder on decode failure.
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
    HardwareDecoding scored_from;  // Decoding plan that succeeded.
    FfmpegOutcome outcome;
    std::size_t attempt_number = 0;
    // Retry a transient Windows pipe-write refusal once with the same decode plan before falling back.
    bool refusal_retried = false;
    bool same_again = false;  // True when retrying the current ladder entry.
    while (attempt_number < ladder.size()) {
        // Declared before the FFmpeg processes so feeds outlive them.
        PairFeeds feeds(&source, &distorted, environment.ffmpeg, environment.ffprobe, cancel,
                        vvdec_wanted(options.gpu_decode, options.vvc_on_gpu), on_status);
        const HardwareDecoding decode = feeds.decoding(ladder[attempt_number]);
        if (on_status && !same_again) {
            on_status(attempt_number == 0
                          ? decoding_status("Running FFmpeg, " + doing(plan), decode)
                          : decoding_status("GPU decode failed, retrying", decode, Restart::other_decoder));
        }
        same_again = false;
        // Each attempt needs a fresh scorer and pipes.
        GpuAttempt attempt(plan, options.n_subsample);
        const auto abandon = [&attempt] {
            try {
                attempt.finish(false);
            } catch (const std::exception&) {
                // Keep the original failure rather than masking it during cleanup.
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
            // Scorer initializes concurrently with FFmpeg; report scorer startup failure first.
            attempt.wait_started();
        } catch (const platform::ProcessError& error) {
            abandon();
            throw VmafRunError(std::string("FFmpeg could not be started: ") + error.what());
        } catch (...) {
            abandon();
            throw;
        }
        try {
            feeds.finish();  // Partial feed decode invalidates the scores.
        } catch (const VvdecFeedFailed& error) {
            // vvdec-vulkan is now disabled; retry this attempt with CPU VVdeC.
            abandon();
            report_vvdec_feed_failed(error, on_status);
            same_again = true;
            continue;
        } catch (...) {
            abandon();
            throw;
        }
        // Throws on scorer error; FFmpeg errors caused by a dead scorer do not warrant a decode fallback.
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

// Emits a vvdec_used status before vvdec-vulkan opens so an open-time crash is attributed to it.
std::function<void()> on_vvdec_opening(const StatusCallback& on_status) {
    return [on_status] {
        if (on_status) {
            on_status({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
        }
    };
}

// Scores `planned` by decoding both videos in-process via the pass matching pass_kind(plan).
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
    std::optional<StructuralWork> structural;
    if (plan.structural) {
        request.structural = &structural.emplace(StructuralWork{plan.structural->keys, plan.structural->on_gpu, {}});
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
    if (structural) {
        run.structural->output = std::move(structural->output);
    }
    return gpu_scores(scored, distorted.fps, options, range);
}

// Runs `plan` using in-process decoders when available, falling back to CPU or FFmpeg pipes on error.
// GPU decoder failures throw GpuDecodingWrong so the whole task restarts on CPU.
// Wrapped by score_plan() for memory monitoring.
ParsedScores score_plan_unwatched(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                  const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::optional<std::pair<std::string, std::string>> decoders =
        app_decoders(run.source, run.distorted, run.decoding);
    if (decoders && packets_repeat_timestamps(run.environment.ffprobe, run.source, run.distorted)) {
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
            // Nothing scored yet; retry from frame 0 with range seeking disabled.
            turn_off_range_seek(error.what());
            return score_plan_unwatched(run, options, plan, on_progress, on_status);
        } catch (const GpuDecodeUnavailableError& error) {
            if (decodes_with_vulkan(error.backend())) {
                // Disable this Vulkan decoder for the run and retry with in-process CPU decoding.
                turn_off_vulkan_decoder(error.backend(), error.what(), on_status);
                return score_plan_unwatched(run, options, plan, on_progress, on_status);
            }
            if (const std::optional<HardwareDecoding> other =
                    other_chroma_on_the_cpu(run.decoding, run.source, run.distorted, false)) {
                logger.info(doing(plan) + ": decoded on the CPU by the app instead (" + error.what() + ")");
                return score_plan_unwatched(run.with_decoding(*other), options, plan, on_progress, on_status);
            }
            // Fall back to FFmpeg decoding.
            logger.info(doing(plan) + ": the videos are decoded by FFmpeg (" + error.what() + ")");
        } catch (const GpuDecodeFailedError& error) {
            if (decodes_with_vulkan(error.backend())) {
                // Failed mid-stream; retry from frame 0 with the in-process CPU decoder rather than slower FFmpeg.
                fall_back_to_the_cpu(error, "the pass " + doing(plan), logger, on_status);
                return score_plan_unwatched(run, options, plan, on_progress, on_status);
            }
            if (error.gpu_decoder()) {
                // Restart the entire task on CPU (including black-bar detection that may have used this decoder).
                distrust_failed_decoder(error, on_status);
                throw GpuDecodingWrong(error.what());
            }
            const std::optional<HardwareDecoding> other =
                other_chroma_on_the_cpu(run.decoding, run.source, run.distorted, false);
            if (other && error.kind() != DecodeFailure::timestamps_repeat) {
                say_decoded_on_the_cpu(error, "the pass " + doing(plan), logger, on_status);
                return score_plan_unwatched(run.with_decoding(*other), options, plan, on_progress, on_status);
            }
            // Fall back to FFmpeg; if timestamps repeat, remember so later passes also use FFmpeg.
            const std::pair videos(run.source.path, run.distorted.path);
            fall_back_to_ffmpeg(error,
                                "Decoding for " +
                                    (plan.backend == PlanRoute::cpu ? metric_names(plan) : "VMAF on the GPU") + " failed",
                                logger, on_status, &videos);
        }
    }
    if (plan.vship) {
        run.vship->refuse("FFmpeg decodes the videos of the pass");
    }
    if (plan.structural) {
        run.structural->refuse("FFmpeg decodes the videos of the pass");
    }
    return execute_gpu_run(run, options, plan, on_progress, on_status);
}

// All metric keys scored by this pass, including `beside`, `vship`, and `structural` metrics.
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
    if (plan.structural) {
        keys.insert(keys.end(), plan.structural->keys.begin(), plan.structural->keys.end());
    }
    return keys;
}

// Metrics that may run on the Vulkan GPU alongside CPU metrics (CIEDE2000, CAMBI, MS-SSIM, VMAF YUV U/V).
std::vector<std::string> extra_gpu_metrics(const GpuPlan& plan) {
    return may_run_on_gpu(pass_keys(plan), plan.cpu.gpu.has_value(), plan.cpu.vmaf_on_vulkan, plan.cpu.kept_on_cpu);
}

// Whether to split the pass when the PC's memory runs short. Metrics on the CPU take the PC's memory for their
// frames and threads, and Vship's are first taken out by score_on_gpu(): both always split.
bool split_frees_ram(const GpuPlan& plan, double fps) {
    const std::vector<std::string> keys = pass_keys(plan);
    const std::vector<std::string> cpu_route_on_gpu =
        plan.cpu.gpu ? gpu_metrics_of(keys, cambi_options(plan.cpu.cambi, plan.width, plan.height, plan.bit_depth),
                                      plan.cpu.kept_on_cpu)
                     : std::vector<std::string>{};
    const bool vmaf_on_gpu = plan.backend == PlanRoute::vulkan || plan.backend == PlanRoute::cuda;
    const bool all_on_gpu = std::all_of(keys.begin(), keys.end(), [&](const std::string& key) {
        if (key == "vmaf_hdr") {
            return plan.hdr.gpu.has_value();
        }
        if (is_chroma_vmaf(key)) {
            return plan.cpu.vmaf_on_vulkan;
        }
        return (vmaf_on_gpu && is_vmaf_model_key(key)) ||
               std::find(cpu_route_on_gpu.begin(), cpu_route_on_gpu.end(), key) != cpu_route_on_gpu.end();
    });
    return plan.vship || plan.structural || !all_on_gpu ||
           split_frees_memory(keys, plan.width, plan.height, fps, plan.bit_depth > 8);
}

// Returns a GPU-memory reader for the plan's Vulkan device, or nullptr for CPU/CUDA-only passes.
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

// Runs `score` under a MemoryWatch when `keys` can be split on low memory.
// Cancels the pass via a child token and throws MemoryShort so the caller can split metrics into halves.
ParsedScores score_watched(const RunFrames& run, const std::vector<std::string>& keys,
                           MemoryWatch::GpuReader gpu_memory, const ProgressCallback& on_progress,
                           const StatusCallback& on_status,
                           const std::function<ParsedScores(const RunFrames&, const ProgressCallback&)>& score,
                           bool split_frees_ram) {
    MemoryWatch watch(keys, std::move(gpu_memory), [] { return platform::memory_headroom(); }, split_frees_ram);
    if (!watch.active()) {
        return score(run, on_progress);
    }
    CancelToken pass = run.cancel.child();
    const ProgressCallback progress = [&](long long done, long long whole) {
        // Progress runs on FFmpeg reader threads and must not throw; ignore failed memory queries.
        try {
            if (watch.check(done)) {
                pass.cancel();
                if (on_status) {  // Notify immediately since teardown can take seconds.
                    on_status(low_memory_status(watch.shortage()->text));
                }
            }
        } catch (const std::exception&) {
        }
        if (pass.cancelled()) {
            return;  // Drop trailing progress updates after cancellation.
        }
        if (on_progress) {
            on_progress(done, whole);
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
                throw;  // Let score_plan_or_again() retry the whole pass (alone or on CPU).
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

// Runs score_plan_unwatched() under MemoryWatch.
ParsedScores score_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                        const ProgressCallback& on_progress, const StatusCallback& on_status) {
    return score_watched(
        run, pass_keys(plan), pass_gpu_memory(plan), on_progress, on_status,
        [&](const RunFrames& watched, const ProgressCallback& progress) {
            return score_plan_unwatched(watched, options, plan, progress, on_status);
        },
        split_frees_ram(plan, run.distorted.fps));
}

}  // namespace run_parts

namespace {

// ----------------------------------------------- PSNR, SSIM and XPSNR in the app

// Returns the integer FPS FFmpeg's xpsnr filter would use (av_guess_frame_rate), or nullopt if ambiguous.
// When nullopt, 8-bit XPSNR stays with FFmpeg's filter (higher bit depths are handled by ffmpeg_scores_xpsnr).
std::optional<int> xpsnr_frame_rate(const VideoInfo& info) {
    const double average = info.average_fps, nominal = info.nominal_fps;
    if (average <= 0 || nominal <= 0 || std::abs(1.0 - average / nominal) >= 0.09) {
        return std::nullopt;
    }
    return static_cast<int>(nominal);
}

// True if libvmaf-fast's XPSNR matches FFmpeg's filter (<= 12-bit, and even dimensions above 2048x1152
// where FFmpeg's filter over-reads odd dimensions).
bool xpsnr_in_app(int width, int height, int bit_depth) {
    if (bit_depth > 12 || (static_cast<long long>(width) * height > 2048LL * 1152 && is_odd_size(width, height))) {
        return false;
    }
    return cpu_scores_xpsnr();
}

// Best-effort check for whether both videos can be decoded in-process (including matching FFmpeg's scaling).
bool decoded_in_app(const VideoInfo& source, const VideoInfo& distorted, const std::optional<CropBox>& source_crop,
                    const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                    const std::string& scale_algorithm, const HardwareDecoding& decoding, const std::string& ffmpeg) {
    const std::optional<std::pair<std::string, std::string>> decoders =
        app_decoders(source, distorted, decoding);  // Same check as score_plan().
    if (!decoders || !decodes_codec(ascii_lower(source.codec_name), decoders->first) ||
        !decodes_codec(ascii_lower(distorted.codec_name), decoders->second) ||
        source.full_range() != distorted.full_range()) {  // Same check as require_same_range().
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

// Returns the resolved VMAF model= string (explicit choice, or resolution-based for Auto).
std::string run_vmaf_model(const VmafOptions& options, int width, int height) {
    return options.model_choice != auto_model_choice ? options.model : model_for_resolution(width, height);
}

// Builds a CPU-route GpuPlan to score CPU VMAF, PSNR, SSIM, XPSNR, and app-only metrics in-app
// instead of via FFmpeg filters, or nullopt to leave them to FFmpeg.
std::optional<GpuPlan> cpu_metrics_plan(const VmafOptions& options, std::pair<int, int> size,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        const HardwareDecoding& decoding,
                                        const std::optional<CropBox>& source_crop,
                                        const std::optional<CropBox>& distorted_crop,
                                        const RunEnvironment& environment) {
    if (!cpu_metrics_in_app()) {
        return std::nullopt;
    }
    const auto [width, height] = size;
    GpuModels models;  // VMAF models for CpuScorer.
    if (options.switches.on("vmaf")) {
        models.emplace_back("vmaf", run_vmaf_model(options, width, height));
    }
    if (options.switches.on("vmaf_neg")) {
        models.emplace_back("vmaf_neg", "version=vmaf_v0.6.1neg");
    }
    if (options.switches.on("vmaf_v1")) {
        models.emplace_back("vmaf_v1", options.model_v1);  // Resolved model path (resolve_run_models).
    }
    std::vector<std::string> metrics;
    for (const char* key : {"psnr", "ssim"}) {
        if (options.switches.on(key)) {
            metrics.emplace_back(key);
        }
    }
    bool app_only = false;  // True if any selected metric cannot be scored by FFmpeg filters.
    for (const MetricDefinition& metric : vml::metrics()) {  // Keeps plane metrics adjacent to their parent.
        if (scored_in_app(metric.key) && options.metric_enabled(metric.key)) {
            metrics.emplace_back(metric.key);
            app_only = true;
        }
    }
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, distorted.pix_fmt}));
    const std::optional<int> frame_rate = options.switches.on("xpsnr") ? xpsnr_frame_rate(distorted) : std::nullopt;
    // Do not defer XPSNR to FFmpeg when FFmpeg's filter would produce wrong scores.
    const bool ffmpeg_may_score = ffmpeg_scores_xpsnr(depth);
    if (frame_rate && xpsnr_in_app(width, height, depth)) {
        metrics.emplace_back("xpsnr");
    } else if (options.switches.on("xpsnr") && ffmpeg_may_score && !(decoding.source && decoding.distorted) &&
               !app_only && models.empty()) {
        // Avoid decoding a CPU-decoded video twice (once for in-app metrics, once for FFmpeg's xpsnr filter).
        // When no app-only or VMAF models are requested, a single FFmpeg run is faster and uses less CPU.
        return std::nullopt;
    }
    if (metrics.empty() && models.empty()) {
        return std::nullopt;
    }
    if (metrics == std::vector<std::string>{"xpsnr"} && ffmpeg_may_score &&
        !decoded_in_app(source, distorted, source_crop, distorted_crop, size, options.scale_algorithm, decoding,
                        environment.ffmpeg)) {
        // When XPSNR is the only metric and frames would be piped from FFmpeg, FFmpeg's own filter is cheaper.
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
    plan.cpu.threads = options.n_threads > 0 ? options.n_threads
                                             : automatic_cpu_threads(plan_keys(plan), environment.cores,
                                                                     environment.physical_cores);
    plan.cpu.frame_rate = frame_rate.value_or(0);
    plan.cpu.ssim_step = options.ssim_step;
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

// Executes a single isolated child pass; sets `vvdec_used` if the child opened vvdec-vulkan.
ParsedScores run_plan_child(std::string_view task, const RunFrames& run, const VmafOptions& options,
                            const GpuPlan& plan, const ProgressCallback& on_progress, const StatusCallback& on_status,
                            bool& vvdec_used) {
    nlohmann::json request =
        pair_json(run.environment, run.source, run.distorted, options, {run.source_crop, run.distorted_crop});
    request["plan"] = plan_json(plan);
    request["total_frames"] = run.total_frames;
    request["decoding"] = decoding_json(run.decoding);
    add_pair_facts(request, run.environment.ffprobe, run.source, run.distorted);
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
            if (plan.structural) {
                run.structural->output = perceptual_output_from(result.at("structural"), folder);
            }
        },
        // Classify GPU usage for child cancellation handling (full pass vs GPU decode only vs CPU).
        task == "gpu-run" || plan.cpu.gpu || plan.hdr.gpu || plan.vship ||
                (plan.structural && plan.structural->on_gpu)
            ? ChildGpu::pass
        : decodes_on_gpu(run.decoding, run.source, run.distorted,
                         vvdec_wanted(options.gpu_decode, options.vvc_on_gpu))
            ? ChildGpu::decoder
            : ChildGpu::none);
    return scores;
}

// Runs `plan` in an isolated child process (`task`: "gpu-run" or "cpu-metrics") so driver crashes do not kill
// the parent. Retries once without Vulkan decoders if a Vulkan decoder fails or crashes.
ParsedScores score_plan_apart(std::string_view task, const RunFrames& run, const VmafOptions& options,
                              const GpuPlan& plan, const ProgressCallback& on_progress,
                              const StatusCallback& on_status) {
    return again_without_vulkan_decoders(
        [&](bool& vvdec_used) {
            return run_plan_child(task, run, options, plan, on_progress, on_status, vvdec_used);
        },
        run.decoding, on_status);
}

// Returns true if the failed GPU pass should retry alone on the GPU (because other GPU tasks ran alongside it);
// otherwise logs and reports that `failed` metrics are falling back to the CPU.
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

// Runs `plan` (in an isolated child if configured) and retries extra GPU metrics or HDR VMAF
// alone on the GPU, then on the CPU, if they fail or crash in a "cpu-metrics" child.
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
                plan.cpu.gpu.reset();  // Also moves VMAF YUV U/V to CPU (CpuScorer uses cpu.gpu for vmaf_on_vulkan).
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

// Scores CPU-route metrics (and HDR VMAF) via score_plan_or_again(), isolating Vship/structural
// piggyback failures so the primary pass retries cleanly without them if needed.
ParsedScores score_cpu_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                            const ProgressCallback& on_progress, const StatusCallback& on_status) {
    GpuPlan alone = plan;
    alone.vship.reset();
    alone.structural.reset();
    const bool has_vship = plan.vship && run.vship != nullptr && !run.vship->refused();
    const bool has_structural = plan.structural && run.structural != nullptr && !run.structural->refused();
    if (!has_vship && !has_structural) {
        return score_plan_or_again("cpu-metrics", run, options, alone, on_progress, on_status);
    }
    GpuPlan active = plan;
    if (!has_vship) {
        active.vship.reset();
    }
    if (!has_structural) {
        active.structural.reset();
    }
    try {
        return score_plan_or_again("cpu-metrics", run, options, active, on_progress, on_status);
    } catch (const std::exception& error) {
        const bool memory = dynamic_cast<const MemoryShort*>(&error) != nullptr;
        if (run.cancel.cancelled() || (ends_the_run(error) && !memory)) {
            throw;
        }
        std::vector<std::string> side_keys;
        if (active.vship) {
            side_keys.insert(side_keys.end(), active.vship->keys.begin(), active.vship->keys.end());
        }
        if (active.structural) {
            side_keys.insert(side_keys.end(), active.structural->keys.begin(), active.structural->keys.end());
        }
        const std::string failed = metric_names(plan) + " with " + metric_labels(side_keys, " and ") +
                                   " beside it failed (" + std::string(without_full_stop(error.what())) + ")";
        logger.warning(failed + "; the pass is made again without " + metric_labels(side_keys, " and "));
        if (active.vship) {
            run.vship->refuse(failed);
        }
        if (active.structural) {
            run.structural->refuse(failed);
        }
        if (on_status) {
            on_status({.text = failed + "; calculating again without it\xE2\x80\xA6",
                       .restart = memory ? Restart::low_memory : Restart::gpu_error});
        }
    }
    return score_plan_or_again("cpu-metrics", run, options, alone, on_progress, on_status);
}

void VshipWish::refuse(const std::string& why) {
    output = {};
    for (const std::string& key : keys) {
        set_failure(output.failures, key, why);
    }
}

void StructuralWish::refuse(const std::string& why) {
    output = {};
    for (const std::string& key : keys) {
        set_failure(output.failures, key, why);
    }
}

}  // namespace run_parts

namespace {

// Logs the GPU pass configuration and executes it via score_plan_or_again().
ParsedScores score_gpu_pass(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                            const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::string models;
    for (const auto& [key, model] : plan.models) {
        models += (models.empty() ? "" : ", ") + model;
    }
    std::string beside;
    if (!plan.beside.empty()) {
        // Separate metrics that may run on GPU from those running on CPU for the log line.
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

// Runs score_gpu_pass(), retrying without co-scheduled Vship/structural metrics if the combined
// pass fails so VMAF keeps the GPU and piggybacked metrics run in their own pass.
ParsedScores score_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                          const ProgressCallback& on_progress, const StatusCallback& on_status) {
    GpuPlan alone = plan;
    alone.vship.reset();
    alone.structural.reset();
    const bool has_vship = plan.vship && run.vship != nullptr && !run.vship->refused();
    const bool has_structural = plan.structural && run.structural != nullptr && !run.structural->refused();
    if (!has_vship && !has_structural) {
        return score_gpu_pass(run, options, alone, on_progress, on_status);
    }
    GpuPlan active = plan;
    if (!has_vship) {
        active.vship.reset();
    }
    if (!has_structural) {
        active.structural.reset();
    }
    try {
        return score_gpu_pass(run, options, active, on_progress, on_status);
    } catch (const std::exception& error) {
        const bool memory = dynamic_cast<const MemoryShort*>(&error) != nullptr;
        if (run.cancel.cancelled() || (ends_the_run(error) && !memory)) {
            throw;
        }
        std::vector<std::string> side_keys;
        if (active.vship) {
            side_keys.insert(side_keys.end(), active.vship->keys.begin(), active.vship->keys.end());
        }
        if (active.structural) {
            side_keys.insert(side_keys.end(), active.structural->keys.begin(), active.structural->keys.end());
        }
        const std::string failed = "VMAF with " + metric_labels(side_keys, " and ") + " beside it failed (" +
                                   std::string(without_full_stop(error.what())) + ")";
        logger.warning(failed + "; the pass is made again without " + metric_labels(side_keys, " and "));
        if (active.vship) {
            run.vship->refuse(failed);
        }
        if (active.structural) {
            run.structural->refuse(failed);
        }
        if (on_status) {
            on_status({.text = failed + "; calculating VMAF again without it\xE2\x80\xA6",
                       .restart = memory ? Restart::low_memory : Restart::gpu_error});
        }
    }
    return score_gpu_pass(run, options, alone, on_progress, on_status);
}

// Runs score_on_gpu(), retrying alone on the GPU if it failed while sharing the GPU, or returning nullopt
// to fall back to CPU VMAF.
std::optional<ParsedScores> run_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                       const ProgressCallback& on_progress, const StatusCallback& on_status) {
    try {
        return score_on_gpu(run, options, plan, on_progress, on_status);
    } catch (const std::exception& error) {
        if (ends_the_run(error)) {
            throw;
        }
        if (retry_alone_on_gpu(run.cancel, plan_keys(plan), on_status)) {
            // Retry alone on GPU before falling back to CPU, whose scores may differ slightly.
            logger.warning(std::string("VMAF on the GPU failed beside other GPU tasks; running it again alone: ") +
                           error.what());
            return run_on_gpu(run, options, plan, on_progress, on_status);
        }
        logger.error(std::string("VMAF on the GPU failed; calculating it on the CPU: ") + error.what());
        forget_gpu_checks();  // Invalidate cached GPU probe so the next run re-verifies.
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

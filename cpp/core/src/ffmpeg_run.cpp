#include "vml/ffmpeg_run.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <set>
#include <span>
#include <sstream>

#include "ffmpeg_run_parts.h"
#include "vml/app_log.h"
#include "vml/chroma_vmaf.h"
#include "vml/crop_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/isolated.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_json.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

using namespace run_parts;

const app_log::Logger logger("vml.vmaf_runner");

// When a model= value names a custom file, copies it next to the log under a
// name of its own: FFmpeg's filter graph would take a bracket or comma of the
// user's name for its syntax, and a bundled VMAF v1 model of the same name is
// copied there too (see libvmaf_options).
std::string model_for_run_folder(const std::string& model, const std::filesystem::path& folder) {
    const std::optional<std::string_view> named = model_file_of(model);
    if (!named) {
        return model;
    }
    constexpr std::string_view name = "custom_vmaf_model.json";
    std::filesystem::copy_file(platform::path_from_text(*named), folder / name,
                               std::filesystem::copy_options::overwrite_existing);
    return model_option_for_file(name);
}

// The FFmpeg command of a run for a decode plan, the run's model= value (by
// its bare file name for a file), XPSNR's stats file name, if any, and the
// run's feeds of its videos' pictures.
using CommandBuilder =
    std::function<std::vector<std::string>(const HardwareDecoding& plan, const std::string& run_model,
                                           const std::optional<std::string>& xpsnr_log_name, const PairFeeds& feeds)>;

}  // namespace

namespace run_parts {

// A folder of its own for one run's logs, deleted with it.
TempFolder run_folder(std::string_view prefix) {
    return TempFolder::make<VmafRunError>(prefix, "A folder for the run's logs could not be made.");
}

// The decode plans to try in turn until one runs: the test video, the
// unknown one, loses GPU decoding first.
std::vector<HardwareDecoding> fallback_ladder(const HardwareDecoding& plan) {
    std::vector<HardwareDecoding> ladder{plan};
    if (plan.source && plan.distorted) {
        ladder.push_back(HardwareDecoding{plan.source, std::nullopt});
        ladder.push_back(HardwareDecoding{std::nullopt, plan.distorted});
    }
    if (plan.uses_gpu()) {
        ladder.push_back(HardwareDecoding{});
    }
    return ladder;
}

// The last `count` lines of `text`.
std::string last_lines(const std::string& text, std::size_t count) {
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    const std::size_t first = lines.size() > count ? lines.size() - count : 0;
    return join(std::vector<std::string>(lines.begin() + static_cast<std::ptrdiff_t>(first), lines.end()), "\n");
}

// Says that an FFmpeg of a pair ended because a write into the app's pipe
// failed (refused_frame_write), and that its attempt is made again. The
// pair's first command decodes the test video (build_stream_commands).
void report_refused_write(const FfmpegOutcome& outcome, const HardwareDecoding& plan,
                          const StatusCallback& on_status) {
    const std::string side = outcome.command == 0 ? "test video" : "reference";
    logger.warning("FFmpeg ended partway through a " + side + " frame: a write into the app's pipe failed (GPU "
                   "decode: " + plan.describe() + "); decoding the same way again. Last output:\n" +
                   last_lines(outcome.errors, 8));
    if (on_status) {
        // Worded as Vship's retry (remade_vship_pass), which the window translates.
        on_status({"Reading the videos failed (FFmpeg ended partway through a " + side +
                   " frame); trying again\xE2\x80\xA6"});
    }
}

// An FFmpeg that failed, in the log: its exit code, the decode plan, whether
// another plan is tried, and the end of its error output.
void log_failed_attempt(const FfmpegOutcome& outcome, const HardwareDecoding& plan, bool retrying) {
    logger.warning("FFmpeg exited with code " + platform::exit_code_text(outcome.exit_code) + " (GPU decode: " +
                   plan.describe() + ")" + (retrying ? "; retrying" : "") + ". Last output:\n" +
                   last_lines(outcome.errors, 25));
}

// The inputs of a run's two videos: a fed video's pictures (grain_feed.h),
// the other's file.
InputOptions run_inputs(const PairFeeds& feeds, const VideoInfo& source, const VideoInfo& distorted,
                        const RangeSeeks& seeks) {
    InputOptions inputs;
    if (const PictureFeed* fed = feeds.distorted()) {
        inputs.distorted_fed = fed->input_arguments();
    } else {
        inputs.distorted = with_seek(distorted.decode_options(), seeks.distorted);
    }
    if (const PictureFeed* fed = feeds.source()) {
        inputs.source_fed = fed->input_arguments();
    } else {
        inputs.source = with_seek(source.decode_options(), seeks.source);
    }
    return inputs;
}

// `options` with the places FFmpeg starts reading the two videos of their range.
VmafOptions reading_near_range(const VmafOptions& options, const RunEnvironment& environment, const VideoInfo& source,
                               const VideoInfo& distorted, const CancelToken& cancel) {
    const FrameRange range = run_range(options, source);
    VmafOptions seeking = options;
    seeking.range_seeks.source = ffmpeg_range_seek(source, source_frames(range).decode_start, environment.ffmpeg,
                                                   environment.ffprobe, cancel);
    seeking.range_seeks.distorted = ffmpeg_range_seek(distorted, test_frames(range).decode_start, environment.ffmpeg,
                                                      environment.ffprobe, cancel);
    return seeking;
}

// Whether FFmpeg's xpsnr filter scores pictures of `bit_depth` rightly. It
// reads a test picture of more than 8 bits from its frame with the rows the
// picture's width apart (vf_xpsnr.c, FFmpeg 9.0 and its master in November
// 2026: s_rec = plane_width) instead of the frame's linesize, so wherever
// FFmpeg pads the rows (a crop narrower than the decoded picture, a picture
// whose width is not a multiple of its alignment) the score is garbage: a
// 10-bit 3348x1608 crop against itself gives 16.8 dB, not infinity. Pictures
// of 8 bits it first copies into rows of their own width.
bool ffmpeg_scores_xpsnr(int bit_depth) { return bit_depth <= 8; }

const char* const xpsnr_refusal =
    "XPSNR of videos of more than 8 bits is calculated by VideoMetricsLab alone, which cannot calculate it for "
    "this comparison (FFmpeg's xpsnr filter reads such pictures wrongly at some widths)";

// The metrics of `options` that FFmpeg's filters cannot score for a
// comparison at `bit_depth`, each with why: the app's own (scored_in_app), and XPSNR
// where FFmpeg would score it wrongly (ffmpeg_scores_xpsnr). The app scores
// them, or nobody does.
std::map<std::string, std::string> app_only_metrics(const VmafOptions& options, int bit_depth) {
    std::map<std::string, std::string> refused;
    if (options.compute_xpsnr && !ffmpeg_scores_xpsnr(bit_depth)) {
        refused["xpsnr"] = xpsnr_refusal;
    }
    for (const MetricDefinition& metric : metrics()) {
        const std::string_view key = metric.key;
        if (scored_in_app(key) && options.metric_enabled(key)) {
            const bool yuv = scored_by(key) == "psnr_yuv" || scored_by(key) == "psnr_yuv_mse" ||
                             scored_by(key) == "ssim_yuv";
            refused[std::string(key)] =
                std::string(metric_definition(key).label) +
                " is calculated by VideoMetricsLab alone, which cannot calculate it for this comparison (" +
                (yuv ? "the 6:1:1 metrics are its own: FFmpeg's filters have no SSIM of the chroma planes)"
                     : "it is scored by its own libvmaf, not by FFmpeg's filters)");
        }
    }
    return refused;
}

// `options` without the metrics of `keys` (a map's).
VmafOptions without_metrics(const VmafOptions& options, const std::map<std::string, std::string>& keys) {
    VmafOptions others = options;
    for (const auto& [key, reason] : keys) {
        others.set_metric_enabled(key, false);
    }
    return others;
}

// `run`'s scores of `options`, the FFmpeg run of a comparison at `bit_depth`,
// without the metrics FFmpeg cannot score (app_only_metrics): the run's
// others, those failed in them. Throws AppOnlyUnavailable where they are all
// it scores.
ParsedScores without_app_only(const VmafOptions& options, int bit_depth,
                              const std::function<ParsedScores(const VmafOptions&)>& run) {
    const std::map<std::string, std::string> refused = app_only_metrics(options, bit_depth);
    if (refused.empty()) {
        return run(options);
    }
    const VmafOptions others = without_metrics(options, refused);
    if (others.requested_metrics().empty()) {
        throw AppOnlyUnavailable(refused);
    }
    ParsedScores scores = run(others);
    scores.failed.insert(refused.begin(), refused.end());
    return scores;
}

// Runs the FFmpeg command `build_command` makes to its end and parses its
// logs, falling back to other decode plans when hardware decoding fails.
// The logs are kept in a folder named from `folder_prefix`. Each FFmpeg gets
// the pictures of those of `source` and `distorted` (either may be nothing)
// the app feeds it (grain_feed.h).
ParsedScores execute_run(const CommandBuilder& build_command, const VmafOptions& options, const std::string& model,
                         double fps, long long total_frames, const HardwareDecoding& decoding,
                         const std::string& folder_prefix, const ProgressCallback& on_progress,
                         const StatusCallback& on_status, const CancelToken& cancel,
                         const RunEnvironment& environment, const VideoInfo* source, const VideoInfo* distorted) {
    if (options.requested_metrics().empty()) {
        throw VmafRunError("Select at least one metric to calculate.");
    }
    const TempFolder folder = run_folder(folder_prefix);
    const std::filesystem::path log_path = folder.path() / "vmaf_log.json";
    const std::optional<std::filesystem::path> xpsnr_log_path =
        options.compute_xpsnr ? std::optional(folder.path() / "xpsnr_log.txt") : std::nullopt;
    const std::string run_model = model_for_run_folder(options.compute_vmaf ? model : "", folder.path());
    if (const std::optional<std::filesystem::path> v1_file = v1_model_file(options)) {
        std::filesystem::copy_file(*v1_file, folder.path() / v1_file->filename(),
                                   std::filesystem::copy_options::overwrite_existing);
    }
    const std::optional<std::string> xpsnr_log_name =
        xpsnr_log_path ? std::optional(platform::path_text(xpsnr_log_path->filename())) : std::nullopt;

    FfmpegOutcome outcome;
    const std::vector<HardwareDecoding> ladder = fallback_ladder(decoding);
    // A failed attempt can leave a partial log, which would be read as the
    // retry's.
    const auto remove_logs = [&] {
        std::error_code ignored;
        std::filesystem::remove(log_path, ignored);
        if (xpsnr_log_path) {
            std::filesystem::remove(*xpsnr_log_path, ignored);
        }
    };
    bool same_again = false;  // this attempt is the last one's plan again
    for (std::size_t attempt = 0; attempt < ladder.size(); ++attempt) {
        // Before the FFmpeg, which it outlives.
        PairFeeds feeds(source, distorted, environment.ffmpeg, environment.ffprobe, cancel,
                        vvdec_wanted(options.gpu_decode, options.vvc_on_gpu), on_status);
        const HardwareDecoding plan = feeds.decoding(ladder[attempt]);
        if (on_status && !same_again) {
            on_status(attempt == 0 ? decoding_status("Running FFmpeg", plan, StatusKind::starting)
                                   : decoding_status("GPU decode failed, retrying", plan));
        }
        same_again = false;
        const std::vector<std::string> command = build_command(plan, run_model, xpsnr_log_name, feeds);
        logger.info("FFmpeg: " + python_list2cmdline(command));
        try {
            outcome = run_ffmpeg(command, total_frames, on_progress, cancel, folder.path());
        } catch (const platform::ProcessError& error) {
            throw VmafRunError(std::string("FFmpeg could not be started: ") + error.what());
        }
        try {
            feeds.finish();
        } catch (const VvdecFeedFailed& error) {
            // vvdec-vulkan is off now (it cannot fail twice): the same attempt again, VVC decoded by VVdeC
            report_vvdec_feed_failed(error, on_status);
            remove_logs();
            same_again = true;
            --attempt;
            continue;
        }
        if (outcome.exit_code == 0) {
            break;
        }
        log_failed_attempt(outcome, plan, attempt + 1 < ladder.size());
        remove_logs();
    }
    if (outcome.exit_code != 0) {
        throw VmafRunError("FFmpeg exited with code " + platform::exit_code_text(outcome.exit_code),
                           last_lines(outcome.errors, 25));
    }

    ParsedScores scores;
    if (!uses_vmaf_model(options) && options.extra_features.empty()) {
        // XPSNR alone, from its stats file.
        for (const auto& [frame, value] : parse_xpsnr_log(*xpsnr_log_path)) {
            scores.frame.push_back(frame);
            scores.metrics["xpsnr"].push_back(static_cast<float>(value));
        }
        scores.time = times_of(scores.frame, fps);
        if (!scores.frame.empty()) {
            scores.order.emplace_back("xpsnr");
        } else {
            scores.metrics.clear();
        }
    } else {
        std::error_code error;
        if (!std::filesystem::exists(log_path, error)) {
            std::string tail = outcome.errors.size() > 2000 ? outcome.errors.substr(outcome.errors.size() - 2000)
                                                            : outcome.errors;
            throw VmafRunError("FFmpeg finished but no metric log was produced.", tail);
        }
        scores = parse_log(log_path, fps, xpsnr_log_path);
    }
    if (source != nullptr) {
        keep_range(scores, run_range(options, *source), fps);
    }
    std::vector<std::string> missing;
    for (const std::string& key : options.requested_metrics()) {
        if (!scores.has(key)) {
            missing.push_back(key);
        }
    }
    if (scores.frame.empty() || !missing.empty()) {
        throw VmafRunError("No scores for requested metrics: " +
                           join(missing.empty() ? options.requested_metrics() : missing, ", "));
    }
    return scores;
}

// execute_run for a comparison of two videos (build_filtergraph and
// build_ffmpeg_command), without the metrics FFmpeg cannot score
// (without_app_only). Watched for the PC's memory (score_watched): FFmpeg's
// libvmaf on the CPU is the biggest pass of a CPU run. Its GPU memory
// (libvmaf's CUDA code in FFmpeg) is another process's, not watched.
ParsedScores execute_run(const RunFrames& run, const VmafOptions& options, const std::string& model,
                         const ProgressCallback& on_progress, const StatusCallback& on_status) {
    const VideoInfo& source = run.source;
    const VideoInfo& distorted = run.distorted;
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, distorted.pix_fmt}));
    return without_app_only(options, depth, [&](const VmafOptions& scored) {
        return score_watched(
            run, scored.requested_metrics(), nullptr, on_progress,
            [&](const RunFrames& watched, const ProgressCallback& progress) {
                const VmafOptions seeking =
                    reading_near_range(scored, watched.environment, source, distorted, watched.cancel);
                const auto build_command = [&](const HardwareDecoding& plan, const std::string& run_model,
                                               const std::optional<std::string>& xpsnr_log_name,
                                               const PairFeeds& feeds) {
                    const std::string graph =
                        build_filtergraph(source, distorted, seeking, run.source_crop, run.distorted_crop, plan,
                                          "vmaf_log.json", run_model, xpsnr_log_name, run.environment.cores);
                    return build_ffmpeg_command(run.environment.ffmpeg, distorted.path, source.path, graph, plan,
                                                run_inputs(feeds, source, distorted, seeking.range_seeks));
                };
                return execute_run(build_command, scored, model, distorted.fps, run.total_frames, run.decoding,
                                   "vmaf_run_", progress, on_status, watched.cancel, run.environment, &source,
                                   &distorted);
            });
    });
}

}  // namespace run_parts

namespace {

// The VMAF model a run uses, from the size its frames are compared at, which
// is known only once black bars are: Auto's model comes from it, while an
// explicit or custom choice is the user's. VMAF v1's and HDR VMAF's models
// are resolved into `options` the same way.
std::string resolve_run_models(VmafOptions& options, int width, int height) {
    if (options.compute_vmaf_v1) {
        options.model_v1 = resolve_v1_model(options, width, height);
    }
    if (options.compute_vmaf_hdr) {
        options.model_hdr = resolve_hdr_model(options, width, height);
    }
    if (!options.compute_vmaf) {
        return {};
    }
    return run_vmaf_model(options, width, height);
}

}  // namespace

bool cpu_metrics_in_app() {
    std::error_code ignored;
    return ascii_lower(platform::environment_variable(cpu_metrics_variable).value_or("")) != "ffmpeg" &&
           std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), ignored);
}

bool is_cpu_metric(std::string_view key) {
    return key == "psnr" || key == "ssim" || key == "xpsnr" || scored_in_app(key);
}

bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample) {
    return keys == std::vector<std::string>{"xpsnr"} && n_subsample > 1;
}

namespace run_parts {

// Whether a GPU pass's pictures reach the CPU's scorer as they would in the
// CPU metrics' own run, so that it may score them beside its own. Both videos
// decoded in this process (a video whose size changes is FFmpeg's, in either
// pass): the software decoder's and Intel's pictures, which are never handed
// over (can_hand_over: nvf_download writes them out in both passes), NVIDIA's,
// which always are, and AMD's, which are not with these metrics beside
// (pass_may_hand_over): AMF's download in both. (Beside VMAF YUV's U and V
// or HDR VMAF alone, AMD's are handed over, pass_may_hand_over_beside: those
// take Windows' decoder's pictures on the GPU.) Or FFmpeg decoding them, by a
// decoder with no library of the app's: both passes read the same pipes.
bool pass_feeds_cpu_metrics(const VideoInfo& source, const VideoInfo& distorted, const HardwareDecoding& decoding) {
    const auto ffmpeg_decodes = [](const std::optional<std::string>& hwaccel) {
        const GpuDecoder* decoder = hwaccel ? decoder_of_hwaccel(*hwaccel) : nullptr;
        return decoder && decoder->library.empty();
    };
    if (ffmpeg_decodes(decoding.source) || ffmpeg_decodes(decoding.distorted)) {
        return true;
    }
    return !source.scaled_to && !distorted.scaled_to && !app_decoding_refused(source.path, distorted.path) &&
           decoders_here(decoding).has_value();
}

}  // namespace run_parts

bool shares_decode(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                   const DecodingCapabilities& capabilities) {
    if (!cpu_metrics_in_app()) {
        return false;
    }
    if (!options.gpu_decode) {
        return true;
    }
    for (const VideoInfo* video : {&source, &test}) {
        if (decoded_by_the_app(*video)) {
            return true;
        }
    }
    const HardwareDecoding decoding = plan_hardware_decoding(capabilities, options.gpu_vendor, source, test);
    return !decoding.source || !decoding.distorted || pass_feeds_cpu_metrics(source, test, decoding);
}

namespace {

// Whether scoring `plan` opens the Vulkan engine: VMAF on it, VMAF v1 (Vulkan's on every GPU), HDR VMAF's features
// on the GPU, or CIEDE2000, CAMBI, MS-SSIM or VMAF YUV's U and V on it (extra_gpu, set only
// for those).
bool plan_opens_vulkan(const GpuPlan& plan) {
    const std::vector<std::string> keys = plan_keys(plan);
    return plan.backend == PlanRoute::vulkan || plan.extra_gpu || plan.hdr_gpu ||
           std::find(keys.begin(), keys.end(), "vmaf_v1") != keys.end();
}

}  // namespace

nlohmann::json scoring_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    const GpuPlan plan = plan_from(request.at("plan"));
    const nlohmann::json& decoders = request.at("decoding");
    const HardwareDecoding decoding{hwaccel_from(decoders.at("source")), hwaccel_from(decoders.at("distorted"))};
    // VideoToolbox's set-up on a thread of its own, where its decoder decodes a video here.
    const std::future<void> apple_warmup = warm_apple_decoder(decoding);
    // The GPU's Vulkan driver loaded on a thread of its own while the decoders start, where the plan opens the
    // engine: its first instance in a process took 194 ms (RTX 5090, driver 617.24), every later one 15-20 ms, and
    // each pass is a process of its own. The engine makes its one instance once, whichever thread asks first. The
    // future waits for the thread as it goes (std::jthread is not in the macOS CI's library).
    std::future<void> vulkan_warmup;
    if (plan_opens_vulkan(plan)) {
        vulkan_warmup = std::async(std::launch::async, [] {
            try {
                static_cast<void>(vulkan_devices());
            } catch (const std::exception&) {
                // The pass's own first use reports it.
            }
        });
    }
    RunEnvironment environment;
    environment.ffmpeg = request.at("ffmpeg").get<std::string>();
    environment.ffprobe = request.at("ffprobe").get<std::string>();
    const VideoInfo source = video_from(request.at("source"));
    const VideoInfo distorted = video_from(request.at("distorted"));
    const std::optional<CropBox> source_crop = crop_from(request.at("source_crop"));
    const std::optional<CropBox> distorted_crop = crop_from(request.at("distorted_crop"));
    const CancelToken cancel;  // the parent cancels by ending this process
    // The plan was made in the parent, with the metrics that follow VMAF's place already placed.
    const RunFrames run{environment,   source,      distorted,      source_crop,
                        distorted_crop, plan.width, plan.height,    plan.bit_depth,
                        request.at("total_frames").get<long long>(), decoding, cancel, std::nullopt};
    const ParsedScores scores = score_plan(
        run, options_from(request.at("options")), plan,
        [](long long done, long long whole, double fps) {
            send_isolated_message({{"progress", {done, whole, fps}}});
        },
        [](const RunStatus& status) { send_isolated_message({{"status", status_json(status)}}); });
    std::ofstream file(folder / scores_file, std::ios::binary);
    file.write(reinterpret_cast<const char*>(scores.frame.data()),
               static_cast<std::streamsize>(scores.frame.size() * sizeof(int)));
    for (const std::string& key : scores.order) {
        const std::vector<float>& values = scores.metrics.at(key);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
    std::vector<std::string> exact;
    for (const auto& [key, values] : scores.exact) {
        if (std::find(scores.order.begin(), scores.order.end(), key) != scores.order.end() &&
            values.size() == scores.frame.size()) {
            file.write(reinterpret_cast<const char*>(values.data()),
                       static_cast<std::streamsize>(values.size() * sizeof(double)));
            exact.push_back(key);
        }
    }
    if (!file) {
        throw std::runtime_error("The scores could not be written.");
    }
    return {{"frames", scores.frame.size()},
            {"order", scores.order},
            {"features_on_gpu", scores.features_on_gpu},
            {"exact", exact}};
}

bool follows_vulkan_engine(std::string_view key) {
    return engine_takes_cpu_metric(key) || key == "vmaf_yuv" || key == vmaf_u_key || key == vmaf_v_key ||
           key == "vmaf_hdr";
}

EnginePlace engine_place(const CancelToken& cancel) {
    const GpuVmafBackend backend = gpu_vmaf_backend(cancel);
    if (backend.backend != GpuApi::vulkan) {
        return {};
    }
    return {true, backend.device.value_or(-1)};
}

namespace {

// The crops of a run as its black-bar handling asks (crops_for), each video
// decoded the way the run will (`decoding`).
std::pair<std::optional<CropBox>, std::optional<CropBox>> run_crops(const RunEnvironment& environment,
                                                                    const VideoInfo& source, const VideoInfo& distorted,
                                                                    const VmafOptions& options,
                                                                    const HardwareDecoding& decoding,
                                                                    const StatusCallback& on_status,
                                                                    const CancelToken& cancel) {
    if (options.crop_mode == CropMode::none) {
        return {};
    }
    // Said, with its progress, or the run line would keep the step before:
    // a long video's detection takes a while.
    std::optional<DetectionStatus> detecting;
    if (detects_black_bars(options.crop_mode)) {
        const bool source_only = options.crop_mode == CropMode::source_only;
        detecting.emplace(on_status,
                          source_only ? "Detecting black bars in source..."
                                      : "Detecting black bars in source and distorted...",
                          source_only ? std::vector{source.path} : std::vector{source.path, distorted.path});
    }
    try {
        return crops_for(options.crop_choice(), environment.ffmpeg, source, distorted, cancel, decoding.source,
                         decoding.distorted, options.scale_algorithm);
    } catch (const CropEntryError& error) {
        throw VmafRunError(error.what());
    }
}

}  // namespace

namespace run_parts {

// The VMAF models the GPU scores (`model` VMAF's, at `depth` bits and
// `width` x `height`). VMAF is scored on the GPU only when VMAF, NEG and
// VMAF v1 are all `options` ask for: the command line puts them in a run of
// their own, apart from FFmpeg's other metrics, and a run that scores both
// asks for its GPU's part alone (score_gpu_and_cpu). None when one is
// calculated on the CPU: FFmpeg's libvmaf calculates them all together. A
// check of the GPU not made yet runs under the run's `cancel`.
GpuModels models_on_gpu(const VmafOptions& options, const std::string& model, int depth, int width, int height,
                        const CancelToken& cancel) {
    const std::vector<std::string> requested = options.requested_metrics();
    if (!std::all_of(requested.begin(), requested.end(),
                     [](const std::string& key) { return is_vmaf_model_key(key); })) {
        return {};
    }
    GpuModels gpu = scores_on_gpu(options.compute_vmaf, options.compute_vmaf_neg, model, options.vmaf_on_gpu, depth,
                                  std::pair(width, height), cancel, options.compute_vmaf_v1, options.model_v1);
    if (gpu.size() != requested.size()) {
        gpu.clear();
    }
    return gpu;
}

}  // namespace run_parts

namespace {

// Where a run's `key` scores come from: FFmpeg (`ffmpeg_version`, `ffmpeg_build`), with
// `model` VMAF's model; or the bundled libvmaf, where it calculated them, on
// the CPU (`cpu_keys`) or the GPU (`gpu_keys`, with `gpu_backend`).
MetricProvenance run_provenance(const std::string& key, const std::string& model, const VmafOptions& options,
                                const std::string& ffmpeg_version, const std::string& ffmpeg_build,
                                const std::set<std::string, std::less<>>& cpu_keys,
                                const std::set<std::string, std::less<>>& gpu_keys, PlanRoute gpu_backend) {
    // Each parameter's JSON text, as every provenance keeps them
    // (results.h): the saved scores write them out as JSON.
    std::map<std::string, std::string> parameters;
    if (key == "vmaf_neg") {
        parameters["model"] = nlohmann::json("version=vmaf_v0.6.1neg").dump();
    } else if (uses_vmaf_model(key)) {
        parameters["model"] = nlohmann::json(model).dump();
    } else if (key == "vmaf_v1") {
        parameters["model"] = nlohmann::json(options.model_v1).dump();
    } else if (key == "vmaf_hdr") {
        parameters["model"] = nlohmann::json(options.model_hdr).dump();
    }
    MetricProvenance provenance = current_ffmpeg_provenance(key, ffmpeg_version, std::move(parameters), ffmpeg_build);
    if (cpu_keys.contains(key) || gpu_keys.contains(key)) {
        provenance.implementation_build.clear();  // the bundled libvmaf's, not FFmpeg's
    }
    if (cpu_keys.contains(key)) {
        // FFmpeg's libvmaf's scores and request, calculated by the
        // bundled build's own extractors.
        provenance.implementation = "libvmaf";
        provenance.implementation_version = cpu_library_build();
    }
    if (gpu_keys.contains(key)) {
        // The same request as FFmpeg's libvmaf (the scores agree to
        // within 4e-5), made on the GPU by the bundled build: by its
        // CUDA code or the Vulkan port of it, and VMAF v1 with Vulkan on
        // every GPU, as HDR VMAF's features (its pictures converted by libvmaf on the CPU), CIEDE2000,
        // CAMBI and MS-SSIM (VMAF v1's engine without VMAF's features); VMAF YUV's U and V
        // on VMAF's Vulkan engine, beside VMAF there (ChromaVmaf). v1_library_build names VMAF v1's features
        // (ADM3, motion3, CAMBI, SpEED), so the engine's CPU metrics get the plain Vulkan build.
        const bool v1_engine = key == "vmaf_v1" || key == "vmaf_hdr";
        const bool engine_metric = engine_takes_cpu_metric(key);
        const bool chroma_vmaf = key == "vmaf_yuv_u" || key == "vmaf_yuv_v";
        const PlanRoute backend = v1_engine || engine_metric || chroma_vmaf ? PlanRoute::vulkan : gpu_backend;
        provenance.implementation = "libvmaf/" + std::string(plan_route_text(backend));
        provenance.compute_backend = "gpu";
        provenance.implementation_version = v1_engine                      ? v1_library_build()
                                            : backend == PlanRoute::vulkan ? vulkan_library_build()
                                                                           : cuda_library_build();
    }
    return provenance;
}

// score_pair's run, as its reading of the videos is set.
ComparisonResult score_pair_once(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                                 VmafOptions options, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop, const HardwareDecoding& decoding,
                                 const ProgressCallback& on_progress, const StatusCallback& on_status,
                                 const CancelToken& cancel,
                                 const std::optional<std::filesystem::path>& result_distorted_path,
                                 const std::optional<EnginePlace>& engine) {
    if (options.compute_vmaf_yuv || options.compute_vmaf_yuv_y) {
        // Made from VMAF and its U and V by the video's job (JobRun::merged), which asks for those instead.
        throw std::invalid_argument("VMAF YUV and its Y are not scored by a run: they are made from VMAF and "
                                    "its U and V");
    }
    const auto [width, height] = analysis_dimensions(source, distorted, options, source_crop, distorted_crop);
    const std::string model = resolve_run_models(options, width, height);
    // The range's frames counted at the source's rate, as the run cuts them (run_range).
    const long long total_frames = estimate_total_frames(source, options, &distorted);
    const long long decoded_frames = estimate_decoded_frames(source, options, &distorted);
    const FrameRange range = run_range(options, source);
    const long long first_frame = range.start;

    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, distorted.pix_fmt}));
    const RunFrames run{environment, source,         distorted, source_crop, distorted_crop, width,
                        height,      depth,          decoded_frames, decoding, cancel,         engine};
    std::optional<RunScores> scores = score_fitting(run, options, model, on_progress, on_status);
    for (const ParsedScores& part : scores->parts) {
        if (part.order.empty() && !part.failed.empty()) {
            continue;  // a part whose only metric failed: the others stand
        }
        const long long compared = part.frame.empty() ? 0 : static_cast<long long>(part.frame.back()) + 1 - first_frame;
        if (const std::optional<std::string> short_run = short_of_its_videos(
                total_frames, compared, first_frame, distorted.fps, options.n_subsample, range,
                compares_to_the_end(options, source, distorted), source, &distorted, environment.ffprobe, cancel)) {
            throw VmafCutShortError(*short_run);
        }
    }

    file_gpu_metrics(*scores);
    ComparisonResult result =
        result_of_pair(source, distorted, options, model, source_crop, distorted_crop, total_frames);
    result.distorted = result_distorted_path.value_or(distorted.path);
    result.scale_direction = options.scale_direction;
    for (const ParsedScores& part : scores->parts) {
        for (const std::string& key : part.order) {
            // VMAF YUV's U and V have VMAF's model also in a task without VMAF (`model` empty).
            const std::string key_model = uses_vmaf_model(key) ? run_vmaf_model(options, width, height) : model;
            MetricProvenance provenance =
                run_provenance(key, key_model, options, environment.ffmpeg_version, environment.ffmpeg_build,
                               scores->cpu_keys, scores->gpu_keys, scores->gpu_backend);
            mark_range(provenance, range);
            FrameMetricResult metric{key, part.frame, part.time, part.metrics.at(key), std::move(provenance)};
            if (const auto exact = part.exact.find(key);
                exact != part.exact.end() && exact->second.size() == metric.values.size()) {
                metric.exact = exact->second;
            }
            result.metric_results.add(std::move(metric));
        }
        result.metric_failures.insert(part.failed.begin(), part.failed.end());
    }
    count_scored_frames(result, scores->parts, options.n_subsample);
    if (!result.metric_results.frame("vmaf_hdr")) {
        result.model_hdr.clear();  // no HDR VMAF score: no model to record with it
        result.model_choice_hdr.reset();
    }
    return result;
}

// The pair's scores with its crops known (run_vmaf_once), and its result. A run
// that fails where FFmpeg may have read a range from a seek, which it cannot check
// picture by picture (ffmpeg_range_seek), is made again from the videos' start: a
// video really cut short then fails for good.
ComparisonResult score_pair(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                            const VmafOptions& options, const std::optional<CropBox>& source_crop,
                            const std::optional<CropBox>& distorted_crop, const HardwareDecoding& decoding,
                            const ProgressCallback& on_progress, const StatusCallback& on_status,
                            const CancelToken& cancel,
                            const std::optional<std::filesystem::path>& result_distorted_path,
                            const std::optional<EnginePlace>& engine) {
    try {
        return score_pair_once(environment, source, distorted, options, source_crop, distorted_crop, decoding,
                               on_progress, on_status, cancel, result_distorted_path, engine);
    } catch (const VmafRunError& error) {
        // (The proofs are kept: this asks for what the run was given.)
        const RangeSeeks seeks = reading_near_range(options, environment, source, distorted, cancel).range_seeks;
        if (!seeks.source && !seeks.distorted) {
            throw;  // read from the videos' start already: the same again would fail the same way
        }
        turn_off_range_seek(error.what());
    }
    return score_pair_once(environment, source, distorted, options, source_crop, distorted_crop, decoding, on_progress,
                           on_status, cancel, result_distorted_path, engine);
}

// Logs why each video the plan leaves off the GPU is decoded in software, as
// the run's status line says only that it is ("cpu"). Not VVC: the plan never
// takes it, as VVdeC or vvdec-vulkan decodes it, and they log that themselves.
// `mac` is the plan's.
void log_software_decoding(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                           MacGpuDecoding mac) {
    const auto log_video = [mac](const std::optional<std::string>& hwaccel, const VideoInfo& video,
                                 const char* label) {
        if (!hwaccel && ascii_lower(video.codec_name) != "vvc") {
            logger.info(std::string(label) + " is decoded in software: " +
                        software_decoding_reason(video, true, mac));
        }
    };
    log_video(decoding.source, source, "The source");
    log_video(decoding.distorted, distorted, "The test video");
}

// Throws VmafRunError when pictures compared at `size` are too small for one
// of the run's metrics (too_small_problem): libvmaf's VMAF would read past
// them on the CPU, and SSIM has no score under its window.
void refuse_too_small(const VmafOptions& options, Size size) {
    if (const std::optional<std::string> problem =
            too_small_problem(options.requested_metrics(), size.first, size.second)) {
        throw VmafRunError(*problem);
    }
}

// The app's metrics that cannot score pictures of this size and bit depth
// (cpu_metrics_unfit: too small, too large or too deep for them), turned off
// in `options` and logged, to be reported failed alone: in libvmaf one
// failing would fail the others scored with it. Throws VmafRunError when no
// metric is left.
std::map<std::string, std::string> refuse_unfit_metrics(VmafOptions& options, Size size, int bit_depth,
                                                        const CambiInput& cambi) {
    const std::map<std::string, std::string> unfit =
        cpu_metrics_unfit(options.requested_metrics(), size.first, size.second, bit_depth, cambi);
    for (const auto& [key, reason] : unfit) {
        logger.warning(reason);
        options.set_metric_enabled(key, false);
    }
    if (!unfit.empty() && options.requested_metrics().empty()) {
        throw VmafRunError(unfit.begin()->second);
    }
    return unfit;
}

// run_vmaf's run of the pair as it is marked (size_changes.h). Throws
// VideoSizeChanged when FFmpeg rebuilt its filters for one of them.
ComparisonResult run_vmaf_once(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                               VmafOptions options, const ProgressCallback& on_progress,
                               const StatusCallback& on_status, const CancelToken& cancel,
                               const std::optional<std::filesystem::path>& result_distorted_path,
                               const std::optional<EnginePlace>& engine) {
    validate_video_pair(source, distorted, options);
    // The decode plan comes before black-bar detection, so the detection
    // decodes the way the run will.
    HardwareDecoding decoding;
    if (options.gpu_decode) {
        // A Mac decodes only video deeper than 8 bits on its GPU here (MacGpuDecoding)
        constexpr MacGpuDecoding mac = MacGpuDecoding::deep;
        decoding = plan_hardware_decoding(environment.decoding, options.gpu_vendor, source, distorted, mac);
        log_software_decoding(decoding, source, distorted, mac);
        if (on_status) {
            on_status(decoding_why_status(decoding, source, distorted, mac));
        }
    }
    const auto [source_crop, distorted_crop] = run_crops(environment, source, distorted, options, decoding, on_status, cancel);
    // After cropping: removing a letterbox is what makes a letterboxed source
    // and a cropped encode the same shape.
    validate_display_geometry(source, distorted, source_crop, distorted_crop);
    const Size size = analysis_dimensions(source, distorted, options, source_crop, distorted_crop);
    refuse_too_small(options, size);
    const std::map<std::string, std::string> unfit =
        refuse_unfit_metrics(options, size, bit_depth(analysis_pix_fmt({source.pix_fmt, distorted.pix_fmt})),
                             cambi_input(source, distorted, distorted_crop));
    ComparisonResult result = score_pair(environment, source, distorted, std::move(options), source_crop,
                                         distorted_crop, decoding, on_progress, on_status, cancel,
                                         result_distorted_path, engine);
    result.metric_failures.insert(unfit.begin(), unfit.end());
    return result;
}

// `options` with the videos decoded on the CPU, the GPU's video decoding
// having been found wrong in this run (`reason`: gpu_decoding_distrusted):
// their black-bar answers, which may come from its pictures, forgotten, and
// the video's note sent.
void decode_on_cpu(VmafOptions& options, const std::string& reason, std::initializer_list<const VideoInfo*> videos,
                   const StatusCallback& on_status) {
    options.gpu_decode = false;
    for (const VideoInfo* video : videos) {
        forget_crop_answer(*video);
    }
    if (on_status) {
        on_status(gpu_decoding_off_status(reason));
    }
}

}  // namespace

ComparisonResult run_vmaf(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                          VmafOptions options, const ProgressCallback& on_progress, const StatusCallback& on_status,
                          const CancelToken& cancel,
                          const std::optional<std::filesystem::path>& result_distorted_path,
                          const std::optional<EnginePlace>& engine) {
    VideoInfo scored_source = source;
    VideoInfo scored_test = distorted;
    SizeChangeMarks marks(scored_source, scored_test);
    while (true) {
        // The GPU decodes the pair: by FFmpeg's -hwaccel, or by the app's decoders, which take the videos FFmpeg
        // would decode there
        const bool on_gpu = options.gpu_decode && plan_hardware_decoding(environment.decoding, options.gpu_vendor,
                                                                         scored_source, scored_test)
                                                      .uses_gpu();
        const std::optional<std::string> distrusted = gpu_decoding_distrusted();
        if (on_gpu && distrusted) {  // found wrong earlier in the run
            decode_on_cpu(options, *distrusted, {&scored_source, &scored_test}, on_status);
            continue;
        }
        try {
            ComparisonResult result = run_vmaf_once(environment, scored_source, scored_test, options, on_progress,
                                                    on_status, cancel, result_distorted_path, engine);
            if (!on_gpu || !gpu_decoding_distrusted()) {
                marks.finished();
                return result;
            }
        } catch (const VideoSizeChanged& changed) {
            cancel.throw_if_cancelled();  // not made again after a Cancel
            if (!marks.after(changed, options.scale_algorithm)) {
                throw VmafRunError(size_change_unfixed);
            }
            continue;
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            // Its failure may come from the GPU's wrong pictures: made again on the CPU where they were found wrong
            if (!on_gpu || !gpu_decoding_distrusted()) {
                throw;
            }
        }
        // The GPU's video decoding was found wrong while the pair was scored, maybe by another video: its scores
        // may come from wrong pictures (FFmpeg's -hwaccel does not notice them), so the pair is scored again
        cancel.throw_if_cancelled();
        decode_on_cpu(options, *gpu_decoding_distrusted(), {&scored_source, &scored_test}, on_status);
    }
}

namespace {

// A resolution test scored as a comparison of the source with a test video made
// from it (VideoInfo::resample_via), so that VMAF runs on the GPU and PSNR, SSIM
// and XPSNR in the app, from the same frames. NVIDIA's decoder makes its pictures,
// scaling as FFmpeg's scale filter does; with any other maker's, FFmpeg's scale
// filters make them, the same pictures, in the comparison's pipes (video_chains).
// With VMAF on the CPU, its metrics are the app's too (cpu_plan). Nothing where it
// cannot be, or where only FFmpeg's filters could make it, VMAF is on the CPU and
// VML_CPU_METRICS=ffmpeg leaves the CPU's metrics to FFmpeg: then FFmpeg makes the
// test, decoding the video once (resample_test_run).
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
    const HardwareDecoding decoding = options.gpu_decode ? plan_hardware_decoding(environment.decoding,
                                                                                  options.gpu_vendor, source, source)
                                                         : HardwareDecoding{};
    const std::optional<std::pair<std::string, std::string>> decoders = decoders_here(decoding);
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
    } else if ((!options.vmaf_on_gpu || gpu_vmaf_backend(cancel).backend == GpuApi::none) && !cpu_metrics_in_app()) {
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
    const ParsedScores scores = without_app_only(options, depth, [&](const VmafOptions& scored) {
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
    result.metric_failures = scores.failed;
    count_scored_frames(result, std::span(&scores, 1), options.n_subsample);
    for (const std::string& key : scores.order) {
        std::map<std::string, std::string> parameters;
        if (key == "vmaf_neg") {
            parameters["model"] = nlohmann::json("version=vmaf_v0.6.1neg").dump();
        } else if (uses_vmaf_model(key)) {
            parameters["model"] = nlohmann::json(model).dump();
        } else if (key == "vmaf_v1") {
            parameters["model"] = nlohmann::json(options.model_v1).dump();
        }
        MetricProvenance provenance =
            current_ffmpeg_provenance(key, environment.ffmpeg_version, std::move(parameters), environment.ffmpeg_build);
        mark_range(provenance, run_range(options, source));
        result.metric_results.add(
            FrameMetricResult{key, scores.frame, scores.time, scores.metrics.at(key), std::move(provenance)});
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
        if (const std::optional<std::string> problem = pair_problem(source, source, options.compared_range())) {
            throw VmafRunError(*problem);
        }
    }
    // Every scaling of the run, and its result, with the test's own
    // scaling algorithm.
    options.scale_algorithm = options.resample_test->scaler;
    // One file, for the black bars and FFmpeg's route: there is no test
    // video file to plan GPU decoding for.
    HardwareDecoding decoding;
    if (options.gpu_decode) {
        decoding.source = pick_decode(environment.decoding, options.gpu_vendor, source);
    }
    std::optional<CropBox> source_crop;
    try {
        std::optional<DetectionStatus> detecting;
        if (detects_black_bars(options.crop_mode)) {
            detecting.emplace(on_status, "Detecting black bars in source...", std::vector{source.path});
        }
        source_crop = source_own_crop(options.crop_choice(), environment.ffmpeg, source, cancel, decoding.source,
                                      options.scale_algorithm);
    } catch (const CropEntryError& error) {
        throw VmafRunError(error.what());
    }
    // A size chosen against the whole frame: with its bars cut, the picture
    // may be no larger, and the test would scale it up or not at all.
    if (options.resample_test->width >= resample_analysis_dimensions(source, source_crop).first) {
        throw VmafRunError(resample_not_smaller);
    }
    refuse_too_small(options, resample_analysis_dimensions(source, source_crop));
    VideoInfo test = source;  // as resample_test_on_gpu makes it
    test.resample_via = resample_via_size(source, source_crop, options.resample_test->width);
    const std::map<std::string, std::string> unfit =
        refuse_unfit_metrics(options, resample_analysis_dimensions(source, source_crop),
                             bit_depth(analysis_pix_fmt({source.pix_fmt})), cambi_input(source, test, source_crop));
    const auto with_unfit = [&unfit](ComparisonResult result) {
        result.metric_failures.insert(unfit.begin(), unfit.end());
        return result;
    };
    if (std::optional<ComparisonResult> on_gpu =
            resample_test_on_gpu(environment, source, options, source_crop, on_progress, on_status, cancel)) {
        return with_unfit(std::move(*on_gpu));
    }
    // A run that fails where FFmpeg may have read the range from a seek, which it
    // cannot check picture by picture (ffmpeg_range_seek), is made again from the
    // video's start, as score_pair's: a video really cut short then fails for good.
    try {
        return with_unfit(resample_test_by_ffmpeg(environment, source, options, source_crop, decoding, on_progress,
                                                  on_status, cancel));
    } catch (const VmafRunError& error) {
        if (!ffmpeg_range_seek(source, run_range(options, source).decode_start, environment.ffmpeg,
                               environment.ffprobe, cancel)) {
            throw;  // read from the video's start already: the same again would fail the same way
        }
        turn_off_range_seek(error.what());
    }
    return with_unfit(
        resample_test_by_ffmpeg(environment, source, options, source_crop, decoding, on_progress, on_status, cancel));
}

}  // namespace

ComparisonResult run_resample_test(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel) {
    // A resolution test makes its test video in FFmpeg's filters, which HDR
    // VMAF's conversion is not part of: it fails alone, the others stand.
    const bool hdr_refused = std::exchange(options.compute_vmaf_hdr, false);
    if (hdr_refused && options.requested_metrics().empty()) {
        throw VmafRunError(hdr_vmaf_in_resolution_tests);
    }
    const auto with_hdr_refusal = [hdr_refused](ComparisonResult result) {
        if (hdr_refused) {
            result.metric_failures["vmaf_hdr"] = hdr_vmaf_in_resolution_tests;
        }
        return result;
    };
    while (true) {
        const bool on_gpu =
            options.gpu_decode && pick_decode(environment.decoding, options.gpu_vendor, source).has_value();
        const std::optional<std::string> distrusted = gpu_decoding_distrusted();
        if (on_gpu && distrusted) {  // found wrong earlier in the run (run_vmaf)
            decode_on_cpu(options, *distrusted, {&source}, on_status);
            continue;
        }
        try {
            ComparisonResult result = resample_test_run(environment, source, options, on_progress, on_status, cancel);
            if (!on_gpu || !gpu_decoding_distrusted()) {
                return with_hdr_refusal(std::move(result));
            }
        } catch (const VideoSizeChanged&) {
            throw VmafRunError(size_change_in_resample_test);
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            if (!on_gpu || !gpu_decoding_distrusted()) {
                throw;
            }
        }
        // Found wrong while it ran: scored again on the CPU (run_vmaf)
        cancel.throw_if_cancelled();
        decode_on_cpu(options, *gpu_decoding_distrusted(), {&source}, on_status);
    }
}

ProgressCallback part_in_sequence(const ProgressCallback& on_progress, long long index, long long parts) {
    if (!on_progress) {
        return nullptr;
    }
    return [on_progress, index, parts](long long done, long long whole, double fps) {
        on_progress(index * whole + done, parts * whole, fps);
    };
}

}  // namespace vml

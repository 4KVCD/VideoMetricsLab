// Shared internals for the scoring pipeline (ffmpeg_run.cpp, ffmpeg_commands.cpp,
// score_logs.cpp, ffmpeg_process.cpp, gpu_pass.cpp, plan_routing.cpp,
// metric_places.cpp). Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/ffmpeg_run.h"
#include "vml/frame_range.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/memory_fit.h"
#include "vml/options.h"
#include "vml/pair_scorer.h"
#include "vml/direct_metrics.h"
#include "vml/results.h"
#include "vml/temp_files.h"
#include "vml/video.h"

namespace vml::run_parts {

// ---- ffmpeg_commands.cpp

// Whether the run calculates a metric of a VMAF model (VMAF, VMAF NEG, VMAF v1).
bool uses_vmaf_model(const VmafOptions& options);

// The VMAF v1 model file a run uses, once the run has resolved it.
std::optional<std::filesystem::path> v1_model_file(const VmafOptions& options);

// ---- score_logs.cpp

// Per-frame scores from one run, keyed by metric (32-bit floats; NaN for unscored frames).
struct ParsedScores {
    std::vector<int> frame;
    std::vector<double> time;
    std::map<std::string, std::vector<float>> metrics;
    std::vector<std::string> order;  // Metric keys in canonical column_keys order
    // Requested metrics that failed during the run, mapped to their error reasons.
    std::map<std::string, std::string> failed;
    // Metrics whose features were computed on the GPU (e.g., HDR VMAF).
    std::vector<std::string> features_on_gpu;
    // Full double-precision scores preserved for metrics scored by bundled libvmaf (keeps_exact).
    std::map<std::string, std::vector<double>> exact;

    bool has(const std::string& key) const { return metrics.contains(key); }
};

// Returns presentation timestamps (in seconds) for `frames` at `fps` (or 0 if fps is unknown).
std::vector<double> times_of(const std::vector<int>& frames, double fps);

// Maps ranged-run frame indices back to whole-video frame numbers and trims
// lead-in/look-ahead frames outside `range`.
void keep_range(ParsedScores& scores, const FrameRange& range, double fps);

// Canonical metric column order for ParsedScores::order (legacy metrics first,
// then newer metrics, then per-plane metrics; excludes derived VMAF YUV / Y).
inline constexpr std::array column_keys{
    "vmaf",       "psnr",          "ssim",          "xpsnr",         "vmaf_neg",      "vmaf_v1",
    "vmaf_hdr",   "psnr_yuv",      "psnr_yuv_mse",  "ssim_yuv",      "ms_ssim",       "ms_ssim_yuv",
    "psnr_hvs",   "cambi",         "ciede2000",     "psnr_yuv_y",    "psnr_yuv_u",    "psnr_yuv_v",
    "ssim_yuv_y", "ssim_yuv_u",    "ssim_yuv_v",    "ms_ssim_yuv_y", "ms_ssim_yuv_u", "ms_ssim_yuv_v",
    "psnr_hvs_y", "psnr_hvs_u",    "psnr_hvs_v",    "vmaf_yuv_u",    "vmaf_yuv_v"};

// Returns keys present in `scores` in column_keys order (omitting any key absent from column_keys).
std::vector<std::string> in_column_order(const std::map<std::string, std::vector<float>>& scores);

// Parses per-frame luma XPSNR scores from FFmpeg's xpsnr stats file, converting 1-based frames to 0-based.
std::map<int, double> parse_xpsnr_log(const std::filesystem::path& path);

// Parses libvmaf's JSON log and merges optional XPSNR stats into ParsedScores.
ParsedScores parse_log(const std::filesystem::path& log_path, double fps,
                       const std::optional<std::filesystem::path>& xpsnr_log_path);

// ---- ffmpeg_run.cpp

// Common request/output carrier for side scorers piggybacked onto a shared pass.
// Once refused or scored, subsequent split passes won't retry them.
struct SideWish {
    std::vector<std::string> keys;
    DirectTaskOutput output;

    bool refused() const { return !output.failures.empty(); }
    // Whether a part of the run has scored them, or said why not: another part (halve_metrics) does not ask again.
    bool answered() const { return refused() || !output.metrics.keys().empty(); }
    void refuse(const std::string& why);
};

// Request/output carrier for Vship metrics piggybacked onto a shared GPU pass.
struct VshipWish : SideWish {
    CvvdpSettings cvvdp;  // the display CVVDP models
};

// Shared parameters for all passes of a comparison run (crops, analysis size/depth,
// frame count, decode plan, cancel token, engine placement, optional Vship piggyback).
struct RunFrames {
    const RunEnvironment& environment;
    const VideoInfo& source;
    const VideoInfo& distorted;
    const std::optional<CropBox>& source_crop;
    const std::optional<CropBox>& distorted_crop;
    int width = 0;
    int height = 0;
    int depth = 8;
    long long total_frames = 0;
    const HardwareDecoding& decoding;
    const CancelToken& cancel;
    std::optional<EnginePlace> engine;
    VshipWish* vship = nullptr;      // Optional Vship metrics piggybacked onto this GPU pass
    SideWish* structural = nullptr;  // Optional 3-SSIM/HDR metrics piggybacked onto this pass

    // Returns a copy with its own cancel token for a parallel side pass (ScoresBeside).
    RunFrames with_cancel(const CancelToken& stop) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                decoding, stop, engine, vship, structural};
    }
    // Returns a copy with an alternate decode plan (e.g., CPU fallback for unsupported chroma).
    RunFrames with_decoding(const HardwareDecoding& other) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                other, cancel, engine, vship, structural};
    }
};

// Thrown when an FFmpeg fallback pass only has app-only metrics that FFmpeg cannot compute.
class AppOnlyUnavailable : public VmafRunError {
public:
    explicit AppOnlyUnavailable(const std::map<std::string, std::string>& refused)
        : VmafRunError(refused.begin()->second), refused(refused) {}
    std::map<std::string, std::string> refused;
};

// Helpers for temp log folders, decode fallback ladders, error reporting, and FFmpeg input options.
TempFolder run_folder(std::string_view prefix);
std::vector<HardwareDecoding> fallback_ladder(HardwareDecoding plan, const VideoInfo* source,
                                              const VideoInfo* distorted);
std::string last_lines(const std::string& text, std::size_t count);
void report_refused_write(const FfmpegOutcome& outcome, const HardwareDecoding& plan,
                          const StatusCallback& on_status);
void log_failed_attempt(const FfmpegOutcome& outcome, const HardwareDecoding& plan, bool retrying);
InputOptions run_inputs(const PairFeeds& feeds, const VideoInfo& source, const VideoInfo& distorted,
                        const RangeSeeks& seeks);
VmafOptions reading_near_range(const VmafOptions& options, const RunEnvironment& environment, const VideoInfo& source,
                               const VideoInfo& distorted, const CancelToken& cancel);

// Callback constructing the FFmpeg command for a decode plan, model option,
// optional XPSNR stats filename, and active picture feeds.
using CommandBuilder =
    std::function<std::vector<std::string>(const HardwareDecoding& plan, const std::string& run_model,
                                           const std::optional<std::string>& xpsnr_log_name, const PairFeeds& feeds)>;

// The metrics FFmpeg's filters cannot score (ffmpeg_scores_xpsnr,
// xpsnr_refusal, app_only_metrics), a run without them (without_metrics,
// without_app_only), and an FFmpeg run of a comparison (execute_run).
bool ffmpeg_scores_xpsnr(int bit_depth);
extern const char* const xpsnr_refusal;
std::map<std::string, std::string> app_only_metrics(const VmafOptions& options, int bit_depth);
VmafOptions without_metrics(const VmafOptions& options, const std::map<std::string, std::string>& keys);
ParsedScores without_app_only(const VmafOptions& options, int bit_depth,
                              const std::function<ParsedScores(const VmafOptions&)>& run);
ParsedScores execute_run(const CommandBuilder& build_command, const VmafOptions& options, const std::string& model,
                         double fps, long long total_frames, const HardwareDecoding& decoding,
                         const std::string& folder_prefix, const ProgressCallback& on_progress,
                         const StatusCallback& on_status, const CancelToken& cancel,
                         const RunEnvironment& environment, const VideoInfo* source, const VideoInfo* distorted);
ParsedScores execute_run(const RunFrames& run, const VmafOptions& options, const std::string& model,
                         const ProgressCallback& on_progress, const StatusCallback& on_status);

// Shared scoring helpers used by both pair runs (ffmpeg_run.cpp) and resolution tests (ffmpeg_resample_run.cpp).
std::string resolve_run_models(VmafOptions& options, int width, int height);
std::map<std::string, std::string> scored_with(const std::string& key, const std::string& model,
                                               const VmafOptions& options);
FrameMetricResult take_column(ParsedScores& part, const std::string& key, MetricProvenance provenance);
ComparisonResult score_pair(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                            const VmafOptions& options, const std::optional<CropBox>& source_crop,
                            const std::optional<CropBox>& distorted_crop, const HardwareDecoding& decoding,
                            const ProgressCallback& on_progress, const StatusCallback& on_status,
                            const CancelToken& cancel,
                            const std::optional<std::filesystem::path>& result_distorted_path,
                            const std::optional<EnginePlace>& engine);
HardwareDecoding run_decoding(const RunEnvironment& environment, const VmafOptions& options, const VideoInfo& source,
                              const VideoInfo& distorted, const StatusCallback& on_status);
void refuse_too_small(const VmafOptions& options, Size size);
std::map<std::string, std::string> refuse_unfit_metrics(VmafOptions& options, Size size, int bit_depth,
                                                        const CambiInput& cambi);
void decode_on_cpu(VmafOptions& options, const std::string& reason, Restart restart,
                   std::initializer_list<const VideoInfo*> videos, const StatusCallback& on_status);

// The VMAF models the GPU scores (models_on_gpu).
GpuModels models_on_gpu(const VmafOptions& options, const std::string& model, int depth, int width, int height,
                        const CancelToken& cancel);

// ---- metric_places.cpp

// Whether a GPU pass feeds the CPU's scorer as the CPU metrics' own run
// would (pass_feeds_cpu_metrics).
bool pass_feeds_cpu_metrics(const VideoInfo& source, const VideoInfo& distorted, const HardwareDecoding& decoding);

// ---- ffmpeg_process.cpp

// One FFmpeg run to its end, reporting its progress (run_ffmpeg).
FfmpegOutcome run_ffmpeg(const std::vector<std::string>& command, long long total_frames,
                         const ProgressCallback& on_progress, const CancelToken& cancel,
                         const std::filesystem::path& folder);

// ---- gpu_pass.cpp

// Set to "ffmpeg" to route CPU VMAF/PSNR/SSIM/XPSNR through FFmpeg filters for comparison.
constexpr std::string_view cpu_metrics_variable = "VML_CPU_METRICS";

// Binary score exchange file written by isolated child processes (frames, float
// metric arrays in `order`, then double `exact` arrays).
constexpr const char* scores_file = "scores.bin";

// gpu_pass.cpp helpers: score conversion, memory-watched execution, and CPU/GPU plan runners.
ParsedScores gpu_scores(PairScores scored, double fps, const VmafOptions& options, const FrameRange& range);
std::string metric_names(const GpuPlan& plan);
ParsedScores score_watched(const RunFrames& run, const std::vector<std::string>& keys,
                           MemoryWatch::GpuReader gpu_memory, const ProgressCallback& on_progress,
                           const StatusCallback& on_status,
                           const std::function<ParsedScores(const RunFrames&, const ProgressCallback&)>& score,
                           bool split_frees_ram = true);
ParsedScores score_plan(const RunFrames& run, const VmafOptions& options, GpuPlan& plan, const PassRoster& roster,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
std::string run_vmaf_model(const VmafOptions& options, int width, int height);
std::optional<GpuPlan> cpu_metrics_plan(const VmafOptions& options, std::pair<int, int> size,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        const HardwareDecoding& decoding,
                                        const std::optional<CropBox>& source_crop,
                                        const std::optional<CropBox>& distorted_crop,
                                        const RunEnvironment& environment);
ParsedScores score_pass(const RunFrames& run, const VmafOptions& options, const GpuPlan& requested,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
std::optional<ParsedScores> run_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                       const ProgressCallback& on_progress, const StatusCallback& on_status);

// ---- plan_routing.cpp

// A run's scores, in parts with frames of their own (in a run of the GPU's
// metrics and the CPU's, the CPU's first, as two tasks' are merged), and what
// calculated each metric (run_provenance).
struct RunScores {
    std::vector<ParsedScores> parts;
    std::set<std::string, std::less<>> cpu_keys;  // by the bundled libvmaf on the CPU
    std::set<std::string, std::less<>> gpu_keys;  // by the bundled libvmaf on the GPU
    PlanRoute gpu_backend = PlanRoute::cuda;      // of the scores in gpu_keys (run_provenance)
};

// Helpers for recording GPU metric provenance, counting scored frames, initializing ComparisonResult,
// and splitting metrics into memory-fitting passes when system RAM is constrained.
void file_gpu_metrics(RunScores& scores);
void count_scored_frames(ComparisonResult& result, std::span<const ParsedScores> parts, int run_step);
ComparisonResult result_of_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                                const std::string& model, const std::optional<CropBox>& source_crop,
                                const std::optional<CropBox>& distorted_crop, long long total_frames);
RunScores score_fitting(const RunFrames& run, const VmafOptions& options, const std::string& model,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
}  // namespace vml::run_parts

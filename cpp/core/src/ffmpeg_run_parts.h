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
#include "vml/perceptual.h"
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

// One run's per-frame scores by metric key: 32-bit floats, NaN where a frame has none.
struct ParsedScores {
    std::vector<int> frame;
    std::vector<double> time;
    std::map<std::string, std::vector<float>> metrics;
    std::vector<std::string> order;  // the keys, in column_keys' order
    // Metrics asked for that the run did not score, with why (the others stand).
    std::map<std::string, std::string> failed;
    // PairScores::features_on_gpu: HDR VMAF where the GPU calculated its features.
    std::vector<std::string> features_on_gpu;
    // PairScores::exact: the scores of `metrics` kept as calculated, for
    // those the app's libvmaf scored so (keeps_exact).
    std::map<std::string, std::vector<double>> exact;

    bool has(const std::string& key) const { return metrics.contains(key); }
};

// The times of frames numbered `frames`, at `fps` (0 where it is unknown).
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

// The keys `scores` has, in column_keys' order. One column_keys lacks is left out, and so counts as not scored
// (AddingAMetric's test asks for it).
std::vector<std::string> in_column_order(const std::map<std::string, std::vector<float>>& scores);

// XPSNR's luma score per frame from the xpsnr filter's stats file, by frame
// number counted from 0 (the file counts from 1).
std::map<int, double> parse_xpsnr_log(const std::filesystem::path& path);

// The scores in libvmaf's JSON log, with XPSNR's from its stats file.
ParsedScores parse_log(const std::filesystem::path& log_path, double fps,
                       const std::optional<std::filesystem::path>& xpsnr_log_path);

// ---- ffmpeg_run.cpp

// Request/output carrier for Vship metrics piggybacked onto a GPU VMAF pass.
// Once refused or scored, subsequent split passes won't retry them.
struct VshipWish {
    std::vector<std::string> keys;
    CvvdpSettings cvvdp;  // the display CVVDP models
    PerceptualTaskOutput output;

    bool refused() const { return !output.failures.empty(); }
    // Whether a part of the run has scored them, or said why not: another part (halve_metrics) does not ask again.
    bool answered() const { return refused() || !output.metrics.keys().empty(); }
    void refuse(const std::string& why);
};

// Request/output carrier for structural metrics (3-SSIM, HDR PU21) piggybacked onto a shared pass.
struct StructuralWish {
    std::vector<std::string> keys;
    bool on_gpu = false;
    PerceptualTaskOutput output;

    bool refused() const { return !output.failures.empty(); }
    bool answered() const { return refused() || !output.metrics.keys().empty(); }
    void refuse(const std::string& why);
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
    VshipWish* vship = nullptr;  // what it asks of Vship beside VMAF/engine on the GPU, if anything
    StructuralWish* structural = nullptr;  // what it asks of 3-SSIM/HDR beside the pass, if anything

    // The same run for a part on a thread beside it, stopped by a token of its own (ScoresBeside).
    RunFrames with_cancel(const CancelToken& stop) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                decoding, stop, engine, vship, structural};
    }
    // The same run with the videos decoded otherwise (other_chroma_on_the_cpu).
    RunFrames with_decoding(const HardwareDecoding& other) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                other, cancel, engine, vship, structural};
    }
};

// Thrown where an FFmpeg run would score only metrics FFmpeg cannot score
// (app_only_metrics): each of them with why.
class AppOnlyUnavailable : public VmafRunError {
public:
    explicit AppOnlyUnavailable(const std::map<std::string, std::string>& refused)
        : VmafRunError(refused.begin()->second), refused(refused) {}
    std::map<std::string, std::string> refused;
};

// A run's folder for its logs (run_folder); the decode plans to try in
// turn (fallback_ladder); the end of a text (last_lines); a refused pipe
// write and a failed attempt told (report_refused_write,
// log_failed_attempt); a run's inputs and where it starts reading
// (run_inputs, reading_near_range).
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

// The metrics FFmpeg's filters cannot score (ffmpeg_scores_xpsnr,
// xpsnr_refusal, app_only_metrics), a run without them (without_metrics,
// without_app_only), and an FFmpeg run of a comparison (execute_run).
bool ffmpeg_scores_xpsnr(int bit_depth);
extern const char* const xpsnr_refusal;
std::map<std::string, std::string> app_only_metrics(const VmafOptions& options, int bit_depth);
VmafOptions without_metrics(const VmafOptions& options, const std::map<std::string, std::string>& keys);
ParsedScores without_app_only(const VmafOptions& options, int bit_depth,
                              const std::function<ParsedScores(const VmafOptions&)>& run);
ParsedScores execute_run(const RunFrames& run, const VmafOptions& options, const std::string& model,
                         const ProgressCallback& on_progress, const StatusCallback& on_status);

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
ParsedScores gpu_scores(const PairScores& scored, double fps, const VmafOptions& options, const FrameRange& range);
std::string metric_names(const GpuPlan& plan);
ParsedScores score_watched(const RunFrames& run, const std::vector<std::string>& keys,
                           MemoryWatch::GpuReader gpu_memory, const ProgressCallback& on_progress,
                           const StatusCallback& on_status,
                           const std::function<ParsedScores(const RunFrames&, const ProgressCallback&)>& score,
                           bool split_frees_ram = true);
ParsedScores score_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
std::string run_vmaf_model(const VmafOptions& options, int width, int height);
std::optional<GpuPlan> cpu_metrics_plan(const VmafOptions& options, std::pair<int, int> size,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        const HardwareDecoding& decoding,
                                        const std::optional<CropBox>& source_crop,
                                        const std::optional<CropBox>& distorted_crop,
                                        const RunEnvironment& environment);
ParsedScores score_cpu_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                            const ProgressCallback& on_progress, const StatusCallback& on_status);
ParsedScores score_on_gpu(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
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

// The GPU's metrics filed as the run's (file_gpu_metrics); the frames a
// run scored (count_scored_frames); a pair's result from its scores
// (result_of_pair); a run's metrics scored in halves where the PC's memory
// runs short (score_fitting).
void file_gpu_metrics(RunScores& scores);
void count_scored_frames(ComparisonResult& result, std::span<const ParsedScores> parts, int run_step);
ComparisonResult result_of_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                                const std::string& model, const std::optional<CropBox>& source_crop,
                                const std::optional<CropBox>& distorted_crop, long long total_frames);
RunScores score_fitting(const RunFrames& run, const VmafOptions& options, const std::string& model,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
}  // namespace vml::run_parts

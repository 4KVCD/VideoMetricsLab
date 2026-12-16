// What ffmpeg_run.cpp shares with the files its work is split into:
// ffmpeg_commands.cpp, which makes FFmpeg's commands and filter graphs,
// score_logs.cpp, which reads the scores FFmpeg's libvmaf and xpsnr write,
// ffmpeg_process.cpp (FFmpeg's processes), gpu_pass.cpp (the GPU's pass),
// plan_routing.cpp (which pass scores each metric) and metric_places.cpp (where a
// metric is scored).
// Private to vml_core: in a namespace of its own, so that no name here meets
// another file's own helper of the same name.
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

// A ranged run's scores as a run over the whole videos gives them: the
// frames it numbered from 0 at range.decode_start get their numbers in the
// whole videos, and only those in range are kept (those before them were
// decoded for the metrics that look back, the one after for VMAF's look
// ahead), timed at `fps`.
void keep_range(ParsedScores& scores, const FrameRange& range, double fps);

// The metrics a run gives scores of, in the order a result has them (ParsedScores::order), which its saved run and its
// tables keep: the oldest metrics first, then those added since, then the planes. Not VMAF YUV and its Y, made of
// others' scores (JobRun::merged).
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

// Vship's metrics a run asks its VMAF on the GPU to score beside it (VmafOptions::vship_beside), and the answer: their
// scores, or why one has none. Once refused they are not asked for again in the run (gpu_plan): the caller has them
// calculated in a pass of Vship's own.
struct VshipWish {
    std::vector<std::string> keys;
    CvvdpSettings cvvdp;  // the display CVVDP models
    PerceptualTaskOutput output;

    bool refused() const { return !output.failures.empty(); }
    // Whether a part of the run has scored them, or said why not: another part (halve_metrics) does not ask again.
    bool answered() const { return refused() || !output.metrics.keys().empty(); }
    void refuse(const std::string& why);
};

// What every part of a run scores: the videos as they are compared (their
// crops, and the size and depth compared at), how many frames, how they are
// decoded, the token that cancels and pauses it, and the place its plan gave
// the metrics that follow VMAF's (none: the GPU's check is asked,
// run_engine_place). Each part's scores are timed at the test video's rate
// (distorted.fps).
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
    VshipWish* vship = nullptr;  // what it asks of Vship beside VMAF on the GPU, if anything

    // The same run for a part on a thread beside it, stopped by a token of its own (ScoresBeside).
    RunFrames with_cancel(const CancelToken& stop) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                decoding, stop, engine, vship};
    }
    // The same run with the videos decoded otherwise (other_chroma_on_the_cpu).
    RunFrames with_decoding(const HardwareDecoding& other) const {
        return {environment, source, distorted, source_crop, distorted_crop, width, height, depth, total_frames,
                other, cancel, engine, vship};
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

// The environment variable that, set to "ffmpeg", leaves VMAF on the CPU,
// PSNR, SSIM and XPSNR to FFmpeg's filters instead of the app's own
// libvmaf, to compare the two.
constexpr std::string_view cpu_metrics_variable = "VML_CPU_METRICS";

// The scores the GPU's process leaves for its parent: the frame numbers,
// then each metric's values in `order`, then the values as calculated of
// those in `exact` (ParsedScores::exact), as this PC stores them.
constexpr const char* scores_file = "scores.bin";

// The GPU's scores as the run's (gpu_scores); a plan's metrics' names
// (metric_names); a pass watched for memory (score_watched)
// and a plan scored (score_plan); a run's VMAF model (run_vmaf_model); the
// app's CPU metrics' plan (cpu_metrics_plan); a CPU plan, and a plan on the GPU with the CPU as its
// fallback (score_cpu_plan, score_on_gpu, run_on_gpu).
ParsedScores gpu_scores(const PairScores& scored, double fps, const VmafOptions& options, const FrameRange& range);
std::string metric_names(const GpuPlan& plan);
ParsedScores score_watched(const RunFrames& run, const std::vector<std::string>& keys,
                           MemoryWatch::GpuReader gpu_memory, const ProgressCallback& on_progress,
                           const StatusCallback& on_status,
                           const std::function<ParsedScores(const RunFrames&, const ProgressCallback&)>& score);
ParsedScores score_plan(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                        const ProgressCallback& on_progress, const StatusCallback& on_status);
std::string run_vmaf_model(const VmafOptions& options, int width, int height);
std::optional<GpuPlan> cpu_metrics_plan(const VmafOptions& options, std::pair<int, int> size,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        const HardwareDecoding& decoding,
                                        const std::optional<CropBox>& source_crop,
                                        const std::optional<CropBox>& distorted_crop, unsigned cores,
                                        const std::string& ffmpeg);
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

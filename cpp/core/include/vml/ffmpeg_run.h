// Comparing two videos: with FFmpeg's own metric filters, libvmaf (VMAF
// v0.6.1, NEG and v1, PSNR, SSIM) and xpsnr, on the CPU; or with VMAF, NEG
// and VMAF v1 scored on the GPU by the Vulkan engine (gpu_vmaf.h,
// vmaf_v1_gpu.h), from frames the app decodes itself (gpu_frames.h) or
// FFmpeg's, and FFmpeg's filters taking over if that fails. A port of
// vmaf_app/core/vmaf_runner.py: the same checks, the same filter graphs and
// commands, the same fallback from GPU decoding, and the same reading of
// the logs.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/frame_range.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

class GpuDecodeFailedError;  // gpu_frames.h

// A run failed. stderr_tail() is the end of FFmpeg's error output, when
// there is one.
class VmafRunError : public std::runtime_error {
public:
    explicit VmafRunError(const std::string& message, std::string stderr_tail = "")
        : std::runtime_error(message), stderr_tail_(std::move(stderr_tail)) {}
    const std::string& stderr_tail() const { return stderr_tail_; }

private:
    std::string stderr_tail_;
};

// A video's pictures end long before its stated length (short_of_its_videos): a fault of the file, as
// perceptual.h's ComparisonCutShortError is on the perceptual metrics' route.
class VmafCutShortError : public VmafRunError {
public:
    using VmafRunError::VmafRunError;
};

// Called with (frames done, frames expected, frames per second).
using ProgressCallback = std::function<void(long long, long long, double)>;

// The progress of part `index` of `parts` run one after the other, as the
// whole run's: each part counts as much as the others.
ProgressCallback part_in_sequence(const ProgressCallback& on_progress, long long index, long long parts);

// What a status tells the run line, beside its text (the Python app's
// status kinds).
enum class StatusKind {
    step,             // a step of the run
    starting,         // FFmpeg is starting: nothing to show as a step
    gpu_pass,         // one of several GPU metric passes begins
    gpu_wait,         // waiting for another video's GPU pass to end
    // VMAF on the GPU failed, or its check did (MetricTask::fallbacks); the
    // CPU takes over.
    gpu_vmaf_failed,
    // Perceptual metrics (SSIMULACRA2, Butteraugli, CVVDP) failed on the GPU,
    // or Vship's check did: stock Vship 5.1.2 or the CPU takes over within
    // the same task.
    gpu_perceptual_failed,
    // Kinds go between processes as numbers: new ones go last.
    // A GPU's video decoder failed (distrust_gpu_decoding; the text is what it
    // said): it trips the run's process when a process of its own sends it.
    // Logged, not shown as a step (JobRun::report_status).
    gpu_decoder_failed,
    // A video is scored with its decoding on the CPU because the GPU's video
    // decoding failed in this run (gpu_decoding_off_status): a note.
    gpu_decoding_off,
    // vvdec-vulkan opens to decode a VVC video on the GPU (take_child_status): logged, not shown as a step.
    vvdec_used,
    // vvdec-vulkan refused, failed or crashed and is off for the rest of the run (turn_off_vvdec; the text is why):
    // logged, not shown as a step.
    vvdec_off,
    // Why the decode plan just made leaves each video it does in software (decoding_why_status): kept for the
    // results JSON (JobRun::report_status), neither logged nor shown.
    decoding_why,
    // Which of a CPU scorer's metrics the GPU calculates, as it starts
    // (GpuMetricsReport; the text is metrics_on_gpu_text's): they show as GPU
    // metrics on the run line (TaskSnapshot::gpu_keys). The scorer logs it
    // itself, so it is neither logged nor shown.
    metrics_on_gpu,
    // The app's own decoder failed or refused a video (decoding_failed_status), and the pass decodes it another
    // way: through FFmpeg, or VVC with the app's VVdeC on the CPU. Shown as a step, and a note of the video's
    // (fallback_note_code).
    decoder_fallback,
    // The app's decoders can't take a pair whose packets repeat timestamps (note_app_decoding_refused; the text
    // is the source's path and the test video's, a line each): sent from a process of its own so that the run's
    // process, and its later passes, decode the pair through FFmpeg at once. Not shown as a step.
    app_decoding_refused,
    // A GPU task that failed beside others runs again on its own (gpu_retry_alone_status): shown as its step, from
    // the start (JobRun::report_status), while it waits for the others and as it starts. Not a fallback.
    gpu_retry_alone,
};

// StatusKind::metrics_on_gpu's text, for a CPU scorer of `metrics` that
// calculates `on_gpu` of them on the GPU ("psnr,cambi,ciede2000;cambi,ciede2000"),
// and back.
std::string metrics_on_gpu_text(const std::vector<std::string>& metrics, const std::vector<std::string>& on_gpu);
std::pair<std::vector<std::string>, std::vector<std::string>> metrics_on_gpu_from(std::string_view text);

// Whether a status says that a GPU route failed (or its check did) and its
// metrics went elsewhere: to the CPU, or to stock Vship 5.1.2; or that the
// videos' decoding did. Each such is a note of the video's (fallback_note),
// in the command line's output and on the window's row.
inline bool is_gpu_fallback(StatusKind kind) {
    return kind == StatusKind::gpu_vmaf_failed || kind == StatusKind::gpu_perceptual_failed ||
           kind == StatusKind::gpu_decoding_off;
}

// A fallback's status text as a note: without the "…" it ends with, as the
// step is over by the time the note is read.
std::string fallback_note(const std::string& status_text);

// The code of the note a status makes, where it is a fallback the video's
// results keep (in the command line's JSON and on the window's row):
// "gpu_fallback" for a GPU route that failed (is_gpu_fallback),
// "decoder_fallback" for the app's own decoder failing or refusing a video
// and the pass decoding it another way; nothing for any other status.
std::optional<std::string> fallback_note_code(StatusKind kind);

// How far a step is, where it says so (the black bars' detection,
// DetectionStatus): `done` of `total`, and the seconds it has left once
// they can be told.
struct StepProgress {
    long long done = 0;
    long long total = 0;
    std::optional<double> seconds_left{};
};

// A run's status, as the Python app words it.
struct RunStatus {
    std::string text;
    StatusKind kind = StatusKind::step;
    // The text without the decode plan, which the run line shows apart;
    // empty when the text has none.
    std::string brief{};
    // The decode plan the text names, for the window's "Decoder: ..."
    // (the Python app's Status.decode).
    std::optional<HardwareDecoding> decoding{};
    // StatusKind::decoding_why's reasons.
    SoftwareDecodingWhy decoding_why{};
    // How far the step is, where it says (the same text again, with new figures).
    std::optional<StepProgress> progress{};
};
using StatusCallback = std::function<void(const RunStatus&)>;

// The seconds a step has left that did `done` of `total` in `elapsed` seconds, going on at that pace; none
// before the first is done.
std::optional<double> step_seconds_left(double elapsed, long long done, long long total);

// Says `step` ("Detecting black bars in ..."), then, while it lives, how far the black-bar detection of the
// files `videos` in this process has got (detection_progress), as that step's progress: read four times a
// second on a thread of its own, and said when the previews done or the whole seconds left change. A video
// seen being detected and gone since is done; one never seen (its answer kept already) is left out.
// Destroyed before the next status is said, so that none of its comes after it. Nothing without `on_status`.
class DetectionStatus {
public:
    DetectionStatus(const StatusCallback& on_status, std::string step, std::vector<std::filesystem::path> videos);
    ~DetectionStatus();
    DetectionStatus(const DetectionStatus&) = delete;
    DetectionStatus& operator=(const DetectionStatus&) = delete;

private:
    struct Ticker;
    std::unique_ptr<Ticker> ticker_;
};

// The status of a step that decodes: `brief`, then the decode plan, then
// `ending`, as in "Running ffmpeg (GPU decode: source NVIDIA GPU, test
// CPU)...".
RunStatus decoding_status(const std::string& brief, const HardwareDecoding& decoding,
                          StatusKind kind = StatusKind::step, std::string_view ending = "...");

// Why the plan just made with GPU decoding on (`plan`) leaves each video it
// does in software, from the videos as the run scores them: a size change
// marked, which the run's process notes for others only once the task ends.
// `mac` is the plan's (plan_hardware_decoding).
RunStatus decoding_why_status(const HardwareDecoding& plan, const VideoInfo& source, const VideoInfo& distorted,
                              MacGpuDecoding mac);

// A status as a process of its own sends it to the run (isolated.h), and
// back.
nlohmann::json status_json(const RunStatus& status);
RunStatus status_from_json(const nlohmann::json& json);

// A video's hwaccel (HardwareDecoding's) in a process's request (null for
// none), and back.
nlohmann::json hwaccel_json(const std::optional<std::string>& hwaccel);
std::optional<std::string> hwaccel_from(const nlohmann::json& text);

// Where a GPU's decoder failed (error.gpu_decoder()): the GPU's video decoding
// is not trusted again in this run (distrust_gpu_decoding), and a
// gpu_decoder_failed status says so, which trips the run's process too where
// this runs in a process of its own.
void distrust_failed_decoder(const GpuDecodeFailedError& error, const StatusCallback& on_status);

// vvdec-vulkan refused, failed or crashed (`reason`): it is turned off for the rest of the run
// (turn_off_vvdec_vulkan), and a vvdec_off status says so, which turns it off in the run's process too where this
// runs in a process of its own. The other GPU decoders stay trusted.
void turn_off_vvdec(const std::string& reason, const StatusCallback& on_status);

// A status a process of its own sent, taken in by the run's process before it is passed on: a GPU decoder's failure
// (gpu_decoder_failed) and vvdec-vulkan turned off (vvdec_off) hold here too, and `vvdec_used` is set where the
// process opened vvdec-vulkan (vvdec_used), as a failure of its pass is then tried once more without it.
void take_child_status(const RunStatus& status, const StatusCallback& on_status, bool& vvdec_used);

// The run's options as a process of its own gets them: vvdec-vulkan off there too once it is off here.
VmafOptions child_options(VmafOptions options);

// The note of a video scored with its decoding on the CPU because the GPU's
// video decoding failed in this run: one text for the whole run (the first
// failure's), so that a video's tasks give it once.
RunStatus gpu_decoding_off_status(const std::string& reason);

// The status a run sends when VMAF on the GPU fails, after which FFmpeg's
// libvmaf calculates it, starts with this.
inline constexpr std::string_view vmaf_gpu_failed = "VMAF on the GPU failed";

// The status of a GPU task whose `metrics` failed beside other GPU tasks and run again on their own (gpu_retry_alone),
// once the others finish where it `waits` for them.
RunStatus gpu_retry_alone_status(const std::vector<std::string>& metrics, bool waits);

// What a run needs to know about this PC, found once.
struct RunEnvironment {
    std::string ffmpeg;          // the program
    std::string ffmpeg_version;  // "9.0.1", or "unknown"
    std::string ffmpeg_build;    // "9.1-full_build-www.gyan.dev" (ToolStatus::build), or ""
    std::string ffprobe;         // the program, which reads a stream's configuration for the app's decoders
    DecodingCapabilities decoding;
    unsigned cores = 1;          // libvmaf's threads for "Auto"
};

// Throws VmafRunError when the two videos' timelines do not allow a
// comparison (geometry.h's pair_problem).
void validate_video_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options);

// Throws VmafRunError when the two pictures are different shapes after
// cropping: scaling one to the other would stretch it, and the score would
// look like any other while meaning nothing.
void validate_display_geometry(const VideoInfo& source, const VideoInfo& distorted,
                               const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop);

// The frames a run of `options` compares and decodes (frame_range.h), the
// range's seconds counted at `source`'s frame rate, as CVVDP counts them:
// VMAF and XPSNR look at the frames around the one they score.
FrameRange run_range(const VmafOptions& options, const VideoInfo& source);
// The same where a pass's metrics look around (`looks_around`) or not, whatever `options` asks for.
FrameRange run_range(const VmafOptions& options, const VideoInfo& source, bool looks_around);

// How many frames a run compares (to the shorter video's end, within the
// range): the result's compared frames. An estimate, at `reference`'s frame
// rate.
long long estimate_total_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);

// How many frames FFmpeg passes for it (with those its metrics look at
// around the range), which sizes the progress.
long long estimate_decoded_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);

// Why `compared` frames, counted like `expected` from frame `first_frame`,
// are too few to stand for the video (one of the two was cut short), or
// nothing.
std::optional<std::string> short_comparison(long long expected, long long compared, long long first_frame,
                                            double fps, int step);

// Whether a video whose last frame ends at `last_end` (last_frame_end) runs
// to `stated_end`, where its stated length ends on the same timeline
// (length_counts_from): within half a second, or two frames at `fps`. Not
// known (no `last_end`, or no end): no.
bool runs_to_its_length(std::optional<double> last_end, double stated_end, double fps);

// Why `compared` pairs from frame `first_frame` (counted as short_comparison
// counts them) are too few for the frames the videos' files hold, where
// they state them (trusted_frame_count): `source_frames`, and
// `test_frames` unless `has_test` is false (a resolution test, made from the
// reference). The pairs, from the first, end with the video that runs out
// first (the test video's frames moved by `test_shift`, FrameRange::
// test_shift): fewer than that, and a decoder gave no picture for some
// frames the file holds, a damaged file. Nothing where they are enough, or
// a count is not stated.
std::optional<std::string> short_of_its_frames(long long compared, long long first_frame, double fps, int step,
                                               long long test_shift, std::optional<long long> source_frames,
                                               std::optional<long long> test_frames, bool has_test);

// Whether a run of `options` compares `source` and `distorted` to their
// ends (geometry.h's compares_to_the_end): no range, or with leads only the
// range pair_setup gives them. A lead alone makes the reference's range
// start at it. Such a run gets a frame pairing's verdict (frame_pairing.h),
// leads or not.
bool compares_to_the_end(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted);

// short_of_its_videos' decision, its reads of the files given: `stated_frames(test)`, the count a file states
// (trusted_frame_count), `runs_to_its_end(test)`, whether its last frame comes at its stated end (nothing: not
// known, its probe read nothing). A shortfall against counts both files state is the damaged-file refusal
// whatever the ends say; without one, only a video read to end early is cut short (short_comparison's reason),
// and the rest gaps (nothing).
struct ShortRunChecks {
    std::function<std::optional<long long>(bool test)> stated_frames;
    std::function<std::optional<bool>(bool test)> runs_to_its_end;
};
std::optional<std::string> short_run_reason(long long expected, long long compared, long long first_frame, double fps,
                                            int step, const FrameRange& range, bool to_the_end, bool has_test,
                                            const ShortRunChecks& checks);

// short_comparison, for a run of `range` of `source` and, unless null,
// `distorted`: where `to_the_end` (compares_to_the_end), unless both run to
// their stated lengths (last_frame_end, read only when the run is short; one
// whose last frame could not be read is not taken for short).
// Then the frames missing are gaps in their timestamps, a variable frame
// rate (an encode that dropped frames, or kept a source's gaps), not an end
// cut off: the run stands, and its frame pairing (frame_pairing.h) says
// whether its pairs are in step. Estimated from the length, such a video's
// frames are too many: Matroska states no count. Before that, where the
// frames both files state they hold are more than were compared
// (short_of_its_frames): a damaged file, whose decoder gave no picture for
// some, refused whatever its end looks like (short_run_reason). Where a file
// states no count it is not read through here: the frame pairing's count
// (with Settings::check_frame_counts) tells after the run.
std::optional<std::string> short_of_its_videos(long long expected, long long compared, long long first_frame,
                                               double fps, int step, const FrameRange& range, bool to_the_end,
                                               const VideoInfo& source, const VideoInfo* distorted,
                                               const std::string& ffprobe, const CancelToken& cancel);

// Whether an FFmpeg that wrote frames into a pipe of the app's ended because
// a write into it failed under heavy load: on Windows, which refuses writes
// into a full pipe, its exit code, -22, and its output's word that writing
// had failed; on macOS and Linux, its muxer's word that a write failed with
// "No buffer space available" (ENOBUFS, from the socket-pair pipe).
bool refused_frame_write(int exit_code, std::string_view ffmpeg_errors);

// How an FFmpeg of a run ended.
struct FfmpegOutcome {
    int exit_code = 0;
    std::string errors;
    std::size_t command = 0;  // which of the run's commands it is
};

// Runs two FFmpegs side by side, each decoding one video into a pipe of the
// app's: the first reports the progress (none without `on_progress`), and
// one that fails ends the other. Returns the outcome of the first to fail of
// those whose pipe the app did not close (`closed_by_app`, by command), else
// of the first to fail, or the first's. `take_descriptors` gives what a
// command inherits, asked as it starts: a command that never starts leaves
// its pipe to be closed by its owner. Throws Cancelled, platform::ProcessError
// when one cannot start, and VideoSizeChanged when one rebuilt its filters,
// naming its video of `videos`, the one each command decodes (both are ended
// then).
FfmpegOutcome run_ffmpeg_pair(const std::vector<std::vector<std::string>>& commands,
                              const std::vector<std::filesystem::path>& videos,
                              const std::function<std::vector<int>(std::size_t)>& take_descriptors,
                              const std::function<bool(std::size_t)>& closed_by_app, long long total_frames,
                              const ProgressCallback& on_progress, const CancelToken& cancel,
                              const std::filesystem::path& folder);

// Whether the app may score PSNR, SSIM and XPSNR itself: its libvmaf is
// bundled, and the environment variable VML_CPU_METRICS does not send them
// to FFmpeg ("ffmpeg").
bool cpu_metrics_in_app();

// Whether `key` is PSNR, SSIM, XPSNR, PSNR YUV or SSIM YUV: the metrics the
// app scores itself with libvmaf's CPU extractors, where the GPU scores the
// others (VMAF, NEG and VMAF v1); FFmpeg's filters score the first three
// otherwise, and the 6:1:1 two not at all.
bool is_cpu_metric(std::string_view key);

// Whether the CPU metrics `keys` are scored on every frame whatever the GPU's
// metrics subsample: XPSNR alone, as run_cpu_metrics scores it. They cannot
// share a pass that scores fewer frames.
bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample);

// Whether a run of VMAF on the GPU and PSNR, SSIM and XPSNR in the app should
// score both from one decode of each video (plan_tasks's share_decode): when
// the app scores those (cpu_metrics_in_app) and a second decode of the videos
// would cost about as much again: either video decoded on the CPU (GPU
// decoding off, no GPU decoder for it on this PC, or film grain only the
// app's decoder adds), or both on a GPU whose decoder the two parts would
// share and which sets the pace at 4K (RTX 5090, a 4K HEVC remux against itself:
// VMAF and NEG 267 frames a second with the decoder 90% busy, with PSNR beside
// them in a task of its own 150). On this PC's decoders (`capabilities`,
// DecodingCapabilities::remembered).
bool shares_decode(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                   const DecodingCapabilities& capabilities);

// The filter graph of a comparison: each video downloaded from its GPU
// decoder if need be, cropped, converted and scaled to the compared size,
// its frames numbered, then libvmaf and xpsnr. With XPSNR beside libvmaf's
// metrics there are two graphs, one per line, each run on a thread of its
// own. `model` is the model= value (by its bare file name for a file);
// `cores` decides libvmaf's threads for "Auto".
std::string build_filtergraph(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
                              const HardwareDecoding& decoding, const std::string& log_name, const std::string& model,
                              const std::optional<std::string>& xpsnr_log_name, unsigned cores);

// FFmpeg's options before each video's -i (VideoInfo::decode_options): a
// raw stream's frame rate, its film grain left out. Or, for a video whose
// pictures the app feeds (grain_feed.h), its whole input in the file's place:
// rawvideo's options, "-i" and the pipe's path (PictureFeed::input_arguments).
struct InputOptions {
    std::vector<std::string> distorted;
    std::vector<std::string> source;
    std::optional<std::vector<std::string>> distorted_fed;
    std::optional<std::vector<std::string>> source_fed;
};

// FFmpeg's command for a filter graph, the test video first.
std::vector<std::string> build_ffmpeg_command(const std::string& ffmpeg, const std::filesystem::path& distorted,
                                              const std::filesystem::path& source, const std::string& filtergraph,
                                              const HardwareDecoding& decoding, const InputOptions& inputs = {});

// The filter graph of a resolution test (VmafOptions::resample_test), which
// has a single input: the source is decoded once and split into an
// untouched reference and a test video, which is scaled down to the target
// width (keeping the source's shape) and back up to the source's own size.
// `hwaccel` is the source's decoder.
std::string build_resample_filtergraph(const VideoInfo& source, const VmafOptions& options,
                                       const std::optional<CropBox>& source_crop,
                                       const std::optional<std::string>& hwaccel, const std::string& log_name,
                                       const std::string& model, const std::optional<std::string>& xpsnr_log_name,
                                       unsigned cores);

// FFmpeg's command for a resolution test's filter graph; `source_options`
// go before the source's -i, or `source_fed` is its whole input (as
// InputOptions' fed inputs).
std::vector<std::string> build_resample_command(const std::string& ffmpeg, const std::filesystem::path& source,
                                                const std::string& filtergraph,
                                                const std::optional<std::string>& hwaccel,
                                                const std::vector<std::string>& source_options = {},
                                                const std::optional<std::vector<std::string>>& source_fed = {});

// For VMAF on the GPU, the filter graph of each video's own FFmpeg (the test
// video's, then the source's): its chain as build_filtergraph's, giving its
// frames as [vmaf_dist] or [vmaf_ref], which the app pairs itself.
std::pair<std::string, std::string> build_stream_graphs(const VideoInfo& source, const VideoInfo& distorted,
                                                        const VmafOptions& options,
                                                        const std::optional<CropBox>& source_crop,
                                                        const std::optional<CropBox>& distorted_crop,
                                                        const HardwareDecoding& decoding);

// The two FFmpeg commands of VMAF on the GPU, the test video's first: each
// decodes its video, runs its graph (build_stream_graphs) and writes it to
// its outputs (GpuAttempt::output_args).
std::vector<std::vector<std::string>> build_stream_commands(
    const std::string& ffmpeg, const std::filesystem::path& distorted, const std::filesystem::path& source,
    const std::pair<std::string, std::string>& graphs, const HardwareDecoding& decoding,
    const std::pair<std::vector<std::string>, std::vector<std::string>>& outputs, const InputOptions& inputs = {});

// The per-frame scores in libvmaf's JSON log, and XPSNR's from the xpsnr
// filter's stats file when there is one, timed at `fps`.
FrameScores parse_libvmaf_log(const std::filesystem::path& log, double fps,
                              const std::optional<std::filesystem::path>& xpsnr_log);

// The child's side of a run's scoring in a process of its own (isolated.h):
// VMAF, NEG and VMAF v1 on the GPU, or PSNR, SSIM and XPSNR in the app, as
// the plan in `request` says. Scores the run `request` describes, sending
// its progress and statuses, leaves the scores in a file in `folder`, and
// returns what the parent needs to read them.
nlohmann::json scoring_task(const nlohmann::json& request, const std::filesystem::path& folder);

// Whether metric `key` follows VMAF's place when VMAF is set to the GPU: CAMBI, CIEDE2000, MS-SSIM, MS-SSIM YUV
// (engine_takes_cpu_metric), VMAF YUV with its U and V, and HDR VMAF's features go to the Vulkan engine with it where the engine scores VMAF, and stay on the CPU
// otherwise.
bool follows_vulkan_engine(std::string_view key);

// Where the metrics that follow VMAF's place (follows_vulkan_engine) run when VMAF is set to the GPU: on the Vulkan
// engine's GPU where the engine scores VMAF here, else on the CPU. Where VMAF is libvmaf's CUDA code, or the
// engine's check failed, the engine is not trusted on that GPU.
struct EnginePlace {
    bool on_engine = false;
    int device = -1;  // the engine's GPU (Vulkan's number), -1 where the check named none
};

// The place the GPU's check (gpu_vmaf_backend) gives them, asked under `cancel`.
EnginePlace engine_place(const CancelToken& cancel);

// Compares two videos and returns the result, with every requested metric's
// scores: VMAF, NEG and VMAF v1 on the GPU when they are the run's only
// metrics and the GPU can score them (scores_on_gpu); PSNR, SSIM and XPSNR
// in the app when they are its only metrics; with FFmpeg's metric filters
// otherwise or when that fails. The GPU's and the app's parts run in a process of their
// own where a program to run them is set (isolated.h). A video whose
// picture size changes partway through is scored at one size: the run is
// made again with it marked when FFmpeg rebuilds its filters
// (size_changes.h). Throws VmafRunError when the run fails, and Cancelled.
// `result_distorted_path` is the path the result carries for the test video
// (by default, its own). `engine` is the place the run's plan gave the metrics
// that follow VMAF's (GpuAnswers::engine), so that they are scored where the
// plan counted them; without one, the GPU's check is asked.
ComparisonResult run_vmaf(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                          VmafOptions options, const ProgressCallback& on_progress, const StatusCallback& on_status,
                          const CancelToken& cancel,
                          const std::optional<std::filesystem::path>& result_distorted_path = std::nullopt,
                          const std::optional<EnginePlace>& engine = std::nullopt);

// A made-up path that stands for a resolution test's test video, which has
// no file of its own (the Python app's synthetic_resample_distorted_path):
// the target and its scaling algorithm (but the default one) are in the
// name, so that two tests of one source are not taken for the same
// comparison.
std::filesystem::path synthetic_resample_distorted_path(const std::filesystem::path& source,
                                                        const ResampleTarget& target);

// Why a resolution test calculates no HDR VMAF: its test video is made in
// FFmpeg's filters, which HDR VMAF's conversion is not part of.
inline constexpr const char* hdr_vmaf_in_resolution_tests = "HDR VMAF is not calculated in resolution tests";

// Runs a resolution test (VmafOptions::resample_test): the source scaled
// down to the target width and back up to its own size, compared with the
// untouched source: VMAF on the GPU where it is placed there, else on the CPU
// in the app, and FFmpeg's metric filters where neither can. It needs only
// the source.
// Throws VmafRunError when the run fails, and Cancelled.
ComparisonResult run_resample_test(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel);

}  // namespace vml

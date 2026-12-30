// Run progress, status reporting (serialized as JSON across child processes),
// and fallback notes.
#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

class GpuDecodeFailedError;  // decode_errors.h

// Called with (frames done, frames expected).
using ProgressCallback = std::function<void(long long, long long)>;

// Expected total frame count for an in-progress report: `whole` while below it,
// `whole + 1` at `done == whole` (since the stream may still have more frames),
// and 0 (unknown) once past `whole`. Reporting equal `done` and `whole` is
// reserved for the final completion callback sent by every scorer.
inline long long whole_so_far(long long done, long long whole) {
    return done < whole ? whole : done == whole ? whole + 1 : 0;
}

// Combines progress from `parts` sequential passes into a single continuous
// progress callback. Each part continues from the frame count reached by the
// previous one and estimates the remaining parts as matching its length. Keep
// alive until the last part finishes.
class PartsInSequence {
public:
    PartsInSequence(ProgressCallback on_progress, int parts) : on_progress_(std::move(on_progress)), left_(parts + 1) {}
    PartsInSequence(const PartsInSequence&) = delete;
    PartsInSequence& operator=(const PartsInSequence&) = delete;

    // Returns the progress callback for the next sequential part (after the previous one ends).
    ProgressCallback next();

private:
    const ProgressCallback on_progress_;
    int left_;                           // remaining parts including the currently running one
    std::atomic<long long> reached_{0};  // highest frame count reported across threads
};

// Pre-frame-counting activity shown in the UI until the next status arrives.
enum class Activity {
    none,        // starting up (no dedicated activity label)
    black_bars,  // detecting black bars (DetectionStatus)
    waiting,     // waiting for other GPU tasks on this video to finish (gpu_retry_alone_status)
};

// Reason a task restarts its metrics or moves them elsewhere. Shown until the
// first frames are counted (JobRun::report_status); detailed cause text goes to
// the log and the video's fallback note.
enum class Restart {
    none,
    other_decoder,  // planned decoder failed; switching to another decoder
    decoding,       // re-decoding with the same decoders (from start or at a new frame size)
    read_problem,   // video could not be read to the end; retrying the same path
    low_memory,     // metrics did not fit in memory together; splitting into two passes
    gpu_error,      // GPU scoring failed; retrying on GPU or falling back to CPU
    no_gpu,         // no usable GPU or GPU check failed; falling back to CPU
    error,          // other failure; retrying via an alternate path
};

// Classification of a RunStatus (handled by JobRun::report_status and take_child_status).
enum class StatusKind {
    step,  // normal progress step
    // GPU VMAF or its preflight check failed (MetricTask::fallbacks); CPU takes over.
    gpu_vmaf_failed,
    // GPU perceptual metrics (SSIMULACRA2, Butteraugli, CVVDP) or Vship preflight failed;
    // falls back to stock Vship 5.1.2 or CPU within the same task.
    gpu_vship_failed,
    // Serialized as integer values across processes: append new values only at the end.
    // A GPU video decoder failed (distrust_gpu_decoding); propagates to the parent process.
    // Logged, not displayed as a UI step (JobRun::report_status).
    gpu_decoder_failed,
    // Video is scored with CPU decoding because GPU decoding was disabled for this run
    // (gpu_decoding_off_status). Recorded as a fallback note.
    gpu_decoding_off,
    // vvdec-vulkan is about to open. Attribute a crash to this attempt, not a successful decode.
    vvdec_used,
    // vvdec-vulkan failed or crashed and is disabled for the rest of the run (turn_off_vvdec).
    // Logged only.
    vvdec_off,
    // Reasons why the decode plan left video(s) on CPU (decoding_why_status). Stored for
    // results JSON (JobRun::report_status); neither logged nor shown.
    decoding_why,
    // Lists which metrics of a CPU scorer actually run on the GPU (GpuMetricsReport; encoded
    // by metrics_on_gpu_text) so MetricState::place marks them as GPU metrics. Logged by the
    // scorer itself, so neither logged nor shown here.
    metrics_on_gpu,
    // Built-in decoder failed or refused a video (decoding_failed_status); pass fell back to
    // FFmpeg or CPU VVdeC. Recorded as a fallback note (fallback_note_code).
    decoder_fallback,
    // A GPU task that failed concurrently with other GPU tasks is retrying alone
    // (gpu_retry_alone_status); resets its frame count (JobRun::report_status). Not a fallback.
    gpu_retry_alone,
    // Built-in decoders refused a pair with repeated packet timestamps (note_app_decoding_refused;
    // text has source and test paths on separate lines). Propagates to parent so later passes
    // use FFmpeg directly. Not shown as a step.
    app_decoding_refused,
    // Records which videos FFmpeg decoded on the GPU for the just-completed scores
    // (note_ffmpeg_gpu_decoding), so those scores can be invalidated if GPU decoding is later
    // found broken. Neither logged nor shown.
    ffmpeg_gpu_decoding,
    // Sub-progress for `counting` metrics running alongside slower metrics in the same task
    // (SlowerProgress). Sent in-process only; not logged.
    part_counts,
    // FFmpeg's Vulkan ProRes decoder failed or crashed and is disabled for the rest of the run
    // (turn_off_vulkan_prores). Logged only.
    vulkan_prores_off,
    // An asynchronous picture feed has opened vvdec-vulkan. Only the named side changes.
    vvdec_feed_opened,
};

// Serializes/deserializes StatusKind::metrics_on_gpu payloads
// (e.g. "psnr,cambi,ciede2000;cambi,ciede2000" for all metrics and the GPU subset).
std::string metrics_on_gpu_text(const std::vector<std::string>& metrics, const std::vector<std::string>& on_gpu);
std::pair<std::vector<std::string>, std::vector<std::string>> metrics_on_gpu_from(std::string_view text);

// True if `kind` indicates a GPU scoring or GPU decoding fallback recorded as a
// fallback note in CLI output and the GUI video row.
inline bool is_gpu_fallback(StatusKind kind) {
    return kind == StatusKind::gpu_vmaf_failed || kind == StatusKind::gpu_vship_failed ||
           kind == StatusKind::gpu_decoding_off;
}

// Formats fallback status text as a completed note by stripping any trailing ellipsis.
std::string fallback_note(const std::string& status_text);

// Returns the machine-readable fallback note code for `kind`:
// "gpu_fallback" for GPU route/decode fallbacks, "decoder_fallback" for
// built-in decoder fallbacks, or nullopt for non-fallback statuses.
std::optional<std::string> fallback_note_code(StatusKind kind);

// Fallback mechanism used when a GPU route or decoder failed.
enum class Backup {
    cpu_after_gpu_error,  // metrics fell back to CPU after a GPU error
    cpu_without_gpu,      // metrics ran on CPU because the GPU check failed upfront
    gpu_another_way,      // metrics fell back to stock Vship 5.1.2 on the GPU
    other_decoder,        // switched to another decoder (primary failed or unsupported)
    cpu_decoding,         // decoded on CPU because GPU decoding failed earlier
};
// Structured fallback details formatted by format_fallback_note() (video_words.h):
// affected metrics (empty for decoder fallbacks) and optional English cause.
struct BackupUsed {
    Backup what = Backup::cpu_after_gpu_error;
    std::vector<std::string> metrics{};
    std::string reason{};
    bool operator==(const BackupUsed&) const = default;
};

// Progress of a non-scoring step (such as black-bar detection): `done` of `total`
// items and optional estimated seconds remaining.
struct StepProgress {
    long long done = 0;
    long long total = 0;
    std::optional<double> seconds_left{};
    bool operator==(const StepProgress&) const = default;
};

// Status update emitted during a run. `text` is English for logs and fallback
// notes; live UI labels are generated from the structured fields (video_words.h).
struct RunStatus {
    std::string text;
    StatusKind kind = StatusKind::step;
    Activity activity = Activity::none;
    Restart restart = Restart::none;
    // Active decode plan associated with this status.
    std::optional<HardwareDecoding> decoding{};
    // Reasons for software decoding (for StatusKind::decoding_why).
    SoftwareDecodingWhy decoding_why{};
    // Optional step progress (total == 0 means unknown).
    std::optional<StepProgress> progress{};
    // For `restart`: affected metrics (empty means all metrics in the task) and those moving to CPU.
    std::vector<std::string> restarting{};
    std::vector<std::string> to_cpu{};
    // Metrics tracked by StatusKind::part_counts.
    std::vector<std::string> counting{};
    // Structured fallback details when fallback_note_code(kind) is set.
    std::optional<BackupUsed> backup{};
};
using StatusCallback = std::function<void(const RunStatus&)>;

// Translate a successfully opened in-app decoder to the names used by decode plans and reports.
std::optional<std::string> opened_decoder(std::string_view backend);
RunStatus vvdec_opening_status();

// Fallback note attached to a video's results: machine-readable `code` and
// English `text` for CLI JSON, plus structured `backup` for localized UI text.
struct FallbackNote {
    std::string code{};
    std::string text;
    BackupUsed backup{};
    bool operator==(const FallbackNote&) const = default;
};
// Extracts a FallbackNote from `status`, or nullopt if it is not a fallback status.
std::optional<FallbackNote> note_of(const RunStatus& status);

// Estimates remaining seconds for a step that completed `done` of `total` items
// in `elapsed` seconds, or nullopt if none are done yet.
std::optional<double> step_seconds_left(double elapsed, long long done, long long total);

// RAII reporter for black-bar detection. Emits `step` for the log, then polls
// `detection_progress` for `videos` at 4 Hz on a background thread and emits
// Activity::black_bars updates when completed previews or whole seconds left
// change (so fast cached lookups emit nothing). On destruction, emits a closing
// status if any activity update was sent; destroy before emitting the next step.
// No-op when `on_status` is empty.
class DetectionStatus {
public:
    static std::optional<DetectionStatus> for_crop(const StatusCallback& on_status, CropMode mode,
                                                   const VideoInfo& source, const VideoInfo* distorted = nullptr,
                                                   std::string_view ending = "...");
    DetectionStatus(const StatusCallback& on_status, std::string step, std::vector<std::filesystem::path> videos);
    ~DetectionStatus();
    DetectionStatus(const DetectionStatus&) = delete;
    DetectionStatus& operator=(const DetectionStatus&) = delete;

private:
    struct Ticker;
    std::unique_ptr<Ticker> ticker_;
};

// Builds a status describing a decoding step, e.g.
// "Running ffmpeg (GPU decode: source NVIDIA GPU, test CPU)...".
RunStatus decoding_status(const std::string& doing, const HardwareDecoding& decoding, Restart restart = Restart::none,
                          std::string_view ending = "...");

// Builds a StatusKind::decoding_why status recording why `plan` left either
// video on CPU (including mid-stream resolution changes).
RunStatus decoding_why_status(const HardwareDecoding& plan, const VideoInfo& source, const VideoInfo& distorted);

// Serializes/deserializes a RunStatus for isolated child-process IPC (isolated.h).
nlohmann::json status_json(const RunStatus& status);
RunStatus status_from_json(const nlohmann::json& json);

// Serializes/deserializes a HardwareDecoding plan (hwaccel name or null).
// decoding_from() applies decoding_now() so disabled Vulkan decoders stay off.
nlohmann::json decoding_json(const HardwareDecoding& decoding);
// Adjusts `decoding` for current runtime state (e.g. moving ProRes to CPU if Vulkan ProRes is disabled).
HardwareDecoding decoding_now(HardwareDecoding decoding);
HardwareDecoding decoding_from(const nlohmann::json& text);

// If `error` was a GPU decoder failure, disables GPU decoding for this run
// (distrust_gpu_decoding) and emits StatusKind::gpu_decoder_failed so a parent
// process disables it as well.
void distrust_failed_decoder(const GpuDecodeFailedError& error, const StatusCallback& on_status);

// Emits StatusKind::ffmpeg_gpu_decoding after a pass succeeds, recording which
// videos FFmpeg decoded on the GPU.
void note_ffmpeg_gpu_decoding(const HardwareDecoding& decoding, const StatusCallback& on_status);

// Disables vvdec-vulkan for the rest of the run (turn_off_vvdec_vulkan) and
// emits StatusKind::vvdec_off to propagate to the parent process. Other GPU
// decoders remain trusted.
void turn_off_vvdec(const std::string& reason, const StatusCallback& on_status);

// Same as turn_off_vvdec() for FFmpeg's Vulkan ProRes decoder.
void turn_off_vulkan_prores(const std::string& reason, const StatusCallback& on_status);

// Processes a child-process RunStatus in the parent before forwarding to `on_status`:
// applies gpu_decoder_failed, vvdec_off, and vulkan_prores_off locally, and sets
// `vvdec_used` when StatusKind::vvdec_used arrives (so a failed pass can retry without it).
void take_child_status(const RunStatus& status, const StatusCallback& on_status, bool& vvdec_used);

// Sends/receives progress and status messages over isolated child-process IPC
// (send_isolated_message / take_child_status).
void send_child_progress(long long done, long long whole);
void send_child_status(const RunStatus& status);
void take_child_report(const nlohmann::json& message, const ProgressCallback& on_progress,
                       const StatusCallback& on_status, bool& vvdec_used);

// Copies `options` for a child process, propagating disabled vvdec-vulkan state.
VmafOptions child_options(VmafOptions options);

// Builds the fallback status when GPU decoding was disabled earlier in the run.
// Uses a single text from the first failure so it is reported once per video.
RunStatus gpu_decoding_off_status(const std::string& reason, Restart restart);
// Builds the fallback status when a built-in decoder failed and switched to `instead` (e.g. "through FFmpeg").
RunStatus other_decoder_status(const GpuDecodeFailedError& error, std::string_view instead);
// Builds a Restart::decoding status when re-decoding with the same decoders for `reason`.
RunStatus decoding_again_status(const std::string& reason);

// Prefix of the status emitted when GPU VMAF fails and falls back to FFmpeg libvmaf.
inline constexpr std::string_view vmaf_gpu_failed = "VMAF on the GPU failed";

// Builds a gpu_retry_alone status when `metrics` failed alongside other GPU
// tasks and will retry alone (waiting for the others to finish if `waits`).
RunStatus gpu_retry_alone_status(const std::vector<std::string>& metrics, bool waits);

// Builds a low-memory restart status when metrics must be split into two passes.
RunStatus low_memory_status(const std::string& reason);

}  // namespace vml

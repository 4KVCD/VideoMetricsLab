// What a run says of itself as it goes: its progress, its statuses (text and kind,
// kept as JSON across a child process), and the notes on what fell back.
#pragma once

#include <nlohmann/json.hpp>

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

// Where each video is decoded, in a process's request or status (an hwaccel, null for none), and back.
nlohmann::json decoding_json(const HardwareDecoding& decoding);
HardwareDecoding decoding_from(const nlohmann::json& text);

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

// What a pass in a process of its own reports as it goes, its progress and its statuses: sent there
// (send_isolated_message), and a message of it taken in here (a status by take_child_status).
void send_child_progress(long long done, long long whole, double fps);
void send_child_status(const RunStatus& status);
void take_child_report(const nlohmann::json& message, const ProgressCallback& on_progress,
                       const StatusCallback& on_status, bool& vvdec_used);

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

}  // namespace vml

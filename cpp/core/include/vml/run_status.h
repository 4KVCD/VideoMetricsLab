// What a run says of itself as it goes: its progress, its statuses (text and kind,
// kept as JSON across a child process), and the notes on what fell back.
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

// Called with (frames done, frames expected, frames per second).
using ProgressCallback = std::function<void(long long, long long, double)>;

// The frames expected, for a report made while more may come: `whole`; one more than it as the last of them comes, which
// may not be the videos' last; 0 (not known) once the videos have gone on past it, as their lengths promised fewer. A
// report whose two counts are equal so says one thing only: the last frame is in, and the last scores are put together.
// Every scorer sends that one at its end.
inline long long whole_so_far(long long done, long long whole) {
    return done < whole ? whole : done == whole ? whole + 1 : 0;
}

// The progress of `parts` runs one after the other, as one run's: each counts on from the frames the one before reached,
// and the rest are expected to take as many frames as it. Kept until the last has ended.
class PartsInSequence {
public:
    PartsInSequence(ProgressCallback on_progress, int parts) : on_progress_(std::move(on_progress)), left_(parts + 1) {}
    PartsInSequence(const PartsInSequence&) = delete;
    PartsInSequence& operator=(const PartsInSequence&) = delete;

    // The callback of the part that begins now, the one before having ended.
    ProgressCallback next();

private:
    const ProgressCallback on_progress_;
    int left_;                           // the parts that have not ended, the one that runs included
    std::atomic<long long> reached_{0};  // the frames reported, by any thread
};

// What a task does before it counts frames, for what is shown of it: of the status that says it, until the next status.
enum class Activity {
    none,        // nothing with words of its own: it is starting
    black_bars,  // the videos' black bars are looked for (DetectionStatus)
    waiting,     // it waits for the video's other GPU tasks to end (gpu_retry_alone_status)
};

// Why a task starts its metrics again, or elsewhere: shown from the status that says it until the
// first frames are counted (JobRun::report_status), as the statuses between say nothing of it. What exactly went
// wrong is in the status's text, for the log and the video's note.
enum class Restart {
    none,
    other_decoder,  // a video could not be decoded as planned: another decoder takes it
    decoding,       // the videos are decoded again, by the same decoders: from their start, or at a new picture size
    read_problem,   // a video could not be read to its end: the same way again
    low_memory,     // its metrics did not fit in memory together: in two parts
    gpu_error,      // the GPU failed its metrics: again there, or on the CPU
    no_gpu,         // no GPU can take its metrics, or its check failed for them: they start on the CPU
    error,          // any other failure: calculated another way
};

// What a status is, for the run (JobRun::report_status, take_child_status).
enum class StatusKind {
    step,  // a step of the run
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
    // metrics in the video's state (MetricState::place). The scorer logs it
    // itself, so it is neither logged nor shown.
    metrics_on_gpu,
    // The app's own decoder failed or refused a video (decoding_failed_status), and the pass decodes it another
    // way: through FFmpeg, or VVC with the app's VVdeC on the CPU. A note of the video's (fallback_note_code).
    decoder_fallback,
    // A GPU task that failed beside others runs again on its own (gpu_retry_alone_status): its count begins again
    // (JobRun::report_status). Not a fallback.
    gpu_retry_alone,
    // The app's decoders can't take a pair whose packets repeat timestamps (note_app_decoding_refused; the text
    // is the source's path and the test video's, a line each): sent from a process of its own so that the run's
    // process, and its later passes, decode the pair through FFmpeg at once. Not shown as a step.
    app_decoding_refused,
    // Which videos FFmpeg decoded on the GPU for the scores just made (note_ffmpeg_gpu_decoding): unlike the app's own
    // decoders it does not notice wrong pictures, so that the scores count no more once the GPU's decoding is found
    // wrong. Neither logged nor shown.
    ffmpeg_gpu_decoding,
    // How far the metrics `counting` are, that are calculated beside others of their task (SlowerProgress), whose one
    // count is that of those behind: `progress`'s done and total. Sent within the run's process, and not logged.
    part_counts,
    // FFmpeg's Vulkan decoder of ProRes refused, failed or crashed and is off for the rest of the run
    // (turn_off_vulkan_prores; the text is why): logged, not shown as a step.
    vulkan_prores_off,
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

// What was done instead where a GPU or a decoder failed a video's metrics.
enum class Backup {
    cpu_after_gpu_error,  // the metrics were calculated on the CPU
    cpu_without_gpu,      // the same, as the GPU's check failed before they began
    gpu_another_way,      // the metrics were calculated on the GPU by stock Vship 5.1.2
    other_decoder,        // another decoder decoded the videos: theirs failed, or does not take them
    cpu_decoding,         // the videos were decoded on the CPU, as the GPU's decoding was found wrong
};
// One such, for its words (video_words.h's backup_words): which metrics (none for the decoders'), and what the engine
// says of the cause, in English (empty: not known).
struct BackupUsed {
    Backup what = Backup::cpu_after_gpu_error;
    std::vector<std::string> metrics{};
    std::string reason{};
    bool operator==(const BackupUsed&) const = default;
};

// How far a step is, where it says so (the black bars' detection,
// DetectionStatus): `done` of `total`, and the seconds it has left once
// they can be told.
struct StepProgress {
    long long done = 0;
    long long total = 0;
    std::optional<double> seconds_left{};
    bool operator==(const StepProgress&) const = default;
};

// A run's status. Its text is English for the log (and the video's note, where fallback_note_code gives it one): no
// part of it is shown of a running video, whose words are made from its state alone (video_words.h).
struct RunStatus {
    std::string text;
    StatusKind kind = StatusKind::step;
    Activity activity = Activity::none;
    Restart restart = Restart::none;
    // The decode plan the text names, for where the videos are said to be decoded.
    std::optional<HardwareDecoding> decoding{};
    // StatusKind::decoding_why's reasons.
    SoftwareDecodingWhy decoding_why{};
    // How far the activity is, where it says (the same text again, with new figures; a total of 0: not known).
    std::optional<StepProgress> progress{};
    // Of `restart`: the metrics it is about (none: all the task's), and those of them that go on on the CPU.
    std::vector<std::string> restarting{};
    std::vector<std::string> to_cpu{};
    // StatusKind::part_counts's metrics.
    std::vector<std::string> counting{};
    // Of a status that leaves a note (fallback_note_code): what was done instead.
    std::optional<BackupUsed> backup{};
};
using StatusCallback = std::function<void(const RunStatus&)>;

// What a fallback leaves with the video's results: its code (fallback_note_code) and its text (fallback_note) for
// programs, in the command line's JSON; and what people read, as facts.
struct FallbackNote {
    std::string code{};
    std::string text;
    BackupUsed backup{};
    bool operator==(const FallbackNote&) const = default;
};
// The note `status` makes, if it makes one.
std::optional<FallbackNote> note_of(const RunStatus& status);

// The seconds a step has left that did `done` of `total` in `elapsed` seconds, going on at that pace; none
// before the first is done.
std::optional<double> step_seconds_left(double elapsed, long long done, long long total);

// Says `step` ("Detecting black bars in ...") for the log, then, while it lives, that the black bars are checked
// (Activity::black_bars), with how far the detection of the files `videos` in this process has got
// (detection_progress): read four times a second on a thread of its own, and said when the previews done or the
// whole seconds left change, so an answer kept already, which takes milliseconds, is not said at all. A video
// seen being detected and gone since is done; one never seen is left out. Destroyed, it says the check is over,
// where it said that it went on. Destroyed before the next status is said, so that none of its comes after it.
// Nothing without `on_status`.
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

// The status of a step that decodes: `doing`, then the decode plan, then
// `ending`, as in "Running ffmpeg (GPU decode: source NVIDIA GPU, test
// CPU)...".
RunStatus decoding_status(const std::string& doing, const HardwareDecoding& decoding, Restart restart = Restart::none,
                          std::string_view ending = "...");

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

// Where each video is decoded, in a process's request or status (an hwaccel, null for none), and back: without
// FFmpeg's Vulkan decoder once it is off here (decoding_now).
nlohmann::json decoding_json(const HardwareDecoding& decoding);
// `decoding` as it is now: ProRes on the CPU once its Vulkan decoder was turned off in this run.
HardwareDecoding decoding_now(HardwareDecoding decoding);
HardwareDecoding decoding_from(const nlohmann::json& text);

// Where a GPU's decoder failed (error.gpu_decoder()): the GPU's video decoding
// is not trusted again in this run (distrust_gpu_decoding), and a
// gpu_decoder_failed status says so, which trips the run's process too where
// this runs in a process of its own.
void distrust_failed_decoder(const GpuDecodeFailedError& error, const StatusCallback& on_status);

// Says which videos FFmpeg decoded on the GPU (StatusKind::ffmpeg_gpu_decoding), once an attempt has given its scores:
// one that failed and was made again in software leaves none.
void note_ffmpeg_gpu_decoding(const HardwareDecoding& decoding, const StatusCallback& on_status);

// vvdec-vulkan refused, failed or crashed (`reason`): it is turned off for the rest of the run
// (turn_off_vvdec_vulkan), and a vvdec_off status says so, which turns it off in the run's process too where this
// runs in a process of its own. The other GPU decoders stay trusted.
void turn_off_vvdec(const std::string& reason, const StatusCallback& on_status);

// The same of FFmpeg's Vulkan decoder of ProRes (note_vulkan_prores_failed, a vulkan_prores_off status).
void turn_off_vulkan_prores(const std::string& reason, const StatusCallback& on_status);

// A status a process of its own sent, taken in by the run's process before it is passed on: a GPU decoder's failure
// (gpu_decoder_failed) and a Vulkan decoder turned off (vvdec_off, vulkan_prores_off) hold here too, and `vvdec_used` is set where the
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
// `restart`: whether the task had begun already.
RunStatus gpu_decoding_off_status(const std::string& reason, Restart restart);
// The status of a pass whose decoder failed or refused a video (`error`), decoded `instead` ("through FFmpeg"): a note
// of the video's.
RunStatus other_decoder_status(const GpuDecodeFailedError& error, std::string_view instead);
// The status of a pass that decodes its videos again by the same decoders, and why (`reason`): Restart::decoding.
RunStatus decoding_again_status(const std::string& reason);

// The status a run sends when VMAF on the GPU fails, after which FFmpeg's
// libvmaf calculates it, starts with this.
inline constexpr std::string_view vmaf_gpu_failed = "VMAF on the GPU failed";

// The status of a GPU task whose `metrics` failed beside other GPU tasks and run again on their own (gpu_retry_alone),
// once the others finish where it `waits` for them.
RunStatus gpu_retry_alone_status(const std::vector<std::string>& metrics, bool waits);

// The status of a task whose metrics do not fit in memory together (`reason`): they are scored in two passes.
RunStatus low_memory_status(const std::string& reason);

}  // namespace vml

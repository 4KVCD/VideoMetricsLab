// What a results file records of how its scores were made (issue #14), so
// that it is a complete record on its own: the run (interface, command line,
// times), the machine that scored it, and for each video its settings as
// resolved (defaults included), its black bars and what they were decided
// from, how each metric asked for came out, what each pass decoded with,
// and how long each pass took. The command line's --json and the window's
// Export results both write them with these builders.
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/task_kinds.h"
#include "vml/video.h"
#include "vml/vship.h"

namespace vml {

// One pass of a video's task as it ran: a task's metrics, or one of Vship's
// passes.
struct PassTiming {
    TaskKind task = TaskKind::ffmpeg;  // its task's (MetricTask::kind)
    std::vector<std::string> metric_keys;
    // The task's device, the CPU when the GPU's VMAF fell back to it, the GPU when it calculated all the
    // pass's metrics. Written "gpu" or "cpu" (device_text).
    Device on = Device::cpu;
    double seconds = 0.0;  // start to end, pauses included
    double paused_seconds = 0.0;
    // From its start to its first frame: black-bar detection it waited for,
    // its programs starting, the GPU's turn (all of it where it scored none;
    // unknown where it scored frames but reported none before its end).
    std::optional<double> setup_seconds;
    long long frames = 0;  // the frame pairs (CVVDP: frames) it went through
    double fps = 0.0;      // frames over the time from its first frame to its end, pauses left out; 0: none
    std::string end;       // "done", "failed" or "cancelled"
    // The decode plan the pass's statuses named last: what it was set to
    // decode each video with, after the run's own fallbacks.
    std::optional<HardwareDecoding> decode;
    SoftwareDecodingWhy decode_why;  // why each video `decode` left in software was
    std::vector<std::string> gpu_keys{};  // those of its metrics the GPU calculated (not written in documents)
    bool operator==(const PassTiming&) const = default;
};

// How a metric asked for came out of a run.
inline constexpr const char* metric_calculated = "calculated";
inline constexpr const char* metric_saved = "saved";  // taken from saved scores
inline constexpr const char* metric_failed = "failed";
inline constexpr const char* metric_cancelled = "cancelled";
inline constexpr const char* metric_not_run = "not run";
// The metric does not apply to the videos (HDR VMAF of a video that is not
// PQ): left out, not a failure.
inline constexpr const char* metric_not_applicable = "not applicable";

// The codes a why comes with when the outcome gives none (MetricOutcome::code):
// stable words for a program to act on, where the why is for a person.
inline constexpr const char* calculation_failed_code = "calculation_failed";  // failed
inline constexpr const char* not_planned_code = "not_planned";                // not run
inline constexpr const char* not_applicable_code = "not_applicable";          // not applicable

struct MetricOutcome {
    std::string status;  // one of the above
    std::string why;     // for failed, not run and not applicable
    // The why's code (docs/RESULTS_JSON.md lists them); empty: the status's
    // own (outcome_code).
    std::string code{};
    bool operator==(const MetricOutcome&) const = default;
};

// The code written beside `outcome`'s why: its own, else its status's;
// empty for an outcome with no why.
std::string outcome_code(const MetricOutcome& outcome);

// What a video's comparison was asked to do (its VmafJob's).
struct VideoSettings {
    VideoInfo source;
    VideoInfo test;
    VmafOptions options;
    std::vector<std::string> metrics;  // asked for, in order
    // Where SSIMULACRA2 and Butteraugli run.
    PerceptualBackends perceptual_backends;
    CvvdpSettings cvvdp;
};

// One video's run, as the job runner saw it (RunEvents::job_facts).
struct RunFacts {
    VideoSettings settings;
    std::string started_utc;  // when the video started (utc_text)
    double seconds = 0.0;     // from its start to its end, pauses included
    double paused_seconds = 0.0;
    std::vector<PassTiming> passes;
    // Each metric asked for, in the order asked.
    std::vector<std::pair<std::string, MetricOutcome>> metrics;
};

// The machine a run scored on.
struct MachineFacts {
    std::string os;   // platform::system_description
    std::string cpu;  // platform::cpu_model_name
    // Every GPU the Vulkan loader lists, and the one Vship's metrics run on
    // ("" when no probe has answered).
    std::vector<VulkanGpu> gpus;
    std::string vship_gpu;
    std::string ffmpeg_version;  // "9.0.1", or "unknown"
    std::string ffmpeg_build;    // "9.1-full_build-www.gyan.dev" (ToolStatus::build), or ""
    std::string ffmpeg_path;
    // The GPU its GPU metrics run on (gpu_choice.h's scoring_gpu), known
    // without a probe; where the system lists no GPU and none is chosen,
    // Vship's, else the only one Vulkan lists. Not written in a run's
    // documents: what its speeds are kept by (speed_history.h).
    std::string scoring_gpu{};
};

// This machine, as far as it is known now without waiting: the GPUs from
// the last Vship probe that answered (none before one has), and the GPU
// chosen or listed (scoring_gpu).
MachineFacts this_machine(const std::string& ffmpeg_path, const std::string& ffmpeg_version,
                          const std::string& ffmpeg_build = {});

// The program that made a run: written "cli" or "gui".
enum class UserInterface { command_line, window };

// The run a document's scores come from.
struct RunRecord {
    UserInterface user_interface = UserInterface::window;  // not 'interface': a macro in Windows' headers
    // The command line as given, for the command line's run.
    std::optional<std::vector<std::string>> command_line;
    // When it started and finished (utc_text), and how long it took, pauses
    // included and apart. The window's export may hold videos of several of
    // its runs (`runs`): the first's start, the last's end, and the runs'
    // times added up.
    std::string started_utc;
    std::string finished_utc;
    std::optional<double> wall_seconds;
    std::optional<double> paused_seconds;
    int runs = 1;
    MachineFacts machine;
};

// The document's "run", "machine" and "summary_rules" (how each metric's
// score and statistics are worked out from its frames).
void add_run_record(nlohmann::ordered_json& document, const RunRecord& record);

// A video's record, added to its entry, from its run's `facts` and its
// `result` (either may be missing):
// - "settings": every setting that changes its scores or how to read them,
//   defaults included: the metrics, the models as resolved, CVVDP's display
//   (named `cvvdp_display`, "" for a display that is no preset), each
//   metric's frame coverage, the range asked and the frames compared, the
//   frame pairing, the scaling each side had, decoding, where the metrics ran;
// - "black_bars": the mode (and the crops entered by hand), and for each video
//   the box detected, what it was decided from, whether the store already
//   had it when the video started, and the box compared (common_picture may
//   have moved it), from kept_crop_answer;
// - "metric_status", "decode_plan" and "timings".
// Each is null where the facts it comes from are missing (a saved run
// loaded); the last two also for a video that never started (its saved
// scores answered it, or the run was cancelled first). With `result`, also,
// facts or none: "whole_file" (frames_scored_of_test) and "resolution_test"
// (its target, or null), which BD-rate's import reads.
void add_video_record(nlohmann::ordered_json& entry, const RunFacts* facts, const ComparisonResult* result,
                      const std::string& cvvdp_display);

}  // namespace vml

// Run provenance records embedded in results JSON (issue #14): run metadata,
// host machine info, resolved per-video settings, black-bar provenance, metric
// outcomes, decode plans, and pass timings.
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
#include "vml/scoring_adapter.h"
#include "vml/task_kinds.h"
#include "vml/video.h"
#include "vml/vship.h"

namespace vml {

// Timing and decoder record for a single execution pass.
struct PassTiming {
    TaskKind task = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;
    Device on = Device::cpu;  // effective execution device ("gpu" or "cpu")
    double seconds = 0.0;     // wall time from start to end, including pauses
    double paused_seconds = 0.0;
    // Time from pass start to first scored frame (crop wait, startup, GPU queue);
    // nullopt if frames were scored without an intermediate progress report.
    std::optional<double> setup_seconds;
    long long frames = 0;  // frame pairs processed
    double fps = 0.0;      // active throughput from first frame to end (excluding pauses)
    std::string end;       // "done", "failed", or "cancelled"
    // Final active decode plan after any fallbacks.
    std::optional<HardwareDecoding> decode;
    SoftwareDecodingWhy decode_why;       // reasons any side remained on CPU decode
    std::vector<std::string> gpu_keys{};  // internal: metrics offloaded to GPU (omitted from JSON)
    // CLI benchmark only. Paired decoder outputs in the running scoring pipeline.
    std::optional<double> decoder_fps{};
    bool restarted = false;
    bool whole_pass_fps = false;  // Too little progress after setup to isolate steady throughput.
    ScoringAdapter adapter{};
    bool operator==(const PassTiming&) const = default;
};

// Metric outcome status strings.
inline constexpr const char* metric_calculated = "calculated";
inline constexpr const char* metric_saved = "saved";
inline constexpr const char* metric_failed = "failed";
inline constexpr const char* metric_cancelled = "cancelled";
inline constexpr const char* metric_not_run = "not run";
// Metric does not apply to this video (e.g., HDR VMAF on non-PQ); not a failure.
inline constexpr const char* metric_not_applicable = "not applicable";

// Default machine-readable codes paired with `MetricOutcome::why`.
inline constexpr const char* calculation_failed_code = "calculation_failed";
inline constexpr const char* not_planned_code = "not_planned";
inline constexpr const char* not_applicable_code = "not_applicable";

struct MetricOutcome {
    std::string status;  // one of the metric_* constants above
    std::string why;     // human-readable explanation for failed / not run / not applicable
    // Machine-readable code (docs/RESULTS_JSON.md); empty falls back to outcome_code().
    std::string code{};
    bool operator==(const MetricOutcome&) const = default;
};

// Returns `outcome.code` if set, else the default code for `outcome.status` (empty if no `why`).
std::string outcome_code(const MetricOutcome& outcome);

// Snapshot of a video comparison's requested settings (from VmafJob).
struct VideoSettings {
    VideoInfo source;
    VideoInfo test;
    VmafOptions options;
    std::vector<std::string> metrics;  // requested metric keys in order
    MetricBackends metric_backends;
    CvvdpSettings cvvdp;
};

// Per-video execution summary emitted by RunEvents::job_facts.
struct RunFacts {
    VideoSettings settings;
    std::string started_utc;  // UTC start timestamp (utc_text)
    double seconds = 0.0;     // wall time including pauses
    double paused_seconds = 0.0;
    std::vector<PassTiming> passes;
    std::vector<std::pair<std::string, MetricOutcome>> metrics;  // in requested order
};

// Host hardware and tool metadata for a run.
struct MachineFacts {
    std::string os;   // platform::system_description()
    std::string cpu;  // platform::cpu_model_name()
    std::vector<VulkanGpu> gpus;
    std::string vship_gpu;       // active Vship GPU name, or "" before probe
    std::string ffmpeg_version;  // e.g. "9.0.1", or "unknown"
    std::string ffmpeg_build;    // ToolStatus::build, or ""
    std::string ffmpeg_path;
    // Internal GPU identifier for speed_history.h (omitted from results JSON).
    std::string scoring_gpu{};
    bool apple_auto = false;  // Automatic Apple Silicon selection, even before any device probe.
};

// Collects current MachineFacts without blocking on new GPU probes.
MachineFacts this_machine(const std::string& ffmpeg_path, const std::string& ffmpeg_version,
                          const std::string& ffmpeg_build = {});

// Front-end that produced the run (serialized as "cli" or "gui").
enum class UserInterface { command_line, window };

// Top-level run metadata written under `"run"` and `"machine"`.
struct RunRecord {
    UserInterface user_interface = UserInterface::window;  // avoids Windows `interface` macro
    std::optional<std::vector<std::string>> command_line;  // CLI argv, if applicable
    std::string started_utc;
    std::string finished_utc;
    std::optional<double> wall_seconds;
    std::optional<double> paused_seconds;
    int runs = 1;  // >1 when GUI export combines multiple runs
    MachineFacts machine;
};

// Appends `"run"`, `"machine"`, and `"summary_rules"` to `document`.
void add_run_record(nlohmann::ordered_json& document, const RunRecord& record);

// Appends per-video provenance (`settings`, `black_bars`, `metric_status`,
// `decode_plan`, `timings`, plus `whole_file` and `resolution_test` for BD-rate
// import) to `entry`, writing null where `facts` or `result` is absent.
void add_video_record(nlohmann::ordered_json& entry, const RunFacts* facts, const ComparisonResult* result,
                      const std::string& cvvdp_display);

}  // namespace vml

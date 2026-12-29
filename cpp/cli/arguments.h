// CLI argument definitions and parser entry points (using argument_parser.h).
#pragma once

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "argument_parser.h"
#include "vml/device.h"
#include "vml/device_choices.h"
#include "vml/encoding_loop.h"
#include "vml/option_values.h"
#include "vml/quality_gates.h"
#include "vml/video.h"
#include "vml/weak_frames.h"

namespace vml::cli {

inline constexpr const char* program = "VideoMetricsLab-cli";
// CLI exit codes (see exit_codes.h for per-command rules and precedence).
inline constexpr int exit_ok = 0;
inline constexpr int exit_failed = 1;  // Video/metric failure or output write error.
inline constexpr int exit_usage = 2;   // Invalid CLI arguments (some detected after reading videos).
// All requested scores succeeded, but a quality gate (--require or --fail-on-segments) failed.
inline constexpr int exit_gate_failed = 3;
// One or more inputs could not be read (video, unmatched glob, --batch, --list,
// --settings, or bdrate CSV). Other valid inputs still run when possible.
inline constexpr int exit_input = 4;
// Stopped by --timeout or --video-timeout (matches GNU timeout's exit code).
inline constexpr int exit_timeout = 124;
inline constexpr int exit_cancelled = 130;

// Settings and cache-override flags shared across subcommands (compare, bitrate,
// devices, saved, report, etc.).
struct ProfileArguments {
    // --settings: read-only settings file used instead of the active profile.
    std::optional<std::string> settings_file;
    bool no_settings = false;              // --no-settings: use built-in defaults (Settings::defaults).
    std::optional<std::string> cache_dir;  // --cache-dir: override saved-results directory.
    bool no_save = false;                  // --no-save: read saved scores, do not write new ones.
    bool no_cache = false;                 // --no-cache: neither read nor write saved scores.
};

// Output and weak-segment flags shared by compare, saved, report, and diff.
inline constexpr int default_still_count = 5;
inline constexpr const char* default_stills_from = "worst";
inline constexpr const char* default_audit_report = "both";

struct OutputArguments {
    std::optional<std::string> csv;  // Output directory for per-frame CSV files.
    // --frames-json: output directory for per-frame JSON files (<video>.frames.json).
    std::optional<std::string> frames_json;
    // --score-summary: output directory for per-reference JSON + CSV score summaries (score_summary.h).
    std::optional<std::string> score_summary;
    // --run-dir: output directory for per-video saved run files (<name>.metrics.json).
    std::optional<std::string> run_dir;
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of tables.
    std::optional<int> worst;              // --worst N: print N worst dips per metric after tables.
    // --segments: weak-frame threshold conditions (weak_frames.h); unset options use SegmentRules defaults.
    std::vector<WeakCondition> segments;
    std::vector<WeakCondition> omitted_segments;  // Saved profile conditions filtered by the selected metrics.
    // --segments saved: load thresholds/options from Settings > Weak segments
    // (take_saved_segments); any explicit `segments` entries override them.
    bool segments_saved = false;
    // --segments profile:NAME: load named weak-segment profile (sets segments_saved).
    std::optional<std::string> segments_profile;
    // --segments preset:KEY: load built-in weak-segment preset (sets segments_saved).
    std::optional<std::string> segments_preset;
    bool segments_all = false;
    bool segments_any = false;  // --segments-any: match any condition, overriding profile/preset.
    std::optional<int> segment_min_frames;
    std::optional<int> segment_merge_frames;
    std::optional<std::string> segments_dir;  // Output directory for per-video segment files.
    // --segments-report: combined segments report file (JSON, or CSV if ending in .csv).
    std::optional<std::string> segments_report;
    // --stills: output directory for worst-frame PNGs (stills.h); --stills-from
    // selects "worst" or "segments"; --stills-count limits dips per metric or segments.
    std::optional<std::string> stills;
    std::optional<std::string> stills_from;
    std::optional<int> stills_count;
    bool quiet = false;
};

// Parsed arguments for `compare`.
struct CompareArguments : OutputArguments {
    bool plan = false;
    bool controls = false;
    bool benchmark = false;
    bool rank = false;
    bool detailed = false;
    bool interactive = false;
    ProfileArguments profile;
    std::vector<std::string> command_line;  // Raw argv tokens recorded in output metadata.
    std::optional<std::string> reference;   // Unset when using --batch or --list.
    std::vector<std::string> tests;         // File paths or globs (e.g. encodes\*.mkv); empty with --batch/--list.
    // --batch: CSV file listing (reference, test) pairs to score in one process (batch_file.h).
    std::optional<std::string> batch;
    // --list: comparison list file specifying videos and measurement options (comparison_list_file.h).
    std::optional<std::string> list;
    // --save-list: write the planned comparison list to this file before running.
    std::optional<std::string> save_list;
    // --scores-csv: write per-video bitrate and metric scores CSV (readable by `bdrate`).
    std::optional<std::string> scores_csv;
    std::optional<std::vector<std::string>> metrics;  // Metric keys in registry order.
    std::string model = "auto";
    std::string model_v1 = "auto";   // Choice from v1_model_choices (model_select.h).
    std::string model_hdr = "auto";  // Choice from hdr_model_choices.
    CropMode black_bars = CropMode::automatic;  // Overridden to CropMode::manual if a crop flag is given.
    // --align: enable/disable content alignment for mismatched durations (defaults to Settings::align_by_content).
    std::optional<bool> align;
    // --align-whole-video: overrides Settings::align_whole_video (PairAlignmentRequest::whole_reads).
    std::optional<bool> align_whole_video;
    // Manual crop overrides (--source-crop, --test-crop); either switches black_bars to CropMode::manual.
    std::optional<CropEdges> source_crop;
    std::optional<CropEdges> test_crop;
    // Exact leading frames to skip (--source-lead, --test-lead); skips content alignment when set.
    std::optional<long long> source_lead;
    std::optional<long long> test_lead;
    // Approximate lead times in seconds around which content alignment searches.
    std::optional<double> source_lead_near;
    std::optional<double> test_lead_near;
    std::vector<std::string> notes;  // Startup notes (e.g. odd crop edge rounded up to even).
    // Scaling direction from scale_direction_choices, or scale_both_word to score both directions.
    std::string scale_to = "test";
    std::string scaler = std::string(default_scaler);
    std::optional<long long> duration_ms;                    // Duration limit in ms from start.
    std::optional<std::pair<long long, long long>> range_ms;  // [start_ms, end_ms]; end_ms == 0 means through EOF.
    // [first_frame, end_frame_exclusive] (--frames); end == 0 means through EOF.
    std::optional<std::pair<long long, long long>> frames;
    std::optional<std::string> colour;
    // "with", "without" (VideoInfo::with_film_grain), or "both" (scores both as separate runs).
    std::optional<std::string> film_grain;
    std::optional<double> fps;           // Frame rate for raw YUV or override for raw bitstreams.
    std::optional<std::string> size;     // Raw YUV dimensions (e.g. "1920x1080").
    std::optional<std::string> pix_fmt;  // Raw YUV FFmpeg pixel format name.
    std::vector<std::string> cvvdp_displays;
    // --resolution-test: deduplicated (width, scaler) pairs in CLI order; empty
    // scaler inherits --scaler once all flags are parsed.
    std::vector<std::pair<int, std::string>> resolution_tests;
    bool cvvdp_fill = false;  // Maps to CvvdpSettings::resize_to_display.
    int subsample = 1;
    std::optional<int> threads;
    std::map<std::string_view, MetricDevice> metrics_on;  // --vmaf-on, --cambi-on ... by metric (device_option)
    std::optional<std::string> vship;      // Vship build choice ("vship-fast", "vship", etc.).
    bool vship_one_pass = false;           // --vship-pass one (RunRequest::gpu_metrics_together).
    std::optional<bool> more_gpu_at_once;  // Overrides Settings::more_gpu_metrics_at_once.
    bool cpu = false;
    bool no_gpu_decode = false;
    std::optional<std::string> gpu_decode;  // "auto", "nvidia", "intel", or "amd".
    std::optional<Device> vvc_decoder;      // Overrides Settings::vvc_decode_on_gpu.
    std::optional<bool> test_remuxes;       // Overrides Settings::recognise_test_remuxes.
    bool bitrate_stats = true;              // Compute per-video bitrate statistics for reports.
    // --gpu: target GPU name or "auto" (prefers discrete GPU; overrides Settings::gpu).
    std::optional<std::string> gpu;
    std::optional<int> parallel;       // Deprecated --parallel flag (accepted and ignored with a note).
    std::optional<bool> frame_counts;  // Overrides Settings::check_frame_counts.
    bool recalculate = false;
    bool difference = false;  // Also compute first test video minus second test video.
    // --require: quality gate thresholds applied to every test video (quality_gates.h).
    std::vector<GateRule> require;
    // --fail-on-segments: fail the quality gate if any weak segment is detected.
    bool fail_on_segments = false;
    bool require_evaluated = false;  // Reject any gate threshold or segment condition without observations.
    // --log-file: path template for writing the full app log (supports file_names.h fields).
    std::optional<std::string> log_file;
    // --name: output filename template replacing the test video's stem (file_names.h).
    std::optional<std::string> name;
    // --notify: send completion notifications configured in Settings > Notifications (notify.h).
    bool notify = false;
    bool verbose = false;
    // --progress: "text" (human-readable) or "jsonl" (one JSON event object per line).
    std::string progress = "text";
    // --timeout: overall command timeout in seconds (exits with exit_timeout).
    std::optional<long long> timeout;
    // --video-timeout: per-video timeout in seconds (cancels only that video).
    std::optional<long long> video_timeout;
    // --cancel-on-stdin-eof: cancel the run when stdin closes (like Ctrl+C).
    bool cancel_on_stdin_eof = false;
};

// Parsed arguments for `bitrate`.
struct BitrateArguments {
    ProfileArguments profile;
    std::vector<std::string> videos;       // File paths or globs (e.g. encodes\*.mkv).
    std::optional<double> fps;             // Frame rate override for raw bitstreams.
    std::optional<std::string> csv;        // Output directory for per-video CSVs.
    bool no_adjust_start = false;          // Keep raw container timestamps in CSVs (requires --csv).
    bool difference = false;               // Compute first video minus second video (2 videos only).
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of a table.
    bool quiet = false;
};

// Parsed arguments for `bdrate`.
struct BdrateArguments {
    std::string anchor;                               // Anchor encoder CSV (one row per encode).
    std::string test;                                 // Test encoder CSV.
    std::optional<std::vector<std::string>> metrics;  // Metric keys in registry order.
    std::optional<std::string> group_by;              // Grouping column name from the CSV.
    std::optional<std::string> json_path;             // "-" writes JSON to stdout instead of a table.
    bool quiet = false;
};

// Parsed arguments for `devices`.
struct DevicesArguments {
    bool diagnose = false;
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of text lines.
    ProfileArguments profile;              // Settings flags only.
};

// Parsed arguments for `describe`.
struct DescribeArguments {
    std::optional<std::string> json_path;  // Output path ("-" or unset prints to stdout).
};

// Parsed arguments for `inspect`.
struct InspectArguments {
    std::vector<std::string> videos;       // File paths or globs.
    int keyframes = 8;                     // --keyframes: number of initial keyframes to list per video.
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of text lines.
    ProfileArguments profile;              // Settings flags only (for FFmpeg path).
};

// Parsed arguments for `saved`, `report`, and `diff`.
struct SavedArguments {
    std::string action;  // "list", "show", "delete", "rebuild", "relocate", "audit", or "report".
    std::vector<std::string> items;
    std::optional<std::string> filter;                // `list --filter`: substring matched against label/paths.
    bool dry_run = false;                             // `relocate --dry-run`: print plan without modifying files.
    std::optional<std::string> report;                // `audit --report`: "health", "card", or "both" (default).
    std::optional<std::vector<std::string>> metrics;  // `audit -m`: metric keys in registry order.
    OutputArguments output;
    ProfileArguments profile;  // --settings, --no-settings, and `saved --cache-dir`.
};

// Parsed arguments for `settings` (export/import settings or weak-segment profiles; PF-18).
struct SettingsArguments {
    std::string action;                      // "export", "profiles", or "import".
    std::vector<std::string> items;          // Target FILE, followed by profile names for `profiles`.
    bool complete = false;                   // `export --complete`: include machine-specific paths, GPU, and window state.
    bool profiles_only = false;              // `import --profiles-only`: import only weak-segment profiles.
    std::optional<std::string> on_conflict;  // `import`: "replace", "keep-both", or "skip".
    ProfileArguments profile;                // --settings, --no-settings (`import` writes to --settings FILE).
};

// Parsed arguments for `target` (find bitrate/parameter reaching a target score).
struct TargetArguments : TargetQuestion {
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of a table.
    bool quiet = false;
};

// Parsed arguments for `align`.
struct AlignArguments {
    ProfileArguments profile;
    std::string reference;
    std::string test;
    CropMode black_bars = CropMode::automatic;  // Never manual.
    std::optional<bool> whole_video;            // --align-whole-video (overrides Settings::align_whole_video).
    // --source-lead, --test-lead: frame offset or approximate time centering the search (PairAlignmentRequest::center).
    std::optional<long long> source_lead;
    std::optional<long long> test_lead;
    std::optional<double> source_lead_near;
    std::optional<double> test_lead_near;
    std::optional<std::string> json_path;  // "-" writes JSON to stdout instead of text.
    bool quiet = false;
};

// Parsed arguments for `stills`.
struct StillsArguments {
    ProfileArguments profile;
    std::string reference;
    std::string test;
    std::vector<std::string> at;                // --at values (comma-separated timestamps/frame specs).
    std::optional<std::string> at_file;         // File containing timestamps/frame specs.
    std::string out;                            // Output directory for saved PNGs.
    bool align = true;                          // Enabled by default regardless of saved settings.
    std::optional<bool> whole_video;            // --align-whole-video (overrides Settings::align_whole_video).
    std::optional<long long> source_lead;       // Explicit lead skips content alignment.
    std::optional<long long> test_lead;
    std::string size = "compared";              // "compared" or "native".
    CropMode black_bars = CropMode::automatic;  // Never manual.
    bool quiet = false;
};

enum class Command { none, compare, devices, bitrate, bdrate, saved, report, target, diff, align, stills, inspect, describe, settings, metrics, completion };

struct Arguments {
    Command command = Command::none;
    // Set when --help or --version was requested; caller prints and exits 0.
    std::optional<std::string> print_and_exit;
    std::string metric;
    std::string shell;
    CompareArguments compare;
    DevicesArguments devices;
    SavedArguments saved;  // Used by `saved`, `report`, and `diff` (items = {OLD, NEW}).
    TargetArguments target;
    BitrateArguments bitrate;
    BdrateArguments bdrate;
    AlignArguments align;
    StillsArguments stills;
    InspectArguments inspect;
    DescribeArguments describe;
    SettingsArguments settings;
};

// Thrown on CLI usage errors. what() includes usage + error; error() is the
// error line alone ("VideoMetricsLab-cli compare: error: ...").
// `progress_jsonl` is true if `--progress jsonl` was parsed successfully so
// main() can emit the error as a JSONL problem event.
class UsageError : public std::runtime_error {
public:
    explicit UsageError(const std::string& error) : std::runtime_error(error), error_(error) {}
    UsageError(const std::string& usage, const std::string& error)
        : std::runtime_error(usage + error), error_(error) {}
    const std::string& error() const { return error_; }

    bool progress_jsonl = false;

private:
    std::string error_;
};

// The option for what calculates `metric_key`: "--ms-ssim-on".
std::string device_option(std::string_view metric_key);

// Parses CLI arguments (excluding argv[0]). Throws UsageError on invalid input.
Arguments parse_arguments(const std::vector<std::string>& arguments);

// Returns the active command's ProfileArguments, or nullptr for commands that do not load settings.
const ProfileArguments* profile_of(const Arguments& arguments);

// Returns all subcommand names in the order listed by top-level --help.
const std::vector<std::string>& command_names();

// Introspection metadata for a subcommand's parser (used by `describe`).
struct CommandFacts {
    std::vector<argparse::Argument> arguments;                    // In parser registration order.
    std::vector<std::pair<std::string, std::string>> exclusive;   // Mutually exclusive pairs (first flag names).
    std::vector<std::vector<std::string>> one_required;           // Groups requiring at least one option.
    std::string help;
};
CommandFacts command_facts(const std::string& command);
// Returns top-level help text (printed when invoked with no command or -h).
std::string top_help();

// Returns the version string printed by `--version`.
const std::string& version_line();

}  // namespace vml::cli

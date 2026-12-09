// The command line's arguments, read as the Python app's argparse parser
// reads them: the same commands and options, unambiguous abbreviations of
// long options, --option=value, and exit code 2 for a wrong command.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vml/encoding_loop.h"
#include "vml/option_values.h"
#include "vml/quality_gates.h"
#include "vml/video.h"
#include "vml/weak_frames.h"

namespace vml::cli {

inline constexpr const char* program = "VideoMetricsLab-cli";
// The exit codes. What each command gives them for, and which it gives where
// more than one applies, is exit_codes.h's.
inline constexpr int exit_ok = 0;
inline constexpr int exit_failed = 1;  // a video or a metric failed, or a file could not be written
inline constexpr int exit_usage = 2;   // a wrong command: nothing done (some found only once the videos are read)
// Every score asked for is there, but a quality gate (--require,
// --fail-on-segments: quality_gates.h) is not met.
inline constexpr int exit_gate_failed = 3;
// An input could not be read: the reference, a test video, a pattern that
// finds no file, the --batch list, the --settings file, bdrate's files.
// The others are still done where there are others.
inline constexpr int exit_input = 4;
// --timeout or --video-timeout stopped the run, or a video's (timeout's own code).
inline constexpr int exit_timeout = 124;
inline constexpr int exit_cancelled = 130;

// Which settings a command takes and where its saved scores are: options of
// compare, bitrate, devices, saved and report (--cache-dir of compare,
// bitrate and saved; --no-save and --no-cache of compare and bitrate).
struct ProfileArguments {
    // --settings: the settings file read in place of the profile's, never written.
    std::optional<std::string> settings_file;
    bool no_settings = false;  // --no-settings: every setting at its default (Settings::defaults)
    std::optional<std::string> cache_dir;  // --cache-dir: the saved scores' folder in place of the settings'
    bool no_save = false;   // --no-save: saved scores read, nothing saved
    bool no_cache = false;  // --no-cache: saved scores neither read nor saved
};

// The compare command's arguments.
struct CompareArguments {
    ProfileArguments profile;
    std::vector<std::string> command_line;  // every word given, for the results' record
    std::optional<std::string> reference;   // none with --batch or --list
    std::vector<std::string> tests;         // files, or patterns such as encodes\*.mkv; none with --batch or --list
    // --batch: a CSV file listing the references and test videos (batch_file.h), in place of
    // REFERENCE and TEST, so that one process compares them all.
    std::optional<std::string> batch;
    // --list: a comparison list (comparison_list_file.h) saying what is compared and how it
    // is measured, in place of REFERENCE, TEST and the measurement options.
    std::optional<std::string> list;
    // --save-list: the comparison list the command plans, written to this file before it runs.
    std::optional<std::string> save_list;
    // --scores-csv: a CSV file of each test video's bitrate and scores, as bdrate reads them.
    std::optional<std::string> scores_csv;
    std::optional<std::vector<std::string>> metrics;  // keys, in the registry's order
    std::string model = "auto";
    std::string model_v1 = "auto";   // a word of v1_model_choices (model_select.h)
    std::string model_hdr = "auto";  // a word of hdr_model_choices
    std::string black_bars = "auto";  // a word of crop_mode_choices but "manual"
    // --align: "on" ("auto" is read as it), a pair whose lengths alone differ is lined up by content
    // first (pair_alignment.h), its common length compared where it lines up from the start; "off";
    // empty, not given: Settings' align_by_content.
    std::string align;
    // --align-whole-video: "on" or "off" (Settings::align_whole_video, PairAlignmentRequest::whole_reads).
    std::optional<std::string> align_whole_video;
    // Crops entered by hand (--source-crop, --test-crop): either one makes the run's black bars
    // CropMode::manual.
    std::optional<CropEdges> source_crop;
    std::optional<CropEdges> test_crop;
    // Each video's lead (--source-lead, --test-lead): its first frames passed over before the two are
    // paired (VmafOptions::source_lead_frames, test_lead_frames). Given, no alignment check is made.
    std::optional<long long> source_lead;
    std::optional<long long> test_lead;
    // Given as a time (VmafOptions::source_lead_near, test_lead_near): lined up by content around it.
    std::optional<double> source_lead_near;
    std::optional<double> test_lead_near;
    std::vector<std::string> notes;  // said as the run starts: an odd crop edge taken up to even
    // A word of scale_direction_choices, or scale_both_word (each direction, a video of its own).
    std::string scale_to = "test";
    std::string scaler = std::string(default_scaler);
    std::optional<long long> duration_ms;  // milliseconds from the start of the videos
    std::optional<std::pair<long long, long long>> range_ms;  // milliseconds; an end of 0: to the end
    // The first frame and the one past the last (--frames); an end of 0: to the end.
    std::optional<std::pair<long long, long long>> frames;
    std::optional<std::string> colour;
    // "with" or "without" (VideoInfo::with_film_grain), or "both" (each, a video of its own)
    std::optional<std::string> film_grain;
    std::optional<double> fps;            // a raw YUV file's frame rate, a raw stream's in place of what it stores
    std::optional<std::string> size;      // a raw YUV file's picture size, "1920x1080"
    std::optional<std::string> pix_fmt;   // a raw YUV file's pixel format, as FFmpeg names it
    std::vector<std::string> cvvdp_displays;
    // --resolution-test: each width and scaling algorithm, in the order given, each once. One given
    // without an algorithm has --scaler's, wherever --scaler is given (empty until all are read).
    std::vector<std::pair<int, std::string>> resolution_tests;
    bool cvvdp_fill = false;  // CvvdpSettings::resize_to_display
    int subsample = 1;
    std::optional<int> threads;
    std::optional<std::string> vmaf_on;
    // --cambi-on, --ciede2000-on, --ms-ssim-on: "gpu" or "cpu"
    std::optional<std::string> cambi_on;
    std::optional<std::string> ciede2000_on;
    std::optional<std::string> ms_ssim_on;
    std::optional<std::string> vship;       // a build's vship_build_value ("vship-fast", "vship", ...)
    std::optional<std::string> vship_pass;  // "one" or "each" (RunRequest::gpu_metrics_together)
    std::optional<std::string> more_gpu_at_once;  // "on" or "off" (Settings::more_gpu_metrics_at_once)
    bool cpu = false;
    bool no_gpu_decode = false;
    std::optional<std::string> gpu_decode;  // "auto", or the maker: "nvidia", "intel" or "amd"
    std::optional<std::string> vvc_decoder;  // "gpu" or "cpu" (Settings::vvc_decode_on_gpu)
    std::optional<std::string> test_remuxes;  // "on" or "off" (Settings::recognise_test_remuxes)
    // "on" or "off": each file's bitrate read for the reports' statistics (on when not given)
    std::optional<std::string> bitrate_stats;
    // --gpu: the GPU to score on, by name (gpu_choice.h); "auto" for a discrete one first (Settings::gpu)
    std::optional<std::string> gpu;
    std::optional<int> parallel;  // --parallel, no longer used: compare says it is ignored
    // "on" or "off", check and skip read as them (Settings::check_frame_counts)
    std::optional<std::string> frame_counts;
    bool recalculate = false;
    bool difference = false;  // the first test video minus the second, too
    std::optional<std::string> csv;
    // --frames-json: the folder for each video's per-frame scores as JSON (<video>.frames.json).
    std::optional<std::string> frames_json;
    // --score-summary: the folder for the score summary (score_summary.h),
    // a JSON and a CSV file a reference; with the columns and CVVDP's
    // displays the settings give (filled in by the command, not parsed).
    std::optional<std::string> score_summary;
    std::vector<std::string> score_summary_columns;
    std::string cvvdp_presets_json;
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the tables
    std::optional<int> worst;  // --worst N: each metric's N worst dips, after the tables
    // --segments: where scores fall past these (weak_frames.h), with the
    // options that shape the segments; unset ones take SegmentRules' defaults.
    std::vector<WeakCondition> segments;
    // --segments saved: the conditions and options saved in the window's
    // Settings > Weak segments (weak_segment_*), taken once the settings are
    // read (take_saved_segments); until then `segments` holds the conditions
    // given after it, which change the profile's.
    bool segments_saved = false;
    // --segments profile:NAME: that profile's rather than the one in use
    // (segments_saved set too).
    std::optional<std::string> segments_profile;
    // --segments preset:KEY: that weak segment preset's (segment_presets.h;
    // segments_saved set too).
    std::optional<std::string> segments_preset;
    bool segments_all = false;
    bool segments_any = false;  // --segments-any: any condition, whatever the profile or preset says
    std::optional<int> segment_min_frames;
    std::optional<int> segment_merge_frames;
    std::optional<std::string> segments_dir;  // the folder for each video's segment files
    // --segments-report: one file of every test video's segments (JSON, or CSV for a .csv name).
    std::optional<std::string> segments_report;
    // --require: the bars each test video's scores must reach (quality_gates.h), from every --require given.
    std::vector<GateRule> require;
    // --fail-on-segments: a test video with a weak segment (by --segments) fails the quality gate.
    bool fail_on_segments = false;
    // --stills: the folder for PNGs of the worst frames (stills.h); --stills-from
    // "worst" (each metric's worst dips) or "segments" (each weak segment's
    // worst frame), --stills-count how many dips of each metric, or segments.
    std::optional<std::string> stills;
    std::optional<std::string> stills_from;
    std::optional<int> stills_count;
    // --run-dir: the folder for each video's saved run (<name>.metrics.json), as Save analysis results writes it.
    std::optional<std::string> run_dir;
    // --log-file: the file the app's log is written to as well, as the window's log (file_names.h's fields in it).
    std::optional<std::string> log_file;
    // --name: the template each test video's files are named after, in place of its file's name (file_names.h).
    std::optional<std::string> name;
    // --notify: the run's notification as it ends, as the app's Settings > Notifications say (notify.h).
    bool notify = false;
    bool quiet = false;
    bool verbose = false;
    // --progress: "text" (lines for a person) or "jsonl" (Progress::event: a JSON object a line, for a program).
    std::string progress = "text";
    // --timeout: whole seconds the command may take, from its start; past them it is cancelled (exit_timeout).
    std::optional<long long> timeout;
    // --video-timeout: whole seconds each video's run may take, from its start; past them it alone is stopped.
    std::optional<long long> video_timeout;
    // --cancel-on-stdin-eof: the end of standard input cancels the run, as Ctrl+C does.
    bool cancel_on_stdin_eof = false;
};

// The bitrate command's arguments.
struct BitrateArguments {
    ProfileArguments profile;
    std::vector<std::string> videos;  // files, or patterns such as encodes\*.mkv
    std::optional<double> fps;        // a raw stream's frame rate, in place of what it stores
    std::optional<std::string> csv;   // the folder for each video's CSV files
    bool no_adjust_start = false;     // the CSV files' times from the file's start (only with csv)
    bool difference = false;          // the first video's bitrate minus the second's (two videos only)
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the table
    bool quiet = false;
};

// The bdrate command's arguments.
struct BdrateArguments {
    std::string anchor;  // the anchor's CSV file: a row per encode
    std::string test;    // the test encoder's
    std::optional<std::vector<std::string>> metrics;  // keys, in the registry's order
    std::optional<std::string> group_by;   // a column of the anchor's file
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the table
    bool quiet = false;
};

// The devices command's arguments.
struct DevicesArguments {
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the lines
    ProfileArguments profile;  // its settings only
};

// The describe command's arguments.
struct DescribeArguments {
    std::optional<std::string> json_path;  // --json: written there; "-" or none prints it
};

// The inspect command's arguments.
struct InspectArguments {
    std::vector<std::string> videos;  // files, or patterns
    int keyframes = 8;                 // --keyframes: how many of each video's first keyframes to list
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the lines
    ProfileArguments profile;  // its settings only (FFmpeg's folder)
};

// The saved command's arguments (list, show or delete the saved results),
// and the report command's (run files): what to do, its items (IDs, test
// videos' paths, or run files), and for show and report what to write, in
// compare's own fields (--json, --csv, --frames-json, --run-dir, --segments
// and its options, --worst, -q), which compare's reports read.
struct SavedArguments {
    std::string action;  // "list", "show", "delete", "rebuild", "relocate" or "audit"; "report" for the report command
    std::vector<std::string> items;
    std::optional<std::string> filter;  // list --filter: part of a label, test video's or reference's path
    bool dry_run = false;               // relocate --dry-run: the plan said, nothing rewritten
    std::optional<std::string> report;  // audit --report: "health", "card" or "both" (none: both)
    CompareArguments output;
    ProfileArguments profile;  // --settings, --no-settings; saved's --cache-dir
};

// The settings command's arguments (PF-18): export the settings to a file,
// or the weak segment profiles alone, or import a file of either.
struct SettingsArguments {
    std::string action;              // "export", "profiles" or "import"
    std::vector<std::string> items;  // FILE, then (profiles) the profiles' names
    bool complete = false;           // export --complete: this PC's folders, GPU and window too
    bool profiles_only = false;      // import --profiles-only: a settings file's profiles alone
    std::optional<std::string> on_conflict;  // import: "replace", "keep-both" or "skip"
    ProfileArguments profile;        // --settings, --no-settings (import writes --settings FILE)
};

// The target command's arguments: where encodes reach a score (its
// question), and what to write.
struct TargetArguments : TargetQuestion {
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the table
    bool quiet = false;
};

// The align command's arguments.
struct AlignArguments {
    ProfileArguments profile;
    std::string reference;
    std::string test;
    std::string black_bars = "auto";       // a word of crop_mode_choices but "manual"
    std::optional<std::string> whole_video;  // --align-whole-video: "on" or "off" (Settings::align_whole_video)
    // --source-lead, --test-lead: where the test starts, in frames or roughly as a time: the search's centre
    // (PairAlignmentRequest::center).
    std::optional<long long> source_lead;
    std::optional<long long> test_lead;
    std::optional<double> source_lead_near;
    std::optional<double> test_lead_near;
    std::optional<std::string> json_path;  // "-" prints the JSON instead of the text
    bool quiet = false;
};

// The stills command's arguments.
struct StillsArguments {
    ProfileArguments profile;
    std::string reference;
    std::string test;
    std::vector<std::string> at;           // --at's values, each a list of times
    std::optional<std::string> at_file;    // a text file of times
    std::string out;                       // the folder the stills go in
    std::string align = "on";              // on or off (auto, the word it took before, is read as on)
    std::optional<std::string> whole_video;  // --align-whole-video: "on" or "off" (Settings::align_whole_video)
    std::optional<long long> source_lead;  // given: no alignment check
    std::optional<long long> test_lead;
    std::string size = "compared";   // compared or native
    std::string black_bars = "auto";  // a word of crop_mode_choices but "manual"
    bool quiet = false;
};

enum class Command { none, compare, devices, bitrate, bdrate, saved, report, target, diff, align, stills, inspect, describe, settings };

struct Arguments {
    Command command = Command::none;
    // Help or the version was asked for: print this and exit 0.
    std::optional<std::string> print_and_exit;
    CompareArguments compare;
    DevicesArguments devices;
    SavedArguments saved;  // the saved command's, the report command's, or diff's (OLD and NEW its items)
    TargetArguments target;
    BitrateArguments bitrate;
    BdrateArguments bdrate;
    AlignArguments align;
    StillsArguments stills;
    InspectArguments inspect;
    DescribeArguments describe;
    SettingsArguments settings;
};

// A wrong command; what() is argparse's message (usage, then the error), and
// error() the error alone ("VideoMetricsLab-cli compare: error: ...").
class UsageError : public std::runtime_error {
public:
    explicit UsageError(const std::string& error) : std::runtime_error(error), error_(error) {}
    UsageError(const std::string& usage, const std::string& error)
        : std::runtime_error(usage + error), error_(error) {}
    const std::string& error() const { return error_; }

private:
    std::string error_;
};

// The arguments, without the program's name. Throws UsageError.
Arguments parse_arguments(const std::vector<std::string>& arguments);

// Whether `arguments` (as parse_arguments takes them) ask compare for
// --progress jsonl, read as its parser reads options (abbreviations,
// --option=value, the last one given), even where they do not parse: a wrong
// command is then said as a problem event. False for one whose --progress
// cannot be read itself.
bool progress_jsonl_asked(const std::vector<std::string>& arguments);

// The commands, in the order the top help lists them.
const std::vector<std::string>& command_names();

// What a command's parser reads, for describe: each of its arguments, the
// options that cannot be given together, those of which one must be, and
// its help as -h prints it.
struct ArgumentFacts {
    std::vector<std::string> names;  // its option strings, or a positional's name
    bool positional = false;
    bool takes_value = false;  // an option that takes a value (not a flag)
    bool many = false;         // a positional that takes one or more
    bool required = false;
    bool hidden = false;  // taken, but left out of the help on purpose (an old option kept for scripts)
    bool repeatable = false;  // an option whose every value is kept when it is given more than once
    // The words an option takes, as the parser refuses any other ("choose from ..."); empty for any value.
    std::vector<std::string> choices;
};
struct CommandFacts {
    std::string name;
    std::vector<ArgumentFacts> arguments;  // in the order the parser has them
    std::vector<std::pair<std::string, std::string>> exclusive;  // by their first option strings
    std::vector<std::vector<std::string>> one_required;           // sets of which one must be given
    std::string help;
};
CommandFacts command_facts(const std::string& command);
// The top-level help, printed when no command is given.
std::string top_help();

// The app's name and version, as --version prints it.
const std::string& version_line();

}  // namespace vml::cli

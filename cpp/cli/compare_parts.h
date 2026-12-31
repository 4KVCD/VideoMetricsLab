// Internal types and functions shared across the `compare` implementation files
// (compare.cpp, compare_options.cpp, comparison_planner.cpp, compare_run.cpp,
// compare_outputs.cpp). Private to vml_cli.
#pragma once

#include "compare.h"

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "batch_file.h"
#include "common.h"
#include "compare_options.h"
#include "file_names.h"
#include "stills.h"
#include "test_video.h"
#include "watch.h"
#include "vml/cancel.h"
#include "vml/comparison_list.h"
#include "vml/comparison_run.h"
#include "vml/run_record.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/video.h"

namespace vml {

struct LongCpuRun;  // direct_metrics.h
struct PairSetup;   // pair_job.h
struct StreamReads; // metric_cache.h

}  // namespace vml

namespace vml::cli {

// Result of probing a video via ComparisonReads, or a CLI usage error (`wrong`,
// e.g. raw YUV/bitstream missing --size/--pix-fmt/--fps).
struct CommandRead {
    std::optional<VideoInfo> info;
    std::string wrong;
};

// Resolution tests use the reference. Additional displays reuse the parent video.
inline bool needs_test_probe(const ComparisonEntry& entry) {
    return !entry.options.resample_test && !entry.cvvdp_display_of;
}

// Plans test-video comparisons against one reference: selects applicable
// metrics, collects notes, checks saved scores (via `stream_reads`), and builds
// VmafJob entries (including extra CVVDP display jobs).
class ComparisonPlanner {
public:
    ComparisonPlanner(const CompareArguments& arguments, const Settings& settings, const VideoInfo& source,
                      const std::vector<CvvdpDisplayChoice>& displays, const ComparisonEntry& defaults,
                      bool metrics_named, const SavedScoresUse& saved, StreamReads& stream_reads)
        : arguments_(arguments),
          settings_(settings),
          source_(source),
          displays_(displays),
          defaults_(defaults),
          metrics_named_(metrics_named),
          // Cache keys identify files, not `--colour` overrides, so disable cache reads with --colour.
          use_saved_(saved.read && !arguments.colour),
          save_(saved.save),
          cache_folder_(saved.folder),
          stream_reads_(stream_reads),
          read_alignment_(saved.read) {
        note_argument_use(source);
    }

    // Plans all comparison variants for `path` (probed via `read`, which may
    // throw ProbeError), appending to `list`, `videos`, and `jobs`.
    void plan(const std::filesystem::path& path, const std::function<CommandRead()>& read, const std::string& ffmpeg);
    // Plans `--resolution-test` self-comparisons after normal test videos.
    void plan_resolution_tests(const std::string& ffmpeg);
    // Read indices follow the first occurrence of each physical test in listed_comparison.
    void plan_list(ComparisonList given, const std::function<CommandRead(std::size_t)>& read, const std::string& ffmpeg);
    // Resolve after planning, when the video and display vectors have stopped growing.
    TestVideo& job_target(std::size_t job);
    std::vector<PassPlacement> passes(const VmafJob& job) const;
    // Enables content-alignment checks (`--align on`) for duration-mismatched
    // pairs using `ffprobe`, updating `stage` so Ctrl+C/--timeout cancel cleanly.
    void use_for_alignment(std::string ffprobe, Progress* progress, CancelToken cancel,
                           std::shared_ptr<std::atomic<RunStage>> stage) {
        ffprobe_ = std::move(ffprobe);
        progress_ = progress;
        cancel_ = std::move(cancel);
        stage_ = std::move(stage);
    }
    // Returns command-level warnings for flags that no video used (e.g. `--fps`
    // with no raw stream). Empty if no test video was successfully read.
    std::vector<std::string> unused_argument_notes() const;

    std::vector<TestVideo> videos;
    std::vector<VmafJob> jobs;
    // Planned entries (written by `--save-list`).
    ComparisonList list;
    // Set if a raw YUV/bitstream video lacked required CLI flags (exits with exit_usage).
    std::optional<std::string> command_wrong;

private:
    // Filters `entry`'s metrics to those applicable to `video` and records notes;
    // returns false (setting `video.error`) if no metrics remain.
    bool choose_metrics(TestVideo& video, const ComparisonEntry& entry) const;
    void leave_out_unavailable(TestVideo& video, const VmafOptions& options) const;
    void add_colour_notes(TestVideo& video) const;
    void add_film_grain_notes(TestVideo& video) const;
    // Builds a baseline ComparisonEntry from CLI options for `path`.
    ComparisonEntry entry_for(const std::filesystem::path& path) const;
    // Probes `path` via `read` and validates manual crops; records an error in `videos` and returns std::nullopt on failure.
    std::optional<VideoInfo> read_test(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                                       const CropEdges& source_crop, const CropEdges& test_crop);
    // Appends `entry` to `list`, plans it, and plans any extra CVVDP displays.
    void add_and_plan(ComparisonEntry&& entry, const VideoInfo* info, const std::optional<std::string>& width_note,
                      const std::string& ffmpeg);
    // Dispatches planning based on entry type (resolution test, extra CVVDP display, or normal test video).
    void plan_listed(const ComparisonEntry& entry, const VideoInfo* info, const std::optional<std::string>& width_note,
                     const std::string& ffmpeg);
    void plan_entry(const ComparisonEntry& entry, const VideoInfo& info, const std::string& ffmpeg);
    void plan_resolution_test(const ComparisonEntry& entry, const std::optional<std::string>& width_note,
                              const std::string& ffmpeg);
    // Queues `video`'s VmafJob(s) for `entry` (`asked` preserves pre-alignment options).
    void queue_jobs(TestVideo& video, const ComparisonEntry& asked, const ComparisonEntry& entry,
                    const std::string& ffmpeg);
    void plan_other_display(const ComparisonEntry& entry, const std::string& ffmpeg);
    // Returns false if the cache supplied the entire result and no job was queued.
    bool queue(TestVideo& video, PairSetup setup, const CvvdpSettings& cvvdp);
    // Records which conditional CLI flags (raw stream, film grain, VVC) were used by `video`.
    void note_argument_use(const VideoInfo& video);
    // Runs content alignment (`--align on`) when durations differ; returns the
    // adjusted entry if aligned, or std::nullopt with `video.error` populated.
    std::optional<ComparisonEntry> aligned_entry(TestVideo& video, const ComparisonEntry& entry,
                                                 const std::string& ffmpeg);

    const CompareArguments& arguments_;
    const Settings& settings_;
    const VideoInfo& source_;
    const std::vector<CvvdpDisplayChoice>& displays_;
    const ComparisonEntry& defaults_;
    // True when metrics were explicitly requested (`-m` or `--list`), turning
    // unavailable metrics into failures rather than notes.
    const bool metrics_named_;
    const bool use_saved_;
    const bool save_;  // True unless --no-save or --no-cache.
    const std::filesystem::path cache_folder_;
    StreamReads& stream_reads_;
    const bool read_alignment_;  // True unless --no-cache.
    std::string ffprobe_;
    Progress* progress_ = nullptr;
    CancelToken cancel_;
    std::shared_ptr<std::atomic<RunStage>> stage_;
    // Maps each job index to (video index, optional extra CVVDP display index).
    std::vector<std::pair<std::size_t, std::optional<std::size_t>>> job_videos_;
    // Tracks primary CVVDP entries by path so secondary CVVDP display entries
    // inherit any alignment-adjusted range/leads (with_queued_part).
    struct QueuedCvvdp {
        std::size_t video;
        VmafOptions asked;
        VmafOptions queued;
    };
    std::map<std::filesystem::path, QueuedCvvdp> cvvdp_queued_;
    // Feature-usage flags for unused_argument_notes().
    bool raw_stream_used_ = false;
    bool raw_yuv_used_ = false;
    bool film_grain_used_ = false;
    bool vvc_used_ = false;
    // True if `--scale-to both` or `--film-grain both` actually produced paired variants.
    bool scale_paired_ = false;
    bool film_grain_paired_ = false;
    bool test_video_read_ = false;
};

// One reference video and its associated test videos (either the CLI arguments
// or one reference group from `--batch`). Stored via unique_ptr because
// `planner` holds a reference to `source`.
struct Comparison {
    std::filesystem::path reference;
    std::vector<std::filesystem::path> tests;
    // Entries from `--list` (whose unique test paths populate `tests`).
    std::optional<ComparisonList> list;
    // Batch CSV row corresponding to each index in `tests` (empty without `--batch`).
    // Copied onto each planned TestVideo::batch_row because one test file can
    // expand into multiple TestVideos (e.g. `--scale-to both`).
    std::vector<const BatchRow*> rows;
    VideoInfo source;
    std::optional<ComparisonPlanner> planner;  // Populated once `source` is probed.
    std::string error;                         // Reference-level error (`--batch` continues with other references).
    std::string error_code{};                  // Machine-readable code from codes.h.
};

using Comparisons = std::vector<std::unique_ptr<Comparison>>;

// comparison_planner_notes.cpp helpers: colour, display, long-CPU, and crop-mismatch notes.
std::optional<std::string> sdr_display_note(const CompareArguments& arguments, const VideoInfo& source,
                                            const TestVideo& video, const std::vector<CvvdpDisplayChoice>& displays);
std::string long_cpu_run_note(const LongCpuRun& run);
std::optional<std::string> near_miss_note(const TestVideo& video);
// comparison_planner.cpp helpers: `--colour` override and shifted-crop note.
VideoInfo with_assumed_colour(VideoInfo info, const std::optional<std::string>& colour);
// Returns a note when the encode cropped a few lines off the reference (shifted_crop).
std::optional<std::string> shifted_crop_note(const TestVideo& video);
// Transfers alignment-adjusted range/leads from `queued` onto a secondary CVVDP
// display's `options` when its range/leads/crop match `asked`. Throws
// std::runtime_error if a secondary display specifies its own approximate time lead.
VmafOptions with_queued_part(VmafOptions options, const VmafOptions& asked, const VmafOptions& queued);

// compare_options.cpp: validates `--model` file path if a custom VMAF model is specified.
std::optional<std::string> model_file_wrong(const CompareArguments& arguments, const std::vector<std::string>& asked);

// Summary flags determining the final exit code of a `compare` run.
struct CompareOutcome {
    bool cancelled = false;        // Cancelled via Ctrl+C, stdin EOF, or --timeout.
    bool run_timed_out = false;    // Cancelled specifically by --timeout.
    bool video_timed_out = false;  // At least one video hit --video-timeout.
    bool input_unread = false;     // At least one reference/test was unreadable or glob matched nothing.
    bool every_ok = true;          // Every requested metric succeeded for every video.
    bool written = true;           // All requested output files and stdout writes succeeded.
    bool gate_failed = false;      // Failed --require or --fail-on-segments.

    bool timed_out() const { return run_timed_out || video_timed_out; }
    // Resolves precedence per exit_codes.cpp.
    int exit_code() const;
};

// compare.cpp: builds the list of Comparison groups from CLI args, `--batch`, or `--list`.
Comparisons comparisons_asked(const CompareArguments& arguments, const Settings& settings,
                              std::vector<BatchGroup>& groups);

// compare_outputs.cpp: output-path validation, report/file writing, notifications, logging, and `--save-list`.
std::vector<OutputFile> output_files(const CompareArguments& arguments);
std::vector<InputFile> files_read(const CompareArguments& arguments);
std::optional<std::string> compare_outputs_refusal(const CompareArguments& arguments,
                                                    const Comparisons& comparisons);
std::vector<std::string> unused_argument_notes(const Comparisons& comparisons);
bool write_results(const CompareArguments& arguments, const Settings& settings, const Comparisons& comparisons,
                   CompareOutcome& outcome, const RunRecord& record, const nlohmann::ordered_json& profile,
                   const NameFields& fields, StillsFfmpeg& stills_ffmpeg, Progress& progress);
void notify_of_run(const Settings& settings, const Comparisons& comparisons, bool cancelled, bool every_ok,
                   double seconds, Progress& progress);
std::optional<std::string> name_paths(CompareArguments& arguments, const Comparisons& comparisons,
                                      NameFields fields);
bool start_log_file(const std::filesystem::path& file, const std::vector<std::string>& command_line,
                    Progress& progress);
// Consumes the planned list before scoring, even if writing fails.
bool save_list(const std::filesystem::path& file, Comparison& comparison);

// compare_outputs.cpp: post-run bitrate statistics and stream fingerprint persistence.
void read_bitrate_stats(const std::vector<std::unique_ptr<Comparison>>& comparisons, const std::string& ffprobe,
                        const SavedScoresUse& saved, Progress& progress, const CancelToken& cancel);
void record_test_streams(const std::vector<std::unique_ptr<Comparison>>& comparisons,
                         const std::filesystem::path& cache_folder, Progress& progress, const CancelToken& cancel);

}  // namespace vml::cli

// What the files of the compare command (compare.h) share: compare.cpp, the
// command; compare_options.cpp, what its options mean;
// comparison_planner.cpp, which plans each reference's comparisons;
// compare_run.cpp, the run; and compare_outputs.cpp, the files the command
// reads and writes and the results it gives. Private to vml_cli.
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
#include "vml/job_runner.h"
#include "vml/run_record.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/video.h"

namespace vml {

struct StreamReads;  // metric_cache.h

}  // namespace vml

namespace vml::cli {

// A video as the command reads it (ComparisonReads), or why the command does not say how to read it (`wrong`)
struct CommandRead {
    std::optional<VideoInfo> info;
    std::string wrong;
};

// Plans each test video's comparison with the reference: the metrics it can
// be compared on, notes on what the reader should know, and the jobs that
// calculate what is not saved: its own, and one of CVVDP alone for each
// further display. The saved scores are looked for with `stream_reads`.
class ComparisonPlanner {
public:
    ComparisonPlanner(const CompareArguments& arguments, const Settings& settings, const VideoInfo& source,
                      const std::vector<CvvdpDisplayChoice>& displays, std::vector<std::string> asked,
                      bool metrics_named, const SavedScoresUse& saved, StreamReads& stream_reads)
        : arguments_(arguments),
          settings_(settings),
          source_(source),
          displays_(displays),
          asked_(std::move(asked)),
          metrics_named_(metrics_named),
          backends_(perceptual_backends(arguments)),
          // The saved scores know a video by its file, not by the colours it
          // was read with, so --colour scores are neither read nor saved.
          use_saved_(saved.read && !arguments.colour),
          save_(saved.save),
          cache_folder_(saved.folder),
          stream_reads_(stream_reads),
          read_alignment_(saved.read) {
        note_argument_use(source);
    }

    // The command's videos: plans the comparisons of the video at `path`
    // (as `read` gives it: it throws ProbeError where the video cannot be
    // read), each way the command compares it, added to `list`; kept in
    // `videos` with why it is not compared, if it is not.
    void plan(const std::filesystem::path& path, const std::function<CommandRead()>& read, const std::string& ffmpeg);
    // Plans each --resolution-test (the reference with itself, scaled down
    // and back), after the test videos, added to `list`.
    void plan_resolution_tests(const std::string& ffmpeg);
    // --list: plans `given`'s entries as they are, in order, each video
    // read once: `read(i)` reads `tests[i]`.
    void plan_list(const ComparisonList& given, const std::function<CommandRead(std::size_t)>& read,
                   const std::vector<std::filesystem::path>& tests, const std::string& ffmpeg);
    // Each job's video, once every video is planned (the lists no longer grow).
    std::vector<TestVideo*> job_targets();
    // What --align on checks a pair whose lengths differ with: ffprobe, where it says
    // so, and what stops it. Unset, no pair is checked (the lengths' refusal stands).
    // While a check runs, the command is in its run (`stage`): Ctrl+C, --cancel-on-stdin-eof and
    // --timeout cancel it as they cancel a run, and the results are still given.
    void use_for_alignment(std::string ffprobe, Progress* progress, CancelToken cancel,
                           std::shared_ptr<std::atomic<RunStage>> stage) {
        ffprobe_ = std::move(ffprobe);
        progress_ = progress;
        cancel_ = std::move(cancel);
        stage_ = std::move(stage);
    }
    // What the command asked for that no video used (--fps with no raw
    // stream, say), once every video is planned: about the command, not
    // about any video's scores, so not among its notes. Nothing when no test
    // video was read (its error says why).
    std::vector<std::string> unused_argument_notes() const;

    std::vector<TestVideo> videos;
    std::vector<VmafJob> jobs;
    // What is compared, entry by entry (--save-list writes it): the
    // command's, or --list's.
    ComparisonList list;
    // Why the command is wrong, once a test video turns out to be a raw
    // stream or raw YUV file that it does not give what it needs for
    // (ComparisonReads).
    std::optional<std::string> command_wrong;

private:
    // Gives `video` the metrics of `entry` that can be calculated for it, and its notes. False, with the video's error,
    // where none can.
    bool choose_metrics(TestVideo& video, const ComparisonEntry& entry) const;
    void leave_out_unavailable(TestVideo& video, const VmafOptions& options) const;
    void add_colour_notes(TestVideo& video) const;
    void add_film_grain_notes(TestVideo& video) const;
    // The comparison every entry starts from: the command's options,
    // metrics and CVVDP display, for the video at `path`.
    ComparisonEntry entry_for(const std::filesystem::path& path) const;
    std::vector<ComparisonEntry> entries_of(const std::filesystem::path& path, const VideoInfo& info);
    // The test video at `path` as `read` gives it, the crops given checked
    // against it; none where it is not compared (kept in `videos` with why).
    std::optional<VideoInfo> read_test(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                                       const CropEdges& source_crop, const CropEdges& test_crop);
    // `entry` added to `list` and planned, and after it CVVDP on each further
    // display of the command's (the further entries' too).
    void add_and_plan(const ComparisonEntry& entry, const VideoInfo* info, const std::optional<std::string>& width_note,
                      const std::string& ffmpeg);
    // Plans `entry` by its kind: a resolution test (`width_note` said first,
    // where given), CVVDP on another display, or a video read as `info`.
    void plan_listed(const ComparisonEntry& entry, const VideoInfo* info, const std::optional<std::string>& width_note,
                     const std::string& ffmpeg);
    void plan_entry(const ComparisonEntry& entry, const VideoInfo& info, const std::string& ffmpeg);
    void plan_resolution_test(const ComparisonEntry& entry, const std::optional<std::string>& width_note,
                              const std::string& ffmpeg);
    // Queues `video`'s own job: `entry`'s comparison, or as it was `asked` for where lining up gave it its
    // range and leads.
    void queue_jobs(TestVideo& video, const ComparisonEntry& asked, const ComparisonEntry& entry,
                    const std::string& ffmpeg);
    void plan_other_display(const ComparisonEntry& entry, const std::string& ffmpeg);
    // Whether `video`'s scores may be read from the saved scores: those it
    // would save (TestVideo::save_scores).
    bool reads_saved(const TestVideo& video) const { return use_saved_ && video.save_scores; }
    // Marks the arguments that only some videos use as used by `video`.
    void note_argument_use(const VideoInfo& video);
    // --align on: a pair whose lengths alone differ, lined up by content (pair_alignment.h).
    // The entry to plan instead (its common length) where they line up from the start; none
    // where they do not, `video`'s error then saying what was found.
    std::optional<ComparisonEntry> aligned_entry(TestVideo& video, const ComparisonEntry& entry,
                                                 const std::string& ffmpeg);

    const CompareArguments& arguments_;
    const Settings& settings_;
    const VideoInfo& source_;
    const std::vector<CvvdpDisplayChoice>& displays_;
    const std::vector<std::string> asked_;
    // Whether the metrics were asked for by name (-m, or the list's): one
    // that cannot be calculated is then a failure, else a note.
    const bool metrics_named_;
    const PerceptualBackends backends_;
    const bool use_saved_;
    const bool save_;  // scores and records saved (not with --no-save or --no-cache)
    const std::filesystem::path cache_folder_;
    StreamReads& stream_reads_;
    const bool read_alignment_;  // a pair's saved alignment read (not with --no-cache; saved as save_ says)
    std::string ffprobe_;
    Progress* progress_ = nullptr;
    CancelToken cancel_;
    std::shared_ptr<std::atomic<RunStage>> stage_;
    // Each job's video: its index, and for CVVDP on a further display, which.
    std::vector<std::pair<std::size_t, std::optional<std::size_t>>> job_videos_;
    // The entries whose CVVDP is queued, by path, which CVVDP on a further
    // display is planned with: the video's index, and its options as asked
    // and as queued (with_queued_part).
    struct QueuedCvvdp {
        std::size_t video;
        VmafOptions asked;
        VmafOptions queued;
    };
    std::map<std::filesystem::path, QueuedCvvdp> cvvdp_queued_;
    // Whether the reference or a test video read so far is a raw stream or
    // raw YUV file (--fps), a raw YUV file (--size, --pix-fmt), or has film
    // grain (--film-grain); and whether any test video was read.
    bool raw_stream_used_ = false;
    bool raw_yuv_used_ = false;
    bool film_grain_used_ = false;
    bool vvc_used_ = false;
    // Whether --scale-to both or --film-grain both compared any file twice.
    bool scale_paired_ = false;
    bool film_grain_paired_ = false;
    bool test_video_read_ = false;
};

// One reference's comparisons: the command's REFERENCE and TESTs, or the
// rows of one reference in a --batch list. It does not move once made: its
// planner keeps a reference to `source`.
struct Comparison {
    std::filesystem::path reference;
    std::vector<std::filesystem::path> tests;
    // --list's entries, which `tests` are the videos of (each once, in order).
    std::optional<ComparisonList> list;
    // Each test file's row in the --batch list, by its index in `tests`;
    // empty without --batch. Not by the planner's videos: a file can be
    // several (--scale-to both, --film-grain both), and resolution tests
    // follow. Each video holds its own (TestVideo::batch_row).
    std::vector<const BatchRow*> rows;
    VideoInfo source;
    std::optional<ComparisonPlanner> planner;  // once the reference is read
    std::string error;  // why it is not compared (--batch: the others still are)
    std::string error_code{};  // error's (codes.h)
};

using Comparisons = std::vector<std::unique_ptr<Comparison>>;

// comparison_planner.cpp: `info` with --colour's colours where it gives
// them; the note on a video whose name nearly matches another's.
VideoInfo with_assumed_colour(VideoInfo info, const std::optional<std::string>& colour);
std::optional<std::string> near_miss_note(const TestVideo& video);
// The note on a video whose encode was cut a few lines off the reference's
// picture (shifted_crop).
std::optional<std::string> shifted_crop_note(const TestVideo& video);
// `options`, of CVVDP on a further display, over the part its video is
// scored over: where they ask for the part the video's own were `asked` for
// (range, leads, black bars), the range and the leads those were `queued`
// with, which lining up may have set. Another part asked for stays; a lead of
// its own given as a time is refused (std::runtime_error), as only a video is
// lined up around one.
VmafOptions with_queued_part(VmafOptions options, const VmafOptions& asked, const VmafOptions& queued);

// compare_options.cpp: why --model's file cannot be VMAF's model.
std::optional<std::string> model_file_wrong(const CompareArguments& arguments, const std::vector<std::string>& asked);

// How a compare command that got as far as its run ended.
struct CompareOutcome {
    bool cancelled = false;        // by Ctrl+C, the end of the input (--cancel-on-stdin-eof) or --timeout
    bool run_timed_out = false;    // --timeout cancelled it
    bool video_timed_out = false;  // --video-timeout stopped a video
    bool input_unread = false;     // a reference or a test video could not be read, or a pattern found nothing
    bool every_ok = true;          // every video got every metric asked for
    bool written = true;           // every file asked for, and the results
    bool gate_failed = false;      // --require, --fail-on-segments

    bool timed_out() const { return run_timed_out || video_timed_out; }
    // In the order exit_codes.cpp states for compare.
    int exit_code() const;
};

// compare.cpp: the comparisons the command asks for, their test videos found.
Comparisons comparisons_asked(const CompareArguments& arguments, const Settings& settings,
                              std::vector<BatchGroup>& groups);

// compare_outputs.cpp: the files the command reads and writes, the notes on
// options no comparison used, the results given, the notice of the run, the
// --name paths, the --log-file and the --save-list.
std::vector<OutputFile> output_files(const CompareArguments& arguments);
std::vector<InputFile> files_read(const CompareArguments& arguments);
std::optional<std::string> compare_outputs_refusal(const CompareArguments& arguments,
                                                    const Comparisons& comparisons);
std::vector<std::string> unused_argument_notes(const Comparisons& comparisons);
bool write_results(const CompareArguments& arguments, const Settings& settings, const Comparisons& comparisons,
                   bool cancelled, const std::optional<bool>& timed_out, const RunRecord& record,
                   const nlohmann::ordered_json& profile, const NameFields& fields,
                   StillsFfmpeg& stills_ffmpeg, Progress& progress);
void notify_of_run(const Settings& settings, const Comparisons& comparisons, bool cancelled, bool every_ok,
                   double seconds, Progress& progress);
std::optional<std::string> name_paths(CompareArguments& arguments, const Comparisons& comparisons,
                                      NameFields fields);
bool start_log_file(const std::filesystem::path& file, const std::vector<std::string>& command_line,
                    Progress& progress);
bool save_list(const std::filesystem::path& file, const Comparison& comparison);

// compare_outputs.cpp: the files' bitrate statistics, read for the reports that
// write them, and after the results the streams of the test videos saved.
void read_bitrate_stats(const std::vector<std::unique_ptr<Comparison>>& comparisons, const std::string& ffprobe,
                        const SavedScoresUse& saved, Progress& progress, const CancelToken& cancel);
void record_test_streams(const std::vector<std::unique_ptr<Comparison>>& comparisons,
                         const std::filesystem::path& cache_folder, Progress& progress, const CancelToken& cancel);

}  // namespace vml::cli

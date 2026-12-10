// The saved scores: scores kept on disk so that a run can reuse those
// calculated before instead of calculating them again. A port of the Python
// app's metric_cache.py (and the parts of result_cache.py the command line
// uses), on the same files, so that this app and the Python app (v2.0 and
// before) find what the other saved.
//
// Each comparison has a folder of its own, <base>/v2/<hash>, named by a hash
// of the two files' identities (file_identity) and the comparison recipe. It
// holds context.json, which describes the comparison, and one .npz file per
// metric score, named by the metric and a hash of its request.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/device.h"
#include "vml/results.h"

namespace vml {

struct Settings;

// The format of the saved scores this app reads and writes.
inline constexpr int metric_cache_format_version = 2;

// The black-bar rule a comparison's detected bars were cut by, as its
// context.json says it ("black_bars_rule"; 1 where it says none). 2: odd
// bars rounded up to even, as HandBrake rounds them. 3: an encode cropped
// when it was made is compared at its own size, not read as the source
// scaled (common_picture, issue #18). A record only: saved scores of an
// older rule are read as saved, never checked or calculated again for it (a
// new rule applies to new calculations; Recalculate makes them anew).
inline constexpr int black_bars_rule_version = 3;

// The folder the scores are saved in unless Settings name another:
// results_cache in app_data_folder() (settings.h).
std::filesystem::path default_cache_dir();
// The saved scores' folder Settings gives (its cache folder), else the
// default one.
std::filesystem::path cache_folder_of(const Settings& settings);

// How the saved scores find the comparisons a remuxed reference may be in:
// given a file and what stops the decoding, its video_fingerprint
// (file_fingerprint.h), made with the tools of the app or the command line.
// Five pictures are only a first check: such a comparison is taken only
// where its reference's whole stream is the one recorded
// (set_stream_fingerprinter). None set (the default): files are recognised
// by their path and by their sampled_file_hash only.
using VideoFingerprinter =
    std::function<std::optional<std::string>(const std::filesystem::path&, const CancelToken&)>;
void set_video_fingerprinter(VideoFingerprinter fingerprinter);

// Makes the video fingerprint of the reference `file` that saving scores of
// it under `base` in this process will record (identity.json), unless this
// process has it or a comparison saved under `base` recorded it: a run, whose
// user would otherwise wait for it after the scores, starts it as it starts.
// A save asking for it meanwhile waits for this one rather than decode it
// again. Stopped by `cancel`; what is stopped is not kept, and a save then
// makes it itself.
void fingerprint_ahead(const std::filesystem::path& file, const std::filesystem::path& base,
                       const CancelToken& cancel);

// How the saved scores recognise a test video or a reference remuxed (raw,
// MKV, MP4): given a file, a number of packets (0: all) and what stops the
// read, its stream_fingerprint (file_fingerprint.h). None set (the default,
// and Settings' "Recognize scored test videos even after they're remuxed"
// off): videos are recognised by their path and sampled_file_hash only, and
// nothing reads their streams.
using StreamFingerprinter =
    std::function<std::optional<std::string>(const std::filesystem::path&, int, const CancelToken&)>;
void set_stream_fingerprinter(StreamFingerprinter fingerprinter);

// How the lookups it is given to (load_result, other_cvvdp_scores) read a
// video's stream to know a remux of a saved one by. A whole stream takes as
// long as its file takes to read: minutes for a film over a network. Without
// `whole`, or given none of these (as when saving or clearing scores), a
// lookup reads no whole stream: only a stream's first packets, and where a
// remux could be told only by the whole stream, it finds nothing and says so
// (`whole_wanted`).
struct StreamReads {
    CancelToken cancel{};  // stops the reads
    bool whole = false;    // whole streams may be read
    std::function<void(const std::filesystem::path&)> announce{};  // told of each file before its whole stream is read
    // The lookups' answer: one of them found a saved comparison whose test
    // stream began as its test video's does, with the same reference and
    // settings, but could not read the whole stream to tell whether it is
    // that video remuxed or another encode. Never set back by a lookup.
    bool whole_wanted = false;
};

// Reads the stream fingerprints of the test video `distorted` and of the
// reference of each comparison under `base` saved for that file without
// them (the reference's only where its file is still as it was saved), and
// records them in those comparisons' identity.json: for a remux of either to
// keep their scores, and a reference matched by its pictures alone to be
// told from another with the same pictures there (a master re-exported with a
// few frames changed). store_result does not read them (each takes as long
// as reading the file: minutes for a long one over a network share): this is
// called after it, apart from the saving. Nothing is read where nothing
// needs it, nor a stream another comparison recorded for the same file; each
// file once a process, one whose read failed not again. `reading`, where
// given, is told of each file before its whole stream is read. Whether one
// was recorded.
bool record_streams(const std::filesystem::path& base, const std::filesystem::path& distorted,
                    const CancelToken& cancel = {},
                    const std::function<void(const std::filesystem::path&)>& reading = {});
// Whether record_streams would read anything for `distorted`: a comparison
// saved for it has no test stream recorded, or no reference stream, as one
// saved by a version before streams were (its files recorded since,
// record_saved_files) has none until read. Reads nothing of the files.
bool streams_wanted(const std::filesystem::path& base, const std::filesystem::path& distorted);

// This process deleted the comparison saved in `folder` itself (saved_results.h's
// delete_saved_comparison): the listing of the saved comparisons that
// recipe_directory keeps, to find files moved, renamed or remuxed, drops it.
void saved_comparison_deleted(const std::filesystem::path& folder);

// The hash that names a comparison's folder: of both files' identities and
// the recipe's.
std::string recipe_hash(const std::filesystem::path& source, const std::filesystem::path& distorted,
                        const ComparisonRecipe& recipe);

// The hash of a metric's request, which names its score's file.
std::string metric_identity_hash(const MetricRequestSpec& spec);

// The comparison's folder under `base`. One named as before 2026-10-03, by
// its scaling algorithm always, is renamed to it the first time it is asked
// for; if it cannot be renamed (it is open elsewhere), it is used where it
// is. Never another scaling algorithm's folder: its scores are not this
// comparison's. With none, a folder saved for the same files elsewhere
// (identity.json): the test video by its path or its sampled_file_hash, the
// reference by those or, where the test video matched, by its
// video_fingerprint and then its whole stream_fingerprint, so that a
// renamed, moved or copied file, and a remuxed reference, keep their
// scores. A file known by its sampled hash alone at another path or
// time is confirmed by its whole stream where one was recorded (and streams
// are read), else taken only with the size and time saved. Failing that, a test
// stream saved in another file (a remux) with the same recipe, reference
// and frame rate: by its stream_fingerprint's first packets, then the
// reference, then the whole stream. Its scores are then read and saved
// there. `reads`: how streams may be read for it (null: as StreamReads says
// of none).
std::filesystem::path recipe_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                       const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                       StreamReads* reads = nullptr);

// What the rules against known-wrong saved SSIMULACRA2, Butteraugli and
// CVVDP scores read of a video: its pixel format, transfer tag, chroma
// siting, colour matrix, range, height and primaries (video_infos).
struct ColourTags {
    std::string pix_fmt;
    std::string color_transfer;
    std::string chroma_location;
    std::string color_space;
    std::string color_range;
    int height = 0;
    std::string color_primaries{};  // last and defaulted: a list that leaves it out knows it is not read
};
ColourTags colour_tags_of(const VideoInfo& video);
std::vector<ColourTags> colour_tags(const VideoInfo& source, const VideoInfo& distorted);

// Whether a score made with `provenance` answers `spec`: made by a
// compatible implementation, and not known to be wrong for these videos,
// for a resolution test (`resolution_test`) too: its CPU SSIMULACRA2 and
// Butteraugli scores made before their process scaled the test picture are.
bool answers(const MetricRequestSpec& spec, const MetricProvenance& provenance, const std::vector<ColourTags>& infos,
             bool resolution_test);

// Whether a score of `key` made as `made` says (made_on_cpu) counts for
// the metric set to `choice` (nothing for a metric with no such choice,
// where any counts). SSIMULACRA2 and Butteraugli give
// different scores on the GPU and on the CPU, so set to CPU, only a CPU
// score counts, and set to GPU, a CPU score counts only where the GPU
// cannot calculate the metric (`gpu_can_score`).
bool made_as_chosen(const std::string& key, std::optional<Device> choice, const MetricProvenance& made,
                    const std::function<bool(const std::string&)>& gpu_can_score);

// The file of a comparison's `folder` that holds the score of `spec`: its
// request, VMAF's model included, names it (metric_identity_hash). A YUV
// metric's Y plane is the plain metric's score and is filed as that metric
// (saved_as, metrics.h): PSNR YUV's Y is in PSNR's file.
std::filesystem::path metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec);

// Whether a run asking for `spec` takes the saved score `file` of the
// comparison `folder`, made with `made`: a file the run reads for it
// (metric_path; for SSIMULACRA2 and Butteraugli, the file of the
// implementation that made it), answering the request, made where the metric
// is set to be calculated (`choice`, made_as_chosen), for a resolution test
// (`resolution_test`) or not. Saved Results' "the one the Videos tab would
// use".
bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, std::optional<Device> choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test);

// The scores of `result` that a run asking for `specs` keeps instead of
// calculating them again: those that exist, were made where their metric
// is set to be calculated (`backends`), and answer the request.
MetricResultSet reusable(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                         const PerceptualBackends& backends,
                         const std::function<bool(const std::string&)>& gpu_can_score,
                         const std::vector<ColourTags>& infos);

// The keys of the scores reusable() keeps, in the order of `specs`, without
// copying the scores: for the window, which asks for each row whenever the
// row is drawn.
std::vector<std::string> reusable_keys(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                                       const PerceptualBackends& backends,
                                       const std::function<bool(const std::string&)>& gpu_can_score,
                                       const std::vector<ColourTags>& infos);

// Saves a run's result in `base`: the comparison's context.json and the
// score of each request in `specs` the result has. Returns the comparison's
// folder. Scores made with another scaling algorithm that v2.4 to v3.1.1 left
// in that folder go to a folder of their own first, as they do before
// clear_metrics; a folder in their way is set aside in v2/.replaced, never
// deleted. Throws std::filesystem::filesystem_error (or std::runtime_error)
// when a file cannot be written, or those not moved.
std::filesystem::path store_result(const std::filesystem::path& base, const std::filesystem::path& source,
                                   const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                   const ComparisonResult& result, const std::string& label,
                                   const std::vector<MetricRequestSpec>& specs);

// The saved scores of `specs` for a comparison, with the comparison's
// details and its label; nothing when none are saved. `backends` says where
// SSIMULACRA2 and Butteraugli are set to be calculated: set to CPU, a Vship
// GPU score never answers. The saved scores of `supplemental` come too, for
// the metrics `specs` do not ask for: a metric asked for has its own saved
// score or none, or a score made another way (XPSNR of every frame for one
// of every n-th) would stand for it and never be calculated as asked.
// With black bars set to Source only, Auto's saved scores of the comparison
// answer where they are Source only's (Auto compared the test video at its
// whole frame), and the comparison's scores saved with another scaling
// algorithm or direction answer where it scaled neither video; except for
// the metric keys in `not_from_other_recipes`: those the user asked to
// calculate again, whose scores under this recipe are not saved yet.
// `reads`: how streams may be read to find the comparison (recipe_directory).
std::optional<std::pair<ComparisonResult, std::string>> load_result(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe, const std::vector<MetricRequestSpec>& specs, const PerceptualBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental = {}, const std::set<std::string>& not_from_other_recipes = {},
    StreamReads* reads = nullptr);

// A comparison saved before its files were recorded (identity.json, which
// an older version did not write): records them now, so that its scores are
// found when the files are renamed, moved or remuxed. It reads a few MB of
// each file and decodes five pictures of the reference (seconds for a 4K
// film, once per reference in a process), so it is called after the saved
// scores load_result found are shown, never before. Records too a file found
// by its whole stream at another path or time (moved, renamed, copied or
// remuxed), so that the next process finds it by its path without reading it
// again. Nothing to do for a comparison not saved, or already recorded.
// `reads`: how streams may be read to find the comparison (recipe_directory).
void record_saved_files(const std::filesystem::path& base, const std::filesystem::path& source,
                        const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                        StreamReads* reads = nullptr);

// Whether a file of a comparison's folder dates it: a comparison's saved
// time is its newest file's, but identity.json's. That one is a record of
// its videos (record_saved_files, record_streams) that a later lookup
// may write or rewrite, which is no save: it would move a comparison saved
// long ago to the top of the list and into a date range it was not saved in.
inline bool dates_saved_comparison(std::string_view file_name) { return file_name != "identity.json"; }

// CVVDP's scores saved for a comparison with other displays than the one
// its request in `specs` or `supplemental` models, each with the CVVDP
// parameters it was made with (the Python app's other_cvvdp_scores), and
// that request's parameters; nothing when neither asks for CVVDP. Never an
// answer for the request: a CVVDP score holds for its own display only.
// With black bars set to Source only, Auto's come too where load_result
// would take them, and so do another scaling algorithm's or direction's
// (not with "cvvdp" in `not_from_other_recipes`). `reads`: as load_result's.
struct OtherCvvdpScores {
    nlohmann::json parameters;                             // the request's
    std::vector<std::pair<CvvdpSettings, double>> scores;  // made for other displays
};
std::optional<OtherCvvdpScores> other_cvvdp_scores(const std::filesystem::path& base,
                                                   const std::filesystem::path& source,
                                                   const std::filesystem::path& distorted,
                                                   const ComparisonRecipe& recipe,
                                                   const std::vector<MetricRequestSpec>& specs,
                                                   const std::vector<MetricRequestSpec>& supplemental = {},
                                                   const std::set<std::string>& not_from_other_recipes = {},
                                                   StreamReads* reads = nullptr);

// Deletes a comparison's saved scores of `specs`, and those that would
// answer the same requests (another VMAF score made with the same model, a
// VMAF v1 score saved under VMAF's key, either implementation's SSIMULACRA2
// or Butteraugli), so that none comes back after a Recalculate; the folder
// goes with its last score. Returns how many files were deleted. Throws
// std::runtime_error where the folder's context.json cannot be read now: whose
// scores it holds is then not known.
int clear_metrics(const std::filesystem::path& base, const std::filesystem::path& source,
                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                  const std::vector<MetricRequestSpec>& specs);

// A token for a row's request to the saved scores: of the two files'
// identities, the recipe, the test video's frame rate (by which a remux of
// it is known: a lookup made before the video was read, without it, is made
// again) and each metric's request. The window refuses a saved result read
// under a token that is no longer the row's: a file or the row's settings
// changed while it was being read.
std::string lookup_token(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const AnalysisRequest& request);

// A saved score as its file holds it, whatever request it answers: its
// metric (the result's key), samples and provenance; and whether the Videos
// tab's lookup refuses it for its comparison (the context.json beside it)
// whatever it asks, and scores the videos again: one made from other
// pictures than the pair is decoded to now (its decoding marks: exact
// decoding, AV1 grain), or known to be wrong (FFmpeg's XPSNR above 8 bits,
// Vship 5.1's old colour mappings, a stale CPU score). Nothing for a file
// that cannot be read or is of another format. For browsing the saved
// results (saved_results.h), which need no request to read them by.
struct SavedScore {
    std::variant<FrameMetricResult, SequenceMetricResult> metric;
    bool outdated = false;
};
std::optional<SavedScore> read_saved_score(const std::filesystem::path& file);

// A score file read once for Saved Results' reports (saved_audit.h): its
// metadata whatever its format (null where the file can't be read), and its
// score as read_saved_score gives it, the comparison's context.json given
// (`context`, read once for all its files; null for none).
struct SavedScoreFileRead {
    nlohmann::json metadata;
    std::optional<SavedScore> score;
};
SavedScoreFileRead read_saved_score_file(const std::filesystem::path& file, const nlohmann::json& context);

// The comparison a saved folder's context.json describes: its result,
// without scores, and its label; nothing where there is no context.json, or
// one this app cannot read.
std::optional<std::pair<ComparisonResult, std::string>> saved_comparison(const std::filesystem::path& folder);
// The same from a context.json's data, read already.
std::optional<std::pair<ComparisonResult, std::string>> saved_comparison(const nlohmann::json& context);

// The sampled hash (file_fingerprint.h) a saved folder's identity.json
// records for its reference (`reference`) or test video: the key of their
// saved bitrate (bitrate_store.h). Empty where none is recorded.
std::string saved_content_hash(const std::filesystem::path& folder, bool reference);
// Whether `file`, whose sampled hash is the one the comparison saved in
// `folder` recorded for its reference (`reference`) or test video, is the
// file its scores were made from, by the lookups' rule: its path and size
// and time those recorded (or confirmed since); else, where its whole
// stream was recorded and streams are read, that stream (read here, stopped
// by `cancel`): true, or false for another stream (another file); else its
// size and time those recorded (same_size_and_time). Nothing where it
// cannot be told: the same samples, written since. For Relocate files.
std::optional<bool> saved_file_confirmed(const std::filesystem::path& folder, bool reference,
                                         const std::filesystem::path& file, const CancelToken& cancel = {});
// What a saved folder's identity.json records of its reference
// (`reference`) or test video, read once: its sampled hash (as
// saved_content_hash), and the file_identity texts (path, size and time) of
// the file its scores were made from, then of those confirmed since by their
// streams to be it. Empty where none is recorded.
struct SavedVideoIdentity {
    std::string content_hash;
    std::vector<std::string> files;
};
SavedVideoIdentity saved_video_identity(const std::filesystem::path& folder, bool reference);

// The bitrate statistics (bitrate_stats.h) of the reference (`reference`) or
// the test video of the comparison saved in `folder`, of the file its scores
// were saved for, from its bitrate saved under `base` (bitrate_store.h):
// nothing where none was saved, or only one read from another file of the
// same sampled hash (another size or time). The file is not read. `known`,
// where given, keeps what was found by the file's content and its size and
// time, so that a reference of many comparisons is loaded once; none found
// is not kept, as the bitrate may be saved later.
std::optional<BitrateStats> saved_bitrate_stats(const std::filesystem::path& base, const std::filesystem::path& folder,
                                                bool reference, SavedBitrateStats* known = nullptr);

// Whether the file at `path` is the reference (`reference`) or the test
// video of the comparison saved in `folder` as its identity.json recorded it
// (its path, size and time, or one confirmed since by its stream); true
// where it recorded none (saved before it was recorded), false where no
// file is there.
bool saved_file_at(const std::filesystem::path& folder, bool reference, const std::filesystem::path& path);

// Records that the reference (`source`) and/or the test video (`distorted`)
// of the comparison saved in `folder` are now at another path, the same
// files (saved_relocation.h checks that first): its context.json's paths and
// its identity.json's path identities are rewritten, nothing else of what
// they recorded (sampled hashes, fingerprints). context.json keeps its time,
// so the comparison keeps its saved date. The caller tells the index
// (saved_index::Change). Throws std::runtime_error (or a
// filesystem_error) where a file cannot be read or written; a comparison
// without an identity.json cannot be told to be the same files, and throws.
// A resolution test (its context.json's resample_target) is written as a new
// one's save writes it: `distorted` is the made-up path, its info and
// identity the reference's file (`source`, which must then be given too).
void rewrite_saved_paths(const std::filesystem::path& folder, const std::optional<std::filesystem::path>& source,
                         const std::optional<std::filesystem::path>& distorted);

// How many comparisons are saved under `base`, and the bytes their files
// and the saved bitrate (bitrate_store.h) take, for Settings; and each
// comparison's folder, when it was last saved (its newest file's time, as
// list_saved_comparisons has it) and its files' bytes, which the same walk
// reads at no cost (a directory entry carries its size and time): what a
// deletion by date would delete, said before it is asked for.
struct CacheSummary {
    struct Comparison {
        std::filesystem::path folder;
        std::chrono::system_clock::time_point saved;
        std::uintmax_t bytes = 0;
    };
    int comparisons = 0;
    std::uintmax_t bytes = 0;
    std::vector<Comparison> saved;  // newest first
};
// `stopped`, asked between the folders a first reading of the index reads
// (and between the files of a count without one), ends the count early
// with nothing counted: a window closed meanwhile does not wait for it.
CacheSummary cache_summary(const std::filesystem::path& base, const std::function<bool()>& stopped = {});

// Whether the reference of the comparison saved in `folder` is still where
// its scores were saved from: a file at its path, and the same file, as its
// identity.json recorded it (path, size and time, or else its sampled hash:
// touched or copied back since; where the comparison has one). Without it,
// nothing saved there can be calculated again: the scores saved are the
// only ones there are.
bool reference_where_saved(const std::filesystem::path& folder);

// The same check from what was read of the folder already (the index,
// saved_index.h): the reference's path as context.json says it, and the
// identity and sampled hash its identity.json recorded (empty for none).
bool reference_still_there(const std::filesystem::path& source, const std::string& recorded,
                           const std::string& sampled);

// What a delete of saved comparisons did: how many it deleted, and the
// folders of those it could not (one of their files open, say), each whole.
struct ClearedResults {
    int removed = 0;
    std::vector<std::filesystem::path> failed;
};

// Deletes every comparison saved under `base` (its v2 folder), each whole or
// not at all (saved_results.h's delete_saved_comparisons), and the saved
// bitrate (its bitrate folder) but that of the files of one that stays (all
// of it, where which ones stay could not be told); nothing else there.
ClearedResults clear_saved_results(const std::filesystem::path& base);

}  // namespace vml

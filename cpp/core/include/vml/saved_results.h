// The saved results (metric_cache.h) browsed: each comparison saved under
// a folder, with its score files, read back without a request (the Saved
// results tab). A metric can have more than one saved score (CVVDP for two
// displays; SSIMULACRA2 on the GPU and the CPU): the newest is taken unless
// another is chosen.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/metric_cache.h"
#include "vml/results.h"

namespace vml {

struct Settings;

// One score file of a saved comparison: <key>_<hash>.npz.
struct SavedScoreFile {
    std::filesystem::path file;
    std::string key;
    std::chrono::system_clock::time_point saved;
    std::uintmax_t bytes = 0;
};

struct SavedComparison {
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path source;
    std::filesystem::path distorted;
    std::chrono::system_clock::time_point saved;  // its newest file's
    std::uintmax_t bytes = 0;                     // its files'
    // Whether its reference is still where its scores were saved from
    // (metric_cache.h's reference_where_saved). Where not, its scores are the
    // only ones there are: they could not be calculated again.
    bool reference_found = true;
    // Whether reference_found was found out (ReferenceCheck::later leaves
    // it to references_found), and what that needs: the reference's
    // identity and sampled hash as its scores were saved (identity.json).
    bool reference_checked = true;
    std::string source_identity;
    std::string source_sampled;
    // By metric in the app's order, each metric's newest first.
    std::vector<SavedScoreFile> scores;

    // Its metrics, each once, in the app's order.
    std::vector<std::string> keys() const;
    // What the Saved Results filter (the tab's, and the command line's
    // `saved list --filter`) looks in: its label and its two files' paths.
    std::vector<std::string> filter_texts() const;
};

// Every comparison saved under `base` (its v2 folder), newest first; a
// folder without a context.json this app can read is left out. `stopped`,
// where given, is asked before each folder: once it says so, the listing
// ends with what it has (a listing nobody waits for any more, on a slow
// share, stops rather than reading every folder).
//
// Each one's reference is looked for (reference_found) before the list is
// given back, unless `references` says later: references are often on a
// share, where a first look waits on the server (seconds, its disks woken
// from sleep), and the list itself does not. Then reference_checked is
// false and references_found does it. A listing read from the folders, the
// index unusable, has always looked.
//
// With `unreadable` listed, a folder whose context.json this app can't read
// (broken, or written by a newer version) is listed too, for Settings' date
// range, which deletes what it counted: no label or videos, its reference
// counted as gone (nothing to score it again from).
enum class ReferenceCheck { now, later };
enum class UnreadableSaves { left_out, listed };
std::vector<SavedComparison> list_saved_comparisons(const std::filesystem::path& base,
                                                    const std::function<bool()>& stopped = {},
                                                    ReferenceCheck references = ReferenceCheck::now,
                                                    UnreadableSaves unreadable = UnreadableSaves::left_out);

// Whether each comparison's reference is still where its scores were saved
// from, in the list's order: each reference once (comparisons share them),
// several at a time (each waits on its share's server, not on the others).
// Those already checked keep what they have. Empty once `stopped` says so.
std::vector<bool> references_found(const std::vector<SavedComparison>& list,
                                   const std::function<bool()>& stopped = {});

// The comparison's result and label with one score per metric: the file
// `chosen` gives for it (one of its listed files), else its newest
// (score_files_in_load_order). A file that cannot be read, or
// whose score the Videos tab refuses (read_saved_score's `outdated`), is
// left out (the next newest of its metric stands in). Nothing when the
// context cannot be read. Each file is read by `read`: read_saved_score, or
// what was read of it already.
std::optional<std::pair<ComparisonResult, std::string>> load_saved_comparison(
    const SavedComparison& comparison, const std::map<std::string, std::filesystem::path>& chosen = {},
    const std::function<std::optional<SavedScore>(const std::filesystem::path&)>& read = read_saved_score);

// The saved files of the comparison's metric `key` in the order a load
// tries them: the one `chosen` gives for it first (where it is one of
// them), then the others as listed, newest first.
std::vector<const SavedScoreFile*> score_files_in_load_order(
    const SavedComparison& comparison, const std::string& key,
    const std::map<std::string, std::filesystem::path>& chosen);

// A saved score of a metric to choose among: its file, when it was saved,
// and how it was made (none where its file can't be read, or is out of
// date: never chosen).
struct SavedScoreChoice {
    std::filesystem::path file;
    std::chrono::system_clock::time_point saved;
    std::optional<MetricProvenance> provenance;
};

// Saved Results' Filter, the window's and `saved list --filter`'s: a
// comparison is shown when one of its filter_texts holds the text, the white
// space at its ends and case ignored (text_case.h), and on macOS how an
// accent is written (composed_as_typed); with no text, every one.
class SavedFilter {
public:
    explicit SavedFilter(std::string_view text);
    bool matches(const SavedComparison& comparison) const;

private:
    std::string folded_;  // the text without its surrounding space, case-folded
};

// The device whose scores a rule takes first (Settings::saved_score_device).
enum class DeviceRule { any, gpu, cpu };

// The rule Settings::saved_score_device's text names: "gpu", "cpu", and
// any for "any" or other text (Settings > Saved Results writes only those
// three).
DeviceRule device_rule_named(std::string_view text);

// The rule that picks one (Settings::saved_score_pick, _device, _engine).
struct SavedScoreRule {
    std::string pick = "videos";  // "videos", "newest" or "newest_app"
    DeviceRule device = DeviceRule::any;  // first, with "newest" and "newest_app"
    std::string engine = "any";   // "any", "app" or "ffmpeg": first, likewise
};

// The rule Settings > Saved Results gives.
SavedScoreRule saved_score_rule(const Settings& settings);

// The score `rule` uses among `choices` (those of one metric), or none where
// none is usable. "videos": the newest of those `videos_would_use` takes
// (the Videos tab's lookup, the window's), else as "newest". "newest": the
// newest; "newest_app": the one made by the newest version of the app
// (MetricProvenance::made_by), newest among equals; each with the device's,
// then the engine's, first.
std::optional<std::filesystem::path> pick_saved_score(
    const std::vector<SavedScoreChoice>& choices, const SavedScoreRule& rule,
    const std::function<bool(const SavedScoreChoice&)>& videos_would_use = {});

// The file of `key`'s score among `comparison`'s that `rule` picks
// (pick_saved_score): where it has several, each read by `score_of` (none:
// it can't be read) to see how it was made; with one, that one, usable or
// not; none where it has no score of `key`.
std::optional<std::filesystem::path> saved_score_by_rule(
    const SavedComparison& comparison, const std::string& key, const SavedScoreRule& rule,
    const std::function<const SavedScore*(const std::filesystem::path&)>& score_of,
    const std::function<bool(const SavedScoreChoice&)>& videos_would_use = {});

// The "videos" pick's question (pick_saved_score), as the Videos tab's
// lookup answers it: whether comparing `saved`'s videos with the Settings'
// defaults as they are now would take `choice` as `key`'s score: VMAF's
// model included, made where its metric is calculated now (run_takes).
// `gpu_can_score` says whether a Vship build has a GPU (the window: taken
// to be there until its check answers; the command line: checked when first
// asked). Each comparison's videos are read once, until forget(). One
// thread at a time.
class VideosWouldUse {
public:
    VideosWouldUse(const Settings& settings, std::function<bool(VshipBuild)> gpu_can_score);
    bool operator()(const SavedComparison& saved, const std::string& key, const SavedScoreChoice& choice);
    // The comparisons' videos read again when next asked (the list was read again).
    void forget() { videos_.clear(); }

private:
    const Settings& settings_;  // read at each question: the window's change as it is made
    std::function<bool(VshipBuild)> gpu_can_score_;
    // A comparison's two videos, and whether it is a resolution test.
    struct Videos {
        VideoInfo source;
        VideoInfo distorted;
        bool resolution_test = false;
    };
    // Each comparison's, or none where its run file can't be read.
    std::map<std::filesystem::path, std::optional<Videos>> videos_;
};

// Score files read once: a file read to choose among a metric's several
// scores is not read again to load it (readable or not).
using SavedScoreReads = std::map<std::filesystem::path, std::optional<SavedScore>>;

// The score of `file`, read the first time it is asked for and kept in
// `reads` (readable or not); nullptr where it cannot be read.
const SavedScore* read_once(SavedScoreReads& reads, const std::filesystem::path& file);

// The score of `file` as `reads` has it (readable or not), taken out, else
// read now. Taken out: a file listed under two keys (a YUV metric's Y,
// list_luma_planes) is read again, not handed out moved from.
std::optional<SavedScore> take_read(SavedScoreReads& reads, const std::filesystem::path& file);

// Each metric's file `rule` picks (saved_score_by_rule, the "videos" pick
// asking `videos_would_use`), the files read to choose kept in `reads`.
std::map<std::string, std::filesystem::path> saved_scores_by_rule(const SavedComparison& comparison,
                                                                  const SavedScoreRule& rule, SavedScoreReads& reads,
                                                                  VideosWouldUse* videos_would_use = nullptr);

// Deletes the comparison's folder, which must be one under `base`'s v2
// folder: whether it is gone. Whole or not at all: where one of its files
// is in use, either nothing of it is deleted (it is still listed), or it is
// moved out of the comparisons (v2/.deleted) and what was in use is deleted
// at the next delete.
bool delete_saved_comparison(const std::filesystem::path& base, const SavedComparison& comparison);

// Deletes each, as delete_saved_comparison does, the index brought up to
// date once for them all: whether each is gone, in the list's order. One
// that could not be deleted is tried once more after the others.
std::vector<bool> delete_saved_comparisons(const std::filesystem::path& base,
                                           const std::vector<SavedComparison>& comparisons);

// The same, counted. One that was gone already (deleted by another
// VideoMetricsLab since it was listed) is neither removed nor failed; where
// the saved results' folder no longer answers (an unplugged drive), each is
// failed.
ClearedResults delete_and_count(const std::filesystem::path& base, const std::vector<SavedComparison>& comparisons);

}  // namespace vml

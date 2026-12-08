// Export results (issue #8), from the Videos tab's and Metric Graphs'
// right-click menus alike: the same file, of every run the window shows, with
// each metric's score and the statistics Metric Graphs shows, in the shape
// the command line's --json writes (results_summary.h): as JSON, or as CSV
// with a row for each video. The scores, not the frames (the per-frame
// scores export has those).
#pragma once

#include <QString>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "graph_bundle.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/settings.h"
#include "vml/video.h"
#include "vml/weak_frames.h"

class QAction;
class QMenu;

namespace vml::app {

struct Dialogs;

enum class ResultsFormat { csv, json };

// CVVDP on a further display of a run: the display's preset, and the result
// of the row that scored CVVDP on it (a display companion's), with how it
// was made (its run's facts) and whether it came from saved scores (none
// where unknown).
struct ExportedDisplay {
    std::string name;
    std::shared_ptr<const ComparisonResult> result;
    std::shared_ptr<const RunFacts> facts{};
    std::optional<bool> from_saved_scores{};
};

// A run to export: its result, the name the window gives it, why each
// metric that failed on its last run did, the preset of the display its
// CVVDP score is for (none without one), CVVDP on further displays, how
// it was made: its run's facts and the run's record (none where unknown),
// for a row that scores another row's file another way (a film grain
// twin, a "Test both" companion, a further CVVDP display), that file, and
// whether its scores came from saved scores (none where unknown: a saved
// run's).
struct ExportedRun {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    std::map<std::string, QString> failures{};
    std::string cvvdp_display{};
    std::vector<ExportedDisplay> other_displays{};
    std::shared_ptr<const RunFacts> facts{};
    std::shared_ptr<const RunRecord> record{};
    std::optional<std::filesystem::path> variant_of{};
    std::optional<bool> from_saved_scores{};
    // The saved comparison it is (Saved Results'), whose files' bitrate is
    // as it was saved with it; none for the Videos table's.
    std::optional<std::filesystem::path> saved_folder{};
};

// A file's bitrate statistics as the window knows them
// (MainWindow::bitrate_stats_of): of `file`, the reference (`reference`) or
// the test video of `result`, of the saved comparison in `saved_folder`
// (none: not a saved one). None where they are not known.
using BitrateLookup = std::function<std::optional<BitrateStats>(
    const std::filesystem::path& file, bool reference, const ComparisonResult& result,
    const std::optional<std::filesystem::path>& saved_folder)>;

// The test video's file of `result` whose bitrate it has: its own, or
// (`variant_of`) the file a companion row scores another way; none for a
// resolution test, which has no test file of its own.
std::optional<std::filesystem::path> bitrate_file(const ComparisonResult& result,
                                                  const std::optional<std::filesystem::path>& variant_of = {});
// The files whose bitrate an export of `results` reports: each one's
// reference and test video (bitrate_file, of the test file given with it:
// BundleVideo::path, ExportedRun::variant_of), each once.
std::vector<std::filesystem::path> bitrate_files_of(
    const std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>>& results);
// The bitrate statistics of an export's video (`video`, its place in the
// export's videos): of its reference (`reference`), or its test video.
using VideoBitrate = std::function<std::optional<BitrateStats>(std::size_t video, bool reference)>;

// One look-up of a file's bitrate statistics: BitrateLookup's arguments.
struct BitrateQuery {
    std::filesystem::path file;
    bool reference = false;
    const ComparisonResult* result = nullptr;
    std::optional<std::filesystem::path> saved_folder{};
};
// What `bitrate` answers to `query`.
std::optional<BitrateStats> looked_up(const BitrateLookup& bitrate, const BitrateQuery& query);
// The look-ups of a comparison's two files: its test video's (bitrate_file,
// of `test_file`; none for a resolution test) and its reference's, of the
// saved comparison in `saved_folder` (none: not a saved one).
struct VideoQueries {
    std::optional<BitrateQuery> test;
    BitrateQuery reference;
};
VideoQueries video_queries(const ComparisonResult& result, const std::optional<std::filesystem::path>& test_file,
                           const std::optional<std::filesystem::path>& saved_folder);
// `live`'s answers to `queries`, asked now, then given on any thread: the
// window's look-up reads the Bitrate tab, on the window's thread, and an
// export's reports are made on the write queue's. A query not asked now is
// a bug: logged, and answered with none. None where `live` is none.
BitrateLookup frozen_bitrate(const BitrateLookup& live, const std::vector<BitrateQuery>& queries);

// The runs as one document: the reference the Videos tab compares with
// (none without one), the window's runs they came from with the machine
// (the latest run's, or `machine` without one), and an entry for each run,
// which names its own and records how it was made (run_record.h); each
// file's bitrate statistics as `bitrate` finds them (none: null).
nlohmann::ordered_json export_document(const std::optional<VideoInfo>& reference, const std::vector<ExportedRun>& runs,
                                       const MachineFacts& machine, const BitrateLookup& bitrate = {});
// The look-ups export_document makes of `runs` with `reference`.
std::vector<BitrateQuery> document_lookups(const std::optional<VideoInfo>& reference,
                                           const std::vector<ExportedRun>& runs);

// A results document made off the window's thread, in two steps: prepared
// on the window's thread once its files' bitrate is read (their statistics
// and the machine read there), it gives what makes it, on any thread.
using MakeDocument = std::function<nlohmann::ordered_json()>;
using PrepareDocument = std::function<MakeDocument()>;
// export_document's, of `runs` with `reference`: `machine` and `bitrate`
// asked as it is prepared.
PrepareDocument document_preparer(std::optional<VideoInfo> reference, std::vector<ExportedRun> runs,
                                  std::function<MachineFacts()> machine, BitrateLookup bitrate);

// What an export includes (Settings > Storage > Exports include), as the
// right-click menus say it: the kinds of `items` (exported_items), in a
// list: "results, graphs and weak segments". Empty when nothing is ticked.
QString export_contents(const std::vector<std::string>& items);

// The right-click menus' exports, named after what they include: of the
// video clicked, of all the videos (the Videos tab's run), or of the ones
// selected (Saved results). With nothing ticked, says where to tick it.
enum class ExportScope { this_video, all_videos, selected_videos };
QString export_action_text(ExportScope scope, const std::vector<std::string>& items);

// An export item's name as Settings' Exports include and the Export panel
// tick it ("Results", "Per-frame scores", ...), by its export_item_keys key.
QString export_item_title(const std::string& key);

// Why an export cannot be made, said on the greyed item or icon before the
// click (its tooltip), or on the indicator: no test video scored yet; graphs
// or weak segments of test videos of several references.
QString nothing_scored_text();
QString one_reference_text();

// The condition weak segments of `results` are found by where none of
// `rules`' conditions is on a metric any of them has scores of (a profile
// with no condition included): the starting condition on Settings'
// graph_metric where scored, else on the first (starting_condition_for, as
// the command line's --segments saved takes it). Nothing where one is.
std::optional<WeakCondition> report_starting_condition(const Settings& settings, const SegmentRules& rules,
                                                       const std::vector<const ComparisonResult*>& results);
// The note said with an export's files where its weak segments took
// `condition` (report_starting_condition), in the command line's words.
QString starting_condition_text(const QString& name, const WeakCondition& condition);

// Whether a row's run is one to export (MainWindow::scored_video): each of
// the metrics `requested` (ticked) has its score from the run (`kept`) or
// failed on that run (`failed`), and at least one has its score. A metric
// ticked since the run, never calculated, holds it back; one that failed
// does not, or the scores beside it could never be exported, nor by
// Settings' after-run export.
bool settled_for_export(const std::vector<std::string>& requested, const std::vector<std::string>& kept,
                        const std::vector<std::string>& failed);

// An export's files written into `folder` (one the user chose, or Settings'
// after-run export's), replacing none there: where any of their names is
// taken, by another video's export of the same file name say, they are all
// numbered alike (unique_output_names). The paths written. Throws
// std::runtime_error on a file that could not be written.
std::vector<std::filesystem::path> write_loose_export(const std::filesystem::path& folder,
                                                      const std::vector<BundleFile>& files);

// The files of an archive of several videos laid out: each video's own
// files, named "<name> - ..." (`names`, bundle_names': its graphs, per-frame
// scores and worst frames), in a folder of its name ("<name>/..."); the files
// of all of them together where they are: those named "<stem>.<extension>"
// for a stem of `shared` (the results, the weak segments report: a test
// video may be named as the reference they are named after), and the rest
// named after no video ("All test videos - ..."). Names are matched longest
// first, so that a video "a - b" keeps its files from a video "a". No
// `names`: as they are (one video's export).
std::vector<BundleFile> in_video_folders(std::vector<BundleFile> files, const std::vector<QString>& names,
                                         const std::vector<std::string>& shared);

// An export's score summary files: one of all `videos` named after `name`
// (export_files') where they share a reference; else one for each reference
// (a video's result's source, `reference` where it has none), named after
// it as the command line's --score-summary names them, a second reference of
// the same name numbered ("clip (2) - score summary"). Each file's stem,
// and its videos' places in `videos`, in their order.
struct SummaryFile {
    std::string stem;
    std::vector<std::size_t> videos;
};
std::vector<SummaryFile> score_summary_files(const std::vector<BundleVideo>& videos,
                                             const std::filesystem::path& reference, const QString& name);

// The stems of an archive's files of all its videos together, named after
// `name` (export_files'): its results, its score summaries (one for each
// reference of `videos`: score_summary_files) and its weak segments report.
std::vector<std::string> shared_stems(const QString& name, const std::vector<BundleVideo>& videos = {},
                                      const std::filesystem::path& reference = {});

// A video's files of its frames in an export, made only as they are written
// (made_files), on the file-write queue: a 2-hour video's per-frame scores
// take most of a second, and its worst frames a tenth, which the window's
// thread would wait, and an export cancelled in its save dialog too.
// - Per-frame scores (worst_dips 0): "<stem>.json", "<stem>.csv", added
//   after the other files.
// - Worst frames of every metric, of `worst_dips` dips each: made into the
//   files listed for them where they are (json_at, csv_at), so that the
//   export's files keep their order.
struct FrameFiles {
    std::shared_ptr<const ComparisonResult> result;
    std::string stem;
    bool json = false;
    bool csv = false;
    std::size_t worst_dips = 0;
    std::size_t json_at = 0;
    std::size_t csv_at = 0;
};
// `files`, with each of `frames`' files made now.
std::vector<BundleFile> made_files(std::vector<BundleFile> files, const std::vector<FrameFiles>& frames);

// The files of an export besides its graphs, as Settings' Exports include
// (exported_items) and its formats say, named after `name`: the results
// (`document`, made only when they're included), each video's worst frames
// of every metric ("<video> - worst frames", Settings' graph_worst_frames
// dips each: listed empty, and in `frames` to be made later), and the weak
// segments by `rules` of the one video, or (`several`) a report of all of
// `videos`; each video's per-frame scores ("<video> - frames", named as its
// graphs are) in `frames`, made later. Where none of `rules`' conditions is
// on a metric scored, the weak segments take the starting condition
// (report_starting_condition), put in `taken`. The score summary's files'
// bitrate statistics as `bitrate` finds them.
std::vector<BundleFile> export_files(const Settings& settings, const std::vector<BundleVideo>& videos,
                                     const std::filesystem::path& reference,
                                     const std::function<nlohmann::ordered_json()>& document, const SegmentRules& rules,
                                     bool several, const QString& name, std::vector<FrameFiles>& frames,
                                     std::optional<WeakCondition>& taken, const VideoBitrate& bitrate = {});

// Whether export_files makes a results or a score summary file of `videos`:
// either is included (exported_items) with JSON or CSV ticked, the score
// summary only with a video. Their bitrate statistics are those found as
// they are made.
bool export_files_report(const Settings& settings, const std::vector<BundleVideo>& videos);

// The weak segments' starting condition export_files takes (its `taken`),
// none where it makes no weak segments.
std::optional<WeakCondition> export_files_condition(const Settings& settings, const std::vector<BundleVideo>& videos,
                                                    const SegmentRules& rules);

}  // namespace vml::app

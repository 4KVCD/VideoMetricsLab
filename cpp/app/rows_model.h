// The Videos list's data: its rows, in the table's order, each with its
// video, options and results, and the reference they are compared with. The
// rules every copy of a video's details follows are here; the table that
// shows the rows, and what the window does as they change, stay in the
// window (main_window_rows.cpp, main_window_source.cpp).
#pragma once

#include <QString>

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "row_state.h"
#include "vml/cancel.h"
#include "vml/compared_range.h"
#include "vml/cvvdp.h"
#include "vml/options.h"
#include "vml/pair_alignment.h"
#include "vml/picture_placement.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/video.h"

namespace vml::app {

// A run's own line on Metric Graphs: a name no other run has.
std::string new_graph_identity();

// A row's own entry in Video Compare.
std::string new_frame_identity();

// A run's result on a row.
struct CompletedRun {
    ComparisonResult result;
    // A video's result so far, during its run; its line is updated in place
    // when the rest arrives.
    bool partial = false;
    // Its line on Metric Graphs, kept by a run that replaces it to update
    // the same line (its colour and whether it is hidden stay).
    std::string graph_identity = new_graph_identity();
    // Its name in saved runs and the graphs: the test video's, or the one a
    // saved run or saved scores were given.
    QString label;
    // Each metric column's score, and how many of its frames scored infinity
    // (no difference from the reference found) of how many it has: worked out
    // once, as a long video's take a while and its row is drawn again and
    // again.
    std::map<int, std::optional<double>> scores;
    std::map<int, std::pair<long long, long long>> identical;
    // How it was made, for Export results (run_record.h): its run's facts
    // and the run's record; none for saved scores (whose facts are the
    // row's request as it is exported: saved_facts) or a saved run loaded.
    std::shared_ptr<const RunFacts> facts;
    std::shared_ptr<const RunRecord> record;
    bool from_saved_scores = false;
    // With from_saved_scores, the metrics the saved scores held as they were
    // found, before the row's own were kept beside them: those saved again
    // with their frames once counted (MainWindow::resave_target_of).
    std::vector<std::string> saved_keys;
    // Its test video's shift off the reference's picture (compared_picture_shift), worked out once its run is
    // whole, as it reads the black bars' store and the row is drawn again and again: unset until then.
    mutable std::optional<std::optional<PictureShift>> picture_shift;
};

// One row of the test-video table: the video, its options and its results.
// A test video whose length differs from the reference's, lined up with it
// by content (pair_alignment.h; MainWindow::start_alignment_checks): the
// check under way, or what it found, for the reference it was made against.
struct RowAlignment {
    // put_off: cancelled for a run, not by the user's Cancel (stopped), and
    // started again once the run ends.
    // needs_whole_read: not lined up, as its videos can't be read from the
    // middle and Settings' "Align by reading whole videos where needed" was
    // off (WholeReadNeeded); checked again once that changes.
    enum class State { checking, put_off, done, failed, stopped, needs_whole_read };
    State state = State::checking;
    std::filesystem::path reference;  // the reference file it is of
    int id = 0;                       // the check's: its answer is for the rows that hold it, an older one's dropped
    int percent = 0;
    std::optional<PairAlignment> found;  // done
    QString error;                       // failed: why
    CropChoice crops;                    // the black bars it was checked with
    bool whole_reads = true;             // Settings' align_whole_video it was checked with
    std::optional<long long> center;     // the place it was looked for around (a lead typed as a time)
    // The range it set the row to, its common length (once: a range the user
    // changes afterwards stays theirs).
    std::optional<ComparedRange> applied;
    // The leads it set with that range (an offset: one video's first frames
    // passed over), taken back with it.
    Leads applied_leads;
    // Cancels the check once the last row that holds it goes, or lets go of it.
    struct Stopper {
        CancelToken cancel;
        ~Stopper() { cancel.cancel(); }
    };
    std::shared_ptr<Stopper> stopper;
};

struct RowData {
    std::filesystem::path path;
    // The file actually decoded, when `path` is a made-up stand-in (a "Test
    // both directions" companion row, a resolution test): the saved scores
    // are looked up under it.
    std::optional<std::filesystem::path> media_path;
    std::optional<VideoInfo> video_info;
    // Whether its frame rate was asked for as it was added (a raw stream that
    // stores none): after a Cancel, only Calculate metrics asks again.
    bool frame_rate_asked = false;
    VmafOptions options;
    // The reference its range and its leads in frames were set against, and
    // that one's frame rate: they say how this video pairs with that one, so
    // another reference file takes them away (settle_alignment). Nothing
    // until the row has met a reference.
    struct PairedReference {
        std::filesystem::path path;
        double fps = 0.0;
    };
    std::optional<PairedReference> paired_with;
    // The range the app set: the common length lining up found, or a saved
    // run's or a comparison file's range. The row's range was typed by the
    // user where it is another one; a typed range outlives its reference.
    std::optional<ComparedRange> given_range;
    // The range before the Range unit was last switched, restored where the
    // range is switched back with no edit (switch_range_unit).
    std::optional<ComparedRange> range_before_unit_switch;
    // The metrics not run by FFmpeg that the row has ticked.
    std::set<std::string> extra_metric_keys;
    // The display CVVDP models for this row: part of what a CVVDP score
    // means, so part of its saved scores' identity.
    CvvdpSettings cvvdp;
    // CVVDP's scores saved for this comparison with other displays, for the
    // CVVDP cell's tooltip while the row's own display has none.
    std::vector<std::pair<CvvdpSettings, double>> cvvdp_elsewhere;
    // The CVVDP preset the row was given, if any: only tells apart presets
    // with the same display.
    std::string cvvdp_preset;
    // Whether the row's display follows the reference, SDR or HDR (the
    // Automatic default: automatic_cvvdp_preset), until it is given a
    // display of its own.
    bool cvvdp_automatic = false;
    std::optional<RowState> analysis_status;
    // An FFmpeg error, or how many frames a loaded result holds: shown on
    // the file name, the one cell about the whole row.
    QString status_detail;
    // Why each metric failed on the last run, by key, for its red cell.
    std::map<std::string, QString> metric_failures;
    // The scores of the row's last run; nothing before one.
    std::shared_ptr<CompletedRun> completed_run;
    // Its entry in Video Compare while it has no run.
    std::string frame_identity = new_frame_identity();
    // True only for a "Test both" companion row, whose scale direction was
    // set on purpose to the direction the row stands for.
    bool scale_direction_pinned = false;
    // For a row added to score a test video with the other film grain choice
    // (synthetic_film_grain_variant_path): the path of the video's own row.
    // Its choice is held, as its name says it, and so is the video's own
    // row's while the twin is in the table (film_grain_twinned): the two
    // always compare with and without.
    std::optional<std::filesystem::path> film_grain_twin_of;
    // The film grain choice a comparison file gave it (Open comparison),
    // taken in place of Settings' default once it is read.
    std::optional<bool> film_grain_from_list;
    // For a row added to score CVVDP alone on another display
    // (synthetic_cvvdp_display_variant_path): the path of the row it scores
    // the display for, whose entry lists it in Export results.
    std::optional<std::filesystem::path> cvvdp_display_of;
    // The metrics (keys) a Recalculate forgot, by the recipe they were
    // forgotten for (its identity's JSON), where another recipe's saved
    // scores would answer them (load_result): Auto's for Source only, the
    // whole videos' for a range, another scaling algorithm's or direction's
    // where nothing is scaled. Never taken from those for that recipe, even
    // once the new scores are saved (its own folder answers first then;
    // emptied at the save, the set would let the others back in while the
    // save is still being written); another range of the row still takes
    // them. Cleared when the reference changes (forget_recalculations_unless).
    // Not kept when the app closes: after a restart the other recipes' scores
    // answer them again, which are the same scores.
    std::map<std::string, std::set<std::string>> forgotten_metrics;
    // Its length differs from the reference's: lined up by content, or being.
    std::optional<RowAlignment> alignment;

    // The file the saved scores are looked up under: the real file when the
    // row's own path is a made-up stand-in.
    const std::filesystem::path& identity_path() const { return media_path ? *media_path : path; }
};

// The rows and the reference. Held by pointer: work that outlives a reorder
// (a read, a run) finds its row by identity or by path, never by position.
// Read like a vector of rows. `const` keeps the list as it is, not the rows:
// callers edit a row's data in place through its pointer.
class RowsModel {
public:
    using Rows = std::vector<std::shared_ptr<RowData>>;

    std::size_t size() const { return rows_.size(); }
    bool empty() const { return rows_.empty(); }
    const std::shared_ptr<RowData>& operator[](std::size_t row) const { return rows_[row]; }
    Rows::const_iterator begin() const { return rows_.begin(); }
    Rows::const_iterator end() const { return rows_.end(); }

    void append(std::shared_ptr<RowData> row) { rows_.push_back(std::move(row)); }
    void remove(std::size_t row) { rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(row)); }
    void clear() { rows_.clear(); }
    // Row i takes the place of row order[i]. False, and nothing moves, unless
    // `order` names every row once and moves at least one.
    bool reorder(const std::vector<int>& order);

    // Rows an action is about, held while it waits for an answer: by the rows themselves, as their numbers may
    // name others by the time it comes.
    using Held = std::vector<std::weak_ptr<RowData>>;
    Held hold(const std::vector<int>& rows) const;
    // Where the rows held are now, in the order held; those gone left out.
    std::vector<int> still_listed(const Held& held) const;

    // The reference: none until one is read, and again when it is cleared.
    const std::optional<VideoInfo>& reference() const { return reference_; }
    void set_reference(VideoInfo info) { reference_ = std::move(info); }
    void clear_reference() { reference_.reset(); }
    // Whether the reference is compared with its film grain (a VVC video's).
    void set_reference_film_grain(bool with);
    // A raw reference stream's frame rate, entered (VideoInfo::set_frame_rate).
    void set_reference_frame_rate(double frames_per_second);

    // A bit rate sampled for a file (VideoReads' rate_estimated): every copy
    // of the file's details takes it, as film grain twins and resolution
    // tests share a file, a reference can also be a test video, and the
    // results made from them carry their own copies. Says which copies the
    // window shows changed: the reference, and the rows whose own video is
    // the file.
    struct RateTaken {
        bool reference = false;
        std::vector<std::size_t> rows;
    };
    RateTaken take_rate(const VideoInfo& estimate);
    // A file's details, read again (vml::take_read_details), for every copy
    // of that file: the reference's, its rows', and their results'. True
    // when any copy changed.
    bool take_read_details(const VideoInfo& read);
    // `info` takes the latest rate of its file: the reference's, or else the
    // first row's of the same file. Unchanged for a file not in the list.
    void take_current_rate(VideoInfo& info) const;
    void take_current_rates(ComparisonResult& result) const {
        take_current_rate(result.source_info);
        take_current_rate(result.distorted_info);
    }
    // The files `row`'s scores are of, as the Bitrate Viewer is given a
    // run's (BitratePanel::add_and_analyze): the reference first, then the
    // file the row decodes, each as read now. A resolution test has no file
    // of its own, and a row not read yet gives the reference alone; nothing
    // without a reference.
    std::vector<VideoInfo> scored_files(const RowData& row) const;

private:
    Rows rows_;
    std::optional<VideoInfo> reference_;
};

}  // namespace vml::app

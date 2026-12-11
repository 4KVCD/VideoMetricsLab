// The window's run as far as its bookkeeping goes: its jobs (each test
// video's row, with the options and display it started with, where it saves
// and its facts), the rows ticked for it, the saved rows it counts, how many
// videos failed, its clock with its pauses, its record, and how far each
// video has got. The window starts the run (comparison_run.h), shows its
// events on the rows, the graph and the status line, and reads what it shows
// from here (main_window_run.cpp). Times are on the window's clock, in
// seconds, passed in as `now`; nothing here reads a clock.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <QString>

#include "rows_model.h"
#include "run_badge.h"
#include "vml/comparison_run.h"
#include "vml/job_runner.h"
#include "vml/run_record.h"
#include "vml/video_state.h"
#include "vml/video_view.h"

namespace vml::app {

class WindowRun {
public:
    // A test video of the run, by the ComparisonRun's job index. Its row is
    // held as the row, not a position, so that a row moved or removed during
    // the run never takes another's result.
    struct Job {
        std::shared_ptr<RowData> row;
        VmafOptions options;  // as the video started
        CvvdpSettings cvvdp;
        std::optional<SaveTarget> save;         // set as the run starts (set_save)
        std::shared_ptr<const RunFacts> facts;  // run_events::JobFacts, just before its result
    };
    // A checked row answered by saved scores alone, whose frames the run
    // counts after its jobs (RunRequest::saved), with the result whose copy
    // it counts: a row that has another by then keeps that one.
    struct SavedRow {
        std::shared_ptr<RowData> row;
        std::shared_ptr<CompletedRun> counted;
    };
    // How far each video has got, by job index; emptied as a run starts.
    struct Progress {
        std::vector<int> running;  // in the order they started
        std::set<int> finished;
        // Over too: cut short by the run's cancel, what had finished kept
        // (a cancelled run's result): canceled, not done.
        std::set<int> cut;
        // What each does, as it last said, and when that was on the run's clock (elapsed).
        struct Told {
            VideoState state;
            double at = 0.0;
        };
        std::map<int, Told> states;
        // As the states were when Pause was clicked, while it lasts: what is said to be paused stands still, though
        // its scorers may go through some frames yet.
        std::map<int, Told> paused;
        // What was done instead for each video where a GPU route or the app's decoder failed (its reason in the
        // engine's English): on its row once it is over, and counted in the run's end message.
        std::map<int, std::vector<BackupUsed>> backups;
    };

    // A run of `job_rows`, each with its row's options and display now, for
    // the ticked rows `checked`, of which `skipped` were left out as they had
    // every score. The saves are set apart (set_save); the saved rows to
    // count are left as they are (set_saved_rows).
    void start(std::vector<std::shared_ptr<RowData>> job_rows, std::vector<std::shared_ptr<RowData>> checked,
               int skipped, double now, std::string started_utc);
    // A run that only counts saved_rows()'s frames, for the ticked rows
    // `checked`: no jobs, the clock, counts and record left as they are.
    void start_count(std::vector<std::shared_ptr<RowData>> checked);
    void end_count() { counting_only_ = false; }
    // Whether the run only counts saved_rows()'s frames (start_count).
    bool counting_only() const { return counting_only_; }

    const std::vector<Job>& jobs() const { return jobs_; }
    const std::shared_ptr<RowData>& job_row(int index) const { return jobs_[static_cast<std::size_t>(index)].row; }
    // The job of `row_data`, if it is one of the run's.
    std::optional<std::size_t> job_of(const RowData* row_data) const;
    void set_save(std::size_t job, std::optional<SaveTarget> save) { jobs_[job].save = std::move(save); }
    void set_facts(std::size_t job, std::shared_ptr<const RunFacts> facts) { jobs_[job].facts = std::move(facts); }
    // The rows ticked when the run started, those already scored too: their
    // results go to the graph when it ends.
    const std::vector<std::shared_ptr<RowData>>& checked() const { return checked_; }
    const std::vector<SavedRow>& saved_rows() const { return saved_rows_; }
    void set_saved_rows(std::vector<SavedRow> saved) { saved_rows_ = std::move(saved); }
    void clear_saved_rows() { saved_rows_.clear(); }

    // The counts: videos that failed, wholly or in part, and whether the run
    // was cancelled (run_events::RunCancelled).
    void job_failed() { ++failed_; }
    void job_partly_failed() { ++partly_failed_; }
    void note_cancelled() { cancelled_ = true; }
    int failed() const { return failed_; }
    int partly_failed() const { return partly_failed_; }
    bool cancelled() const { return cancelled_; }
    // Cancel was clicked: from then on, until the next run, the progress
    // stays where the run was at the click (counts' fraction), as the videos
    // still under way stop. Before cancelled(), which comes as the run ends.
    void request_cancel();
    bool cancel_requested() const { return cancel_requested_; }
    // Whether the video's facts (just before its result) have a metric the
    // cancel stopped: its result is what had finished.
    bool cut_by_cancel(int index) const;

    // The clock, its pauses left out of elapsed(): nothing before a run.
    void pause(double now) {
        paused_since_ = now;
        progress_.paused = progress_.states;
    }
    void resume(double now);
    std::optional<double> elapsed(double now) const;
    // The run's record, completed as it ends (complete_record), for the
    // CompletedRuns it makes; nothing before a run.
    const std::shared_ptr<RunRecord>& record() const { return record_; }
    // Its end, length and pauses (a pause still open as it ended too), and
    // `machine`, the machine with the FFmpeg it used.
    void complete_record(double now, std::string finished_utc, MachineFacts machine);

    const Progress& progress() const { return progress_; }
    bool over(int index) const { return progress_.finished.contains(index) || progress_.cut.contains(index); }
    void job_started(int index);
    // What a video does now, as it says at `now`. Its backup methods are kept for its row (Progress::backups).
    void set_state(int index, VideoState state, double now);
    // What is shown of it at `now`, under the user's Pause or Cancel; nothing before it has said anything.
    std::optional<VideoView> view(int index, double now) const;
    // Takes a video out of the live figures: finished, or `cut` short by the
    // run's cancel (counted as canceled).
    void mark_over(int index, bool cut = false);
    int videos_in_progress() const;
    RunCounts counts() const;

    // The queue in counts, `running` of them in progress, and with `now` the
    // time it has taken (summary's comment).
    QString summary(int running, std::optional<double> now = {}) const;
    // How the run ended and how long it took, `backups` videos scored whole
    // with a backup method.
    QString end_message(int backups, double now) const;
    // The same with how many videos there were, for the progress button.
    QString end_details(int backups, double now) const;
    // The name a video is shown with.
    QString job_label(int index) const;

private:
    // The video's state that is shown: its last, or while paused the one at the click; null before it has any.
    const Progress::Told* shown_state(int index) const;
    // Whether the run has scores to keep: of a video that ended, or of one
    // its cancel cut short.
    bool has_scores() const;
    // " (2 already scored, not recalculated)"; empty where none was left out.
    QString skipped_text() const;

    std::vector<Job> jobs_;
    std::vector<std::shared_ptr<RowData>> checked_;
    std::vector<SavedRow> saved_rows_;
    bool counting_only_ = false;
    int failed_ = 0;
    int partly_failed_ = 0;  // videos with some metrics failed, the rest scored
    int skipped_ = 0;        // ticked videos left out, as they had every score
    bool cancelled_ = false;
    bool cancel_requested_ = false;
    double fraction_at_cancel_ = 0.0;  // counts' fraction as Cancel was clicked
    // Started, paused in all, paused since.
    std::optional<double> started_at_;
    double paused_total_ = 0;
    std::optional<double> paused_since_;
    std::shared_ptr<RunRecord> record_;
    Progress progress_;
};

}  // namespace vml::app

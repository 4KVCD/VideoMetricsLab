// Bookkeeping for an active or completed GUI scoring run: job snapshots,
// checked/saved rows, failure counts, pause-adjusted elapsed clock, RunRecord,
// and per-video progress state. All timestamps are caller-supplied (`now` in
// seconds) so this class stays clock-independent and unit-testable.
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
    // Snapshot of one test video in the run, indexed by ComparisonRun job index.
    // Holds `shared_ptr<RowData>` so reordering or removing rows mid-run cannot
    // misroute results.
    struct Job {
        std::shared_ptr<RowData> row;
        VmafOptions options;                    // options captured at run start
        CvvdpSettings cvvdp;
        std::optional<SaveTarget> save;         // populated via set_save()
        std::shared_ptr<const RunFacts> facts;  // from run_events::JobFacts
    };
    // Checked row satisfied entirely by cached scores whose frames are still
    // counted after active jobs finish.
    struct SavedRow {
        std::shared_ptr<RowData> row;
        std::shared_ptr<CompletedRun> counted;
    };
    // Live per-job progress state, reset on each run start.
    struct Progress {
        std::vector<int> running;  // only active jobs, in start order
        std::set<int> finished;
        // Jobs cut short by cancellation (partial completed metrics kept).
        std::set<int> cut;
        // Latest reported VideoState and the elapsed run time when it arrived.
        struct Told {
            VideoState state;
            double at = 0.0;
        };
        std::map<int, Told> states;
        // Frozen snapshot of `states` taken when Pause is clicked so displayed
        // progress holds steady while scorers drain in-flight frames.
        std::map<int, Told> paused;
        // Recorded fallback methods per job (shown on row tooltip and end summary).
        std::map<int, std::vector<BackupUsed>> backups;
    };

    // Initializes a new run for `job_rows`, recording checked rows and how many
    // were skipped because all requested metrics were already cached.
    void start(std::vector<std::shared_ptr<RowData>> job_rows, std::vector<std::shared_ptr<RowData>> checked,
               int skipped, double now, std::string started_utc);
    // Starts a frame-counting-only pass for cached rows without resetting run stats.
    void start_count(std::vector<std::shared_ptr<RowData>> checked);
    void end_count() { counting_only_ = false; }
    bool counting_only() const { return counting_only_; }

    const std::vector<Job>& jobs() const { return jobs_; }
    const std::shared_ptr<RowData>& job_row(int index) const { return jobs_[static_cast<std::size_t>(index)].row; }
    // Finds the job index matching `row_data`, or nullopt.
    std::optional<std::size_t> job_of(const RowData* row_data) const;
    void set_save(std::size_t job, std::optional<SaveTarget> save) { jobs_[job].save = std::move(save); }
    void set_facts(std::size_t job, std::shared_ptr<const RunFacts> facts) { jobs_[job].facts = std::move(facts); }
    // All rows checked at run start (including already-scored rows) to plot on finish.
    const std::vector<std::shared_ptr<RowData>>& checked() const { return checked_; }
    const std::vector<SavedRow>& saved_rows() const { return saved_rows_; }
    void set_saved_rows(std::vector<SavedRow> saved) { saved_rows_ = std::move(saved); }
    void clear_saved_rows() { saved_rows_.clear(); }

    // Failure and cancellation tracking.
    void job_failed() { ++failed_; }
    void job_partly_failed() { ++partly_failed_; }
    void note_cancelled() { cancelled_ = true; }
    int failed() const { return failed_; }
    int partly_failed() const { return partly_failed_; }
    bool cancelled() const { return cancelled_; }
    // Freezes progress fraction at the moment Cancel is clicked (before `cancelled_` is set).
    void request_cancel();
    bool cancel_requested() const { return cancel_requested_; }
    // True if job `index`'s RunFacts record any cancelled metric.
    bool was_cancelled(int index) const;

    // Pause-aware run clock (elapsed() excludes paused intervals).
    void pause(double now) {
        if (paused_since_) return;
        paused_since_ = now;
        progress_.paused = progress_.states;
    }
    void resume(double now);
    std::optional<double> elapsed(double now) const;
    // RunRecord shared by CompletedRuns created during this run.
    const std::shared_ptr<RunRecord>& record() const { return record_; }
    // Finalizes end timestamp, wall/paused durations, and machine metadata.
    void complete_record(double now, std::string finished_utc, MachineFacts machine);

    const Progress& progress() const { return progress_; }
    bool over(int index) const { return progress_.finished.contains(index) || progress_.cut.contains(index); }
    bool job_started(int index);  // false for duplicate or already finished jobs
    // Updates job `index`'s live VideoState and accumulates any fallback notes.
    bool set_state(int index, VideoState state, double now);
    // Builds the display VideoView for job `index` at `now` (respecting Pause/Cancel).
    std::optional<VideoView> view(int index, double now) const;
    // Marks job `index` finished (or `cut` by cancellation) and clears live state.
    void mark_finished(int index, bool cut = false);
    int videos_in_progress() const;
    RunCounts counts() const;

    // Formats queue counts summary (e.g. "3 videos: 1 done, 2 in progress, 0:00:05 elapsed").
    QString summary(int running, std::optional<double> now = {}) const;
    // Formats completion status message including failure/backup counts.
    QString end_message(int backups, double now) const;
    // Extended completion message with video counts for the progress button popup.
    QString end_details(int backups, double now) const;
    // Display label for job `index` (filename stem, or "video N" fallback).
    QString job_label(int index) const;

private:
    // Returns the paused snapshot if paused, otherwise the latest live state.
    const std::map<int, Progress::Told>& shown_states() const {
        return paused_since_ ? progress_.paused : progress_.states;
    }
    // True if at least one finished or cancelled-partial video produced scores.
    bool has_scores() const;
    // Suffix " (N already scored, not recalculated)", or empty if `skipped_ == 0`.
    QString skipped_text() const;

    std::vector<Job> jobs_;
    std::vector<std::shared_ptr<RowData>> checked_;
    std::vector<SavedRow> saved_rows_;
    bool counting_only_ = false;
    int failed_ = 0;
    int partly_failed_ = 0;  // videos where some metrics failed and others scored
    int skipped_ = 0;        // checked videos skipped because all scores were cached
    bool cancelled_ = false;
    bool cancel_requested_ = false;
    double fraction_at_cancel_ = 0.0;  // frozen progress fraction at Cancel click
    std::optional<double> started_at_;
    double paused_total_ = 0;
    std::optional<double> paused_since_;
    std::shared_ptr<RunRecord> record_;
    Progress progress_;
};

}  // namespace vml::app

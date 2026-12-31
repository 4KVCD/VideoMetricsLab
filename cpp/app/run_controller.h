// Owns scoring run lifecycle, pre-flight validation/callouts, job planning,
// live run events, and run-end reporting for MainWindow.
#pragma once

#include <QString>

#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include "callout.h"
#include "rows_model.h"
#include "window_run.h"
#include "vml/comparison_run.h"
#include "vml/vmaf_job.h"

class QWidget;

namespace vml {
struct ComparisonResult;
struct MachineFacts;
}  // namespace vml

namespace vml::app {

struct CompletedRun;
class MainWindow;
struct RowData;

class RunController {
public:
    explicit RunController(MainWindow& window) : window_(window) {}

    bool active() const { return run_active_; }
    bool running() const { return run_ != nullptr; }
    bool dev_fake_running() const { return run_ != nullptr && dev_fake_run_active_; }
    int run_number() const { return run_number_; }
    int& run_number_mut() { return run_number_; }
    WindowRun& book() { return active_run_; }
    const WindowRun& book() const { return active_run_; }
    const QString& summary() const { return run_summary_; }
    void set_summary(QString text) { run_summary_ = std::move(text); }
    void clear_summary() { run_summary_.clear(); }
    void note_defaults_changed() { defaults_changed_in_run_ = run_active_; }
    FakeRun& fake_run() { return fake_run_; }
    ComparisonRun* comparison_run() { return run_.get(); }

    void cancel_if_running();
    void wait_if_running();
    void set_run_ui_active(bool active);
    void rate_sampled(const VideoInfo& info);

    // `asked`: true for direct user click/F5; false when auto-starting after deferred waits.
    void on_run_clicked(bool asked);
    void on_cancel_clicked();
    void on_pause_toggled(bool paused);
    void reset_pause_button();
    void reads_progressed();

    Callout* call_out(QWidget* anchor, const QString& title, const QString& text,
                      std::optional<Callout::Action> action = std::nullopt,
                      std::vector<Callout::Outlined> outlined = {});
    void call_for_reference(QWidget* anchor);
    Callout::Outlined outlined_row(const std::shared_ptr<RowData>& video);
    bool being_read(const RowData& row_data) const;
    RunTicks run_ticks() const;
    QString scores_detail(const ComparisonResult& result) const;
    MachineFacts current_machine() const;

    // Used by dev tools fake-run launcher as well as on_run_clicked().
    std::optional<std::vector<VmafJob>> plan_jobs(const std::vector<int>& rows,
                                                  std::vector<std::shared_ptr<RowData>>& job_rows);
    void begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                   long long already_scored);
    void start_run(std::vector<VmafJob> jobs);

private:
    friend class CantStartTest;
    friend class WindowAskingTest;

    bool ready_to_run(const RowsModel::Held& ticked);
    void show_already_scored(const std::vector<int>& checked);
    void call_for_checks();
    void check_all_rows();
    void call_for_metrics(int row);
    std::variant<VmafJob, QString> job_for(const RowData& row_data) const;
    std::vector<std::shared_ptr<RowData>> rows_at(const std::vector<int>& rows) const;
    void start_count_run(const std::vector<int>& checked);
    std::optional<SaveTarget> save_target_of(const RowData& row_data) const;
    std::optional<SaveTarget> resave_target_of(const RowData& row_data, const CompletedRun& run) const;
    void on_run_event(const RunEvent& event);
    void on_job_scores(const run_events::JobScores& scores);
    void on_scores_withdrawn(const run_events::ScoresWithdrawn& withdrawn);
    void on_scores_saved(std::size_t job, const std::filesystem::path& folder);
    void on_saved_counted(const run_events::SavedCounted& counted);
    bool confirm_skipping(const std::vector<std::pair<std::shared_ptr<RowData>, QString>>& skipped, bool others);
    bool confirm_long_cpu_metrics(const std::vector<std::shared_ptr<RowData>>& job_rows);
    bool wait_for_gpu_checks(const std::vector<int>& checked);
    bool settle_film_grain(const std::vector<int>& checked);
    bool wait_for_reads(const std::vector<int>& checked);
    int videos_awaited(const std::vector<int>& checked) const;
    bool checked_being_read() const;
    void add_run_folders(int run, std::vector<std::filesystem::path> folders, bool all);
    void on_job_started(int index);
    void mark_job_over(int index, bool cut = false);
    void on_video_changed(int index, VideoState state);
    void on_result_updated(int index, const ComparisonResult& result);
    std::optional<int> on_job_finished(int index, const ComparisonResult& result, bool final = true,
                                       const MetricFailures& failures = {});
    void complete_run_record();
    std::shared_ptr<CompletedRun> make_completed_run(const RowData& row_data, const ComparisonResult& result,
                                                     bool final);
    void on_job_partially_failed(int index, const ComparisonResult& result, const QString& message,
                                 const QString& stderr_tail, const MetricFailures& failures);
    void on_job_failed(int index, const QString& message, const QString& stderr_tail);
    static void settle_result(const RowData& row_data);
    void export_when_whole(const RowData& row_data);
    void notify_run_end(const std::set<const RowData*>& not_started);
    void on_run_ended();
    std::set<const RowData*> settle_rows();
    void report_run_ended(const std::set<const RowData*>& not_started);
    void report_count_ended();

    MainWindow& window_;
    std::unique_ptr<ComparisonRun> run_;
    WindowRun active_run_;
    std::vector<std::shared_ptr<RowData>> auto_export_waiting_;
    bool run_active_ = false;
    int run_number_ = 0;
    bool defaults_changed_in_run_ = false;
    QString run_summary_;
    FakeRun fake_run_{};
    bool dev_fake_run_active_ = false;
};

}  // namespace vml::app

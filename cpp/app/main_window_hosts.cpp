// The window's answers to its panels' questions (main_window_hosts.h).
#include "main_window_hosts.h"

#include "export_indicator.h"
#include "exports.h"
#include "ffmpeg_presence.h"
#include "i18n.h"
#include "results_export.h"
#include "window_exports.h"
#include "window_helpers.h"

namespace vml::app {

// ------------------------------------------------------------ chart exports

theme::ChartColours MainWindow::ChartExports::export_colours() const {
    const Settings& settings = window_.settings_;
    return theme::export_chart_colours(settings.export_graph_theme, settings.export_graph_background,
                                       settings.export_graph_text);
}

void MainWindow::ChartExports::report_export(const ExportOutcome& outcome) { window_.exports_->report(outcome); }

QuickSaves MainWindow::ChartExports::quick_saves() const { return window_.exports_->quick_saves(); }

void MainWindow::ChartExports::notify_failed(const QString& line, const QString& details) {
    window_.notify_failed(line, details);
}

// ------------------------------------------------------------ Metric Graphs

std::vector<std::string> MainWindow::GraphHost::export_items() const { return exported_items(window_.settings_); }

bool MainWindow::GraphHost::video_exportable(const std::string& identity) const {
    return window_.window_exports_->row_of_graph(identity).has_value();
}

std::vector<std::string> MainWindow::GraphHost::row_identities() const {
    std::vector<std::string> identities;
    for (const std::shared_ptr<RowData>& row_data : window_.rows_) {
        if (row_data->completed_run) {
            identities.push_back(row_data->completed_run->graph_identity);
        }
    }
    return identities;
}

// ---------------------------------------------------------- Bitrate Viewer

std::string MainWindow::BitrateHost::ffprobe() const { return find_tool("ffprobe", window_.settings_); }

// Its readings are saved with the saved scores, and found there again.
std::filesystem::path MainWindow::BitrateHost::store_folder() const { return window_.cache_folder(); }

// ----------------------------------------------------------- Video Compare

std::string MainWindow::FrameCompareHost::ffmpeg() const { return window_.ffmpeg_->tools().ffmpeg.path; }

QString MainWindow::FrameCompareHost::export_folder() const { return window_.dialogs_.export_folder(); }

QString MainWindow::FrameCompareHost::choose_folder() {
    const Dialogs& dialogs = window_.dialogs_;
    return dialogs.choose_folder(app::tr("Export the frame pair to"), dialogs.export_folder());
}

QString MainWindow::FrameCompareHost::choose_times_file() {
    const Dialogs& dialogs = window_.dialogs_;
    return dialogs.open_file ? dialogs.open_file(app::tr("Times for the frame pairs"),
                                                 app::tr("Text files (*.txt *.csv);;All files (*)"))
                             : QString();
}

// ------------------------------------------------------------ Saved Results

MainWindow::SavedResultsHost::SavedResultsHost(MainWindow& window)
    : window_(window), would_use_(window.settings_, vship_available) {}

void MainWindow::SavedResultsHost::save_results(const std::vector<LoadedSavedResult>& results) {
    if (results.empty()) {
        return;
    }
    std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>> compared;
    for (const LoadedSavedResult& saved : results) {
        compared.emplace_back(saved.result.get(), std::nullopt);
    }
    window_.exports_->quick_save_results(
        window_.window_exports_->saved_document(results), bitrate_files_of(compared),
        results.size() == 1 ? results.front().label : text_of(results.front().result->source.stem()));
}

std::vector<std::string> MainWindow::SavedResultsHost::quick_formats() const {
    return app::quick_formats(window_.settings_);
}

void MainWindow::SavedResultsHost::save_score_summary(const std::vector<LoadedSavedResult>& results) {
    if (!results.empty()) {
        window_.exports_->quick_save_score_summary(saved_export_items(results), results.front().label);
    }
}

QuickSaves MainWindow::SavedResultsHost::quick_saves() const { return window_.exports_->quick_saves(); }

void MainWindow::SavedResultsHost::report_export(const ExportOutcome& outcome) { window_.exports_->report(outcome); }

bool MainWindow::SavedResultsHost::videos_would_use(const SavedComparison& saved, const std::string& key,
                                                    const SavedScoreChoice& choice) {
    return would_use_(saved, key, choice);
}

// ----------------------------------------------------------------- Settings

ToolsStatus MainWindow::SettingsHost::tools() const { return window_.ffmpeg_->tools(); }

bool MainWindow::SettingsHost::checking_tools() const { return window_.ffmpeg_->checking(); }

void MainWindow::SettingsHost::notify(const QString& text, ExportIndicator::Note kind, const QString& from) {
    window_.export_indicator_->show_note(text, kind, {}, from);
}

void MainWindow::SettingsHost::report_export(const ExportOutcome& outcome) {
    window_.export_indicator_->show_outcome(outcome);
}

void MainWindow::SettingsHost::save() { window_.settings_changed(SettingsEditedIn::settings_panel); }

void MainWindow::SettingsHost::when_saved(std::function<void()> then) {
    window_.when_settings_saved([then = std::move(then)](const SettingsWriter::Failure& failure) {
        if (!failure) {
            then();
        }
    });
}

bool MainWindow::SettingsHost::save_now(const std::set<std::string>& imported) {
    return window_.save_settings_now(imported);
}

}  // namespace vml::app

// The window's answers to its panels' questions (main_window_hosts.h).
#include "main_window_hosts.h"

#include <algorithm>

#include "export_indicator.h"
#include "exports.h"
#include "i18n.h"
#include "results_export.h"
#include "window_helpers.h"
#include "vml/platform/system.h"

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
    return window_.row_of_graph(identity).has_value();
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

std::string MainWindow::FrameCompareHost::ffmpeg() const { return window_.tools_status_.ffmpeg.path; }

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
        [&window = window_, results] {
            return saved_results_document(results, window.current_machine(), window.bitrate_lookup());
        },
        bitrate_files_of(compared),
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

ToolsStatus MainWindow::SettingsHost::tools() const { return window_.tools_status_; }

void MainWindow::SettingsHost::notify(const QString& text, ExportIndicator::Note kind, const QString& from) {
    window_.export_indicator_->show_note(text, kind, {}, from);
}

void MainWindow::SettingsHost::report_export(const ExportOutcome& outcome) {
    window_.export_indicator_->show_outcome(outcome);
}

std::optional<std::string> MainWindow::SettingsHost::save() {
    return window_.settings_changed(SettingsEditedIn::settings_panel);
}

// ------------------------------------------------- the tab bar's Export panel

ExportPanel::Videos MainWindow::ExportPanelHost::videos() const { return window_.export_panel_videos(); }

std::vector<std::pair<QString, QString>> MainWindow::ExportPanelHost::rule_choices() const {
    return window_.saved_results_panel_->segment_rule_choices();
}

QString MainWindow::ExportPanelHost::rule_choice() const { return window_.saved_results_panel_->segment_rule_choice(); }

void MainWindow::ExportPanelHost::pick_rules(const QString& choice) {
    window_.saved_results_panel_->pick_segment_rules(choice);
}

QString MainWindow::ExportPanelHost::folder() const { return window_.dialogs_.export_folder(); }

void MainWindow::ExportPanelHost::change_folder() {
    // A dialog closes the panel (a popup): open again once it is answered.
    window_.export_panel_->hide();
    const QString chosen = window_.dialogs_.choose_folder(app::tr("Export to"), window_.dialogs_.export_folder());
    if (!chosen.isEmpty()) {
        window_.settings_.export_dir = platform::path_text(path_of(chosen));
        window_.settings_changed();
    }
    window_.export_panel_->open_under(window_.tab_export_button_);
}

// The panel's ticks are Settings' Exports include itself.
void MainWindow::ExportPanelHost::choices_changed() { window_.settings_changed(); }

void MainWindow::ExportPanelHost::export_videos(bool selection) { window_.export_from_panel(selection); }

}  // namespace vml::app

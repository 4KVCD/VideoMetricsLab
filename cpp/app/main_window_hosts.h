// The window's side of what its panels ask of it (panel_exports.h and each
// panel's Host): small adapters onto MainWindow, made before the panels, so a
// panel's question always has an answer. Included only by the window's own
// files.
#pragma once

#include "bitrate_panel.h"
#include "export_panel.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "main_window.h"
#include "panel_exports.h"
#include "saved_results_panel.h"
#include "settings_panel.h"
#include "vml/saved_results.h"

namespace vml::app {

// Metric Graphs', Worst Frames', Bitrate Viewer's and BD-rate's exports.
class MainWindow::ChartExports final : public PanelExports {
public:
    explicit ChartExports(MainWindow& window) : window_(window) {}
    theme::ChartColours export_colours() const override;
    void report_export(const ExportOutcome& outcome) override;
    QuickSaves quick_saves() const override;
    void notify_failed(const QString& line, const QString& details) override;

private:
    MainWindow& window_;
};

class MainWindow::GraphHost final : public GraphPanel::Host {
public:
    explicit GraphHost(MainWindow& window) : window_(window) {}
    std::vector<std::string> export_items() const override;
    bool video_exportable(const std::string& identity) const override;
    std::vector<std::string> row_identities() const override;

private:
    MainWindow& window_;
};

class MainWindow::BitrateHost final : public BitratePanel::Host {
public:
    explicit BitrateHost(MainWindow& window) : window_(window) {}
    std::string ffprobe() const override;
    std::filesystem::path store_folder() const override;

private:
    MainWindow& window_;
};

class MainWindow::FrameCompareHost final : public FrameComparePanel::Host {
public:
    explicit FrameCompareHost(MainWindow& window) : window_(window) {}
    std::string ffmpeg() const override;
    QString export_folder() const override;
    QString choose_folder() override;
    QString choose_times_file() override;

private:
    MainWindow& window_;
};

class MainWindow::SavedResultsHost final : public SavedResultsPanel::Host {
public:
    explicit SavedResultsHost(MainWindow& window);
    void save_results(const std::vector<LoadedSavedResult>& results) override;
    std::vector<std::string> quick_formats() const override;
    void save_score_summary(const std::vector<LoadedSavedResult>& results) override;
    QuickSaves quick_saves() const override;
    void report_export(const ExportOutcome& outcome) override;
    bool videos_would_use(const SavedComparison& saved, const std::string& key,
                          const SavedScoreChoice& choice) override;
    // The comparisons' videos are read again at the next question: the list
    // was read again (its comparisons deleted, or saved anew).
    void forget_videos() { would_use_.forget(); }

private:
    MainWindow& window_;
    // The Videos tab's own check of a saved score, with the settings as a
    // new row has them (metric_cache.h's run_takes): the file its request
    // reads, VMAF's model included, answering it, made where its metric is
    // calculated now. Each comparison's videos read once (forget_videos).
    VideosWouldUse would_use_;
};

class MainWindow::SettingsHost final : public SettingsPanel::Host {
public:
    explicit SettingsHost(MainWindow& window) : window_(window) {}
    ToolsStatus tools() const override;
    void notify(const QString& text, ExportIndicator::Note kind, const QString& from) override;
    void report_export(const ExportOutcome& outcome) override;
    std::optional<std::string> save() override;

private:
    MainWindow& window_;
};

class MainWindow::ExportPanelHost final : public ExportPanel::Host {
public:
    explicit ExportPanelHost(MainWindow& window) : window_(window) {}
    ExportPanel::Videos videos() const override;
    std::vector<std::pair<QString, QString>> rule_choices() const override;
    QString rule_choice() const override;
    void pick_rules(const QString& choice) override;
    QString folder() const override;
    void change_folder() override;
    void choices_changed() override;
    void export_videos(bool selection) override;

private:
    MainWindow& window_;
};

// All of them, one per panel; the chart tabs share chart_exports.
struct MainWindow::PanelHosts {
    explicit PanelHosts(MainWindow& window)
        : chart_exports(window),
          graph(window),
          bitrate(window),
          frame_compare(window),
          saved_results(window),
          settings(window),
          export_panel(window) {}

    ChartExports chart_exports;
    GraphHost graph;
    BitrateHost bitrate;
    FrameCompareHost frame_compare;
    SavedResultsHost saved_results;
    SettingsHost settings;
    ExportPanelHost export_panel;
};

}  // namespace vml::app

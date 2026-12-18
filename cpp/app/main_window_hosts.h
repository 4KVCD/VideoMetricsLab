// Host adapter implementations bridging MainWindow to its child panels
// (PanelExports and each panel's Host interface). Created before the panels.
#pragma once

#include "bitrate_panel.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "main_window.h"
#include "panel_exports.h"
#include "saved_results_panel.h"
#include "settings_panel.h"
#include "vml/saved_results.h"

namespace vml::app {

// Shared PanelExports adapter for Metric Graphs, Worst Frames, Bitrate Viewer, and BD-rate.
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
    // Invalidates cached video-reuse checks after saved comparisons are reloaded/deleted.
    void forget_videos() { would_use_.forget(); }

private:
    MainWindow& window_;
    // Caches whether the Videos tab (with default new-row settings) would reuse a saved score.
    VideosWouldUse would_use_;
};

class MainWindow::SettingsHost final : public SettingsPanel::Host {
public:
    explicit SettingsHost(MainWindow& window) : window_(window) {}
    ToolsStatus tools() const override;
    bool checking_tools() const override;
    void notify(const QString& text, ExportIndicator::Note kind, const QString& from) override;
    void report_export(const ExportOutcome& outcome) override;
    void save() override;
    void when_saved(std::function<void()> then) override;
    bool save_now(const std::set<std::string>& imported) override;

private:
    MainWindow& window_;
};

// Container holding all panel host adapters (chart tabs share chart_exports).
struct MainWindow::PanelHosts {
    explicit PanelHosts(MainWindow& window)
        : chart_exports(window),
          graph(window),
          bitrate(window),
          frame_compare(window),
          saved_results(window),
          settings(window) {}

    ChartExports chart_exports;
    GraphHost graph;
    BitrateHost bitrate;
    FrameCompareHost frame_compare;
    SavedResultsHost saved_results;
    SettingsHost settings;
};

}  // namespace vml::app

// Metric Graphs tab: plots per-metric scores over time for multiple runs,
// with a shared series/statistics table above per-metric chart pages.
#pragma once

#include <QColor>
#include <QPixmap>
#include <QString>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "export_image.h"
#include "export_indicator.h"
#include "line_statistics.h"
#include "metric_page.h"
#include "series_colors.h"
#include "statistics_table.h"
#include "quick_save.h"
#include "dialogs.h"
#include "panel_exports.h"
#include "results_export.h"
#include "tab_widgets.h"
#include "theme.h"
#include "video_names.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "worst_frame_list.h"

class QCheckBox;
class QLabel;
class QTabWidget;

namespace vml {
class WriteQueue;
}  // namespace vml

namespace vml::app {

class ChartWidget;
class ElidedLabel;
class TabPills;
class FileWrites;
class FrameControls;
class VideoColors;

// Canonical series identity for an imported run file, deduplicating across
// imports from Metric Graphs and the Videos tab.
std::string saved_run_identity(const std::filesystem::path& file);

// Metric Graphs tab widget: shared statistics table and lazy per-metric pages.
class GraphPanel : public QWidget {
    Q_OBJECT

public:
    // Window-level queries needed by GraphPanel beyond PanelExports.
    class Host {
    public:
        virtual ~Host() = default;
        // Configured export items and whether a given series can be exported as a per-video ZIP.
        virtual std::vector<std::string> export_items() const = 0;
        virtual bool video_exportable(const std::string& identity) const = 0;
        // Identities of rows currently in the Videos tab. Series matching a row
        // are toggled via checkbox and removed with their row; standalone series
        // (imported run files or opened saved results) get a remove button (issue #257).
        virtual std::vector<std::string> row_identities() const = 0;
    };

    // `colors` is shared with BitratePanel; `writes` runs background file exports.
    GraphPanel(VideoColors* colors, WriteQueue& writes, PanelExports& exports, Host& host, QWidget* parent = nullptr);
    ~GraphPanel() override;

    // A run to display; updates in place if a series with `identity` already exists.
    struct Run {
        std::shared_ptr<const ComparisonResult> result;
        QString label;         // Empty -> test video stem.
        std::string identity;  // Empty -> resolved test video path.
        // Populated only by runs() (shortened display name per VideoNameRule); ignored by add_run().
        QString shown{};
    };
    void add_run(const Run& run);
    // Batch version of add_run() that refreshes the table and frame bounds once.
    void add_runs(const std::vector<Run>& runs);

    // Removes series matching `identities` (or fallback `paths`) in a single batch refresh.
    void remove_by_identities(const std::vector<std::string>& identities,
                              const std::vector<std::filesystem::path>& paths = {});
    // Removes series by internal ID.
    void remove_runs(const std::vector<int>& series_ids);
    // Shows or hides a series on all pages while keeping its row in the statistics table.
    void set_series_visible(int series_id, bool visible);

    // Orders series to match `identities` (Videos table order); extra series follow in arrival order.
    void set_order(std::vector<std::string> identities);
    // Updates the video display-name shortening rule (Settings > Window > Video names).
    void set_video_name_rule(const VideoNameRule& rule);
    // Returns all loaded runs in table order.
    std::vector<Run> runs() const;

    // Sets the preferred metric tab (Settings.graph_metric).
    void set_preferred_metric(const std::string& key);
    // Returns the shared color/dash look for a run (used by Worst Frames).
    VideoLook look_of(const ComparisonResult& result);
    // Updates hover readout style across all metric pages.
    void set_readout_style(const ReadoutStyle& style);
    // Selected frame range [first, last] for table stats and chart shading, or nullopt for full video.
    std::optional<std::pair<int, int>> highlighted_frames() const;
    bool empty() const { return entries_.empty(); }

    // Reapplies per-cell table colors after a theme change.
    void refresh_theme();

    // Renders the active metric chart with title, legend, and statistics table for PNG export.
    QPixmap render_export_image();

    // Injectable file/message dialog callbacks (overridden in tests).
    Dialogs dialogs;
    // Returns identities of currently selected rows in the statistics table (in table order).
    std::vector<std::string> selected_identities();

signals:
    void metric_changed(const QString& key);
    void video_export_requested(const std::string& identity);
    void video_compare_requested(const std::string& identity, int frame);
    void lines_changed();

protected:
    // Flushes deferred view updates accumulated while hidden.
    void showEvent(QShowEvent* event) override;

private:
    friend class GraphPanelTest;  // Unit tests in cpp/tests/app.

    PanelExports& exports_;
    Host& host_;

    MetricPage* build_page(const MetricDefinition& metric);
    void on_tab_changed(int index);
    // Lazily instantiates the active metric's MetricPage on first view.
    void build_current_page();
    void update_metric_hint();
    // Metrics present in at least one loaded run, in display order.
    std::vector<const MetricDefinition*> scored_metrics() const;
    // Syncs metric tabs and table columns to scored_metrics() and selects the preferred
    // (or first available) metric.
    void select_available_metric();
    // Shows/hides metric pills and axis labels (hidden when no series has scores yet).
    void show_metric_names(bool named);

public:
    // Toggles whether a scoring run is active (affects empty-state hint text).
    void set_run_active(bool active);

private:
    void set_metric_tabs(std::vector<const MetricDefinition*> shown, int index);
    // Sub-layout builders called from the constructor.
    QWidget* build_statistics_card();
    void build_metric_tabs();
    QWidget* build_metric_bar();
    QWidget* build_graph_card();
    QWidget* build_action_bar();
    void on_frame_requested(int frame);
    void on_range_dragged(MetricPage* page, double start, double now, bool finished);
    // Updates range shading immediately and recomputes statistics when `finished` is true.
    void on_range_changed(bool finished);
    void refresh_page_controls();
    const MetricDefinition& current_metric() const;
    // Active MetricPage, or nullptr if not yet lazily built.
    MetricPage* current_page() const;
    StatisticsTable::Columns table_columns() const;
    void refresh_stats_hint();
    void choose_video_color(int line);
    void on_video_looks_changed();
    // True if `identity` does not correspond to a Videos-tab row (can be removed here).
    bool removable(const std::string& identity) const;
    void show_metric_detail(int index);
    bool add_series(const Run& run);
    void series_changed();
    // Marks the view stale; refreshes immediately if visible, else on showEvent.
    void view_changed();
    // Applies all pending curve, tab, table, and readout updates in one pass.
    void refresh_view();
    bool apply_order();
    void set_visible(int series_id, bool visible);
    void refresh_stats_table();
    void refresh_shown_names();
    // Statistics for all visible curves on the active page (over the selected frame range, if any).
    std::vector<LineStatistics> shown_stats();
    ExportTable export_table();
    void on_add_saved_run();
    void on_export_png();
    void on_export_difference();
    void export_statistics(bool json);
    // Suggested filename stem for exports (test video name, or reference name when multiple).
    QString export_stem() const;
    std::optional<std::pair<int, int>> shown_difference_pair() const;
    void show_stats_menu(const QPoint& position);
    void fill_stats_menu(QMenu& menu, int row);
    void add_statistics_items(QMenu& menu);
    void add_difference_item(QMenu& menu);
    void fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position);
    void show_graph_menu(MetricPage& page, const QPoint& position);
    QString statistics_stem() const;
    std::string statistics_text(const std::vector<LineStatistics>& lines, bool json) const;
    std::function<QPixmap(const QString& title)> graph_picture();
    bool shown_graph() const;
    QString png_name() const;
    QString export_title() const;
    QString difference_name(const std::pair<int, int>& pair) const;
    void write_difference(std::shared_ptr<const ComparisonResult> first, std::shared_ptr<const ComparisonResult> second,
                          const QString& path);

    VideoColors* colors_;
    // Series keyed by monotonically increasing ID; renumbered in apply_order() to match table order.
    std::map<int, SeriesEntry> entries_;
    std::map<std::string, int> by_identity_;  // Stable run identity to current series ID.
    VideoNameRule name_rule_;
    std::vector<std::string> order_;
    int next_id_ = 0;
    std::string preferred_metric_ = "vmaf";
    ReadoutStyle readout_style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    bool selecting_available_metric_ = false;
    bool view_stale_ = false;
    FileWrites* file_writes_ = nullptr;
    SaveButton* stats_save_ = nullptr;
    SaveButton* graph_save_ = nullptr;
    ElidedLabel* graph_hint_ = nullptr;

    ElidedLabel* stats_hint_ = nullptr;
    QPushButton* stats_metrics_first_ = nullptr;
    QPushButton* stats_beside_metric_ = nullptr;
    bool details_beside_metric_ = false;
    StatisticsTable* stats_table_ = nullptr;
    QTabWidget* tabs_ = nullptr;
    TabPills* metric_pills_ = nullptr;  // Wrapping pill selector synced with hidden tabs_->tabBar().
    QLabel* metric_label_ = nullptr;
    bool metrics_named_ = false;
    bool run_active_ = false;
    std::map<std::string, MetricPage*> pages_;
    // Active metric tabs in display order (scored_metrics(), or {preferred} when empty). Never empty.
    std::vector<const MetricDefinition*> shown_metrics_;
    FrameControls* frame_controls_ = nullptr;
    // Difference band toggle (session-only, shown on pages with exactly two visible series).
    bool difference_on_ = false;
    QCheckBox* difference_box_ = nullptr;
    ElidedLabel* metric_hint_ = nullptr;  // Single-line metric description below the graph (full text in tooltip).
};

}  // namespace vml::app

// Single-metric page inside Metric Graphs (graph_panel.h): owns the ChartWidget
// and floating hover/frame readout for all visible series.
#pragma once

#include <QColor>
#include <QString>
#include <QWidget>

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "floating_readout.h"
#include "graph_lines.h"
#include "metric_graph.h"
#include "readout_layout.h"
#include "series_colors.h"
#include "vml/metrics.h"
#include "vml/results.h"

class QLabel;

namespace vml::app {

class ChartWidget;

// One plotted run on Metric Graphs: result, labels, visual style, and cached summary means.
struct SeriesEntry {
    std::shared_ptr<const ComparisonResult> result;
    // Full label (including " (without film grain)" when applicable) for exports and tooltips.
    QString label;
    QColor color;
    bool visible = true;
    std::string identity;
    // Cached per-metric summary scores (mean or sequence score) so the stats
    // table can show all metrics before lazy MetricPages are constructed.
    std::map<std::string, std::optional<double>> means;
    // Count of +inf frames per metric, when non-zero.
    std::map<std::string, long long> identical;
    // Base video name (without film-grain suffix) and shortened display label.
    QString name{};
    QString shown{};
    // True once this entry's curves have been pushed to built MetricPages.
    bool drawn = false;
    LineDash dash = LineDash::solid;
};

// Display label for `entry` (shortened `shown` if set, otherwise full `label`).
inline const QString& shown_label(const SeriesEntry& entry) { return entry.shown.isEmpty() ? entry.label : entry.shown; }

// One metric's chart page, empty-state notice, and floating readout.
class MetricPage : public QWidget {
    Q_OBJECT

public:
    explicit MetricPage(const MetricDefinition& metric, QWidget* parent = nullptr);

    const MetricDefinition& definition() const { return *metric_; }
    ChartWidget& chart() { return *chart_; }

    // Add or replace `series_id`'s curve on this page (or remove if absent for this metric).
    void set_curve(int series_id, const SeriesEntry& entry);
    void remove_curves(const std::vector<int>& series_ids);
    // Remap series IDs (old -> new) to match GraphPanel::apply_order().
    void renumber(const std::map<int, int>& renumbered);
    void set_visible(int series_id, bool visible);
    void set_label(int series_id, const QString& label);
    const PageLines& lines() const { return lines_; }
    const MetricCurve* curve(int series_id) const { return lines_.curve(series_id); }
    const std::map<int, MetricCurve>& curves() const { return lines_.curves(); }
    // Suppress the "No <metric> data" notice when the tab has no named metric yet.
    void set_metric_named(bool named);
    void set_readout_style(const ReadoutStyle& style);
    // True if the floating readout is currently shown (even if this page is hidden).
    bool readout_shown() const;

    // RAII scope that defers readout sizing, difference band, and highlight
    // updates until the outermost batch ends.
    class Batch {
    public:
        explicit Batch(MetricPage& page) : page_(page) { ++page_.batch_depth_; }
        ~Batch() { page_.end_batch(); }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

    private:
        MetricPage& page_;
    };

    // Update readout and crosshair for pointer position (x = time, y = value).
    void on_hover(double x, double y);
    // Return each visible series' frame at pointer (x, y) (for right-click -> Video Compare).
    std::vector<std::pair<const MetricCurve*, int>> frames_at(double x, double y) const;
    // Show exact `frame` across all visible series; returns true if any matched.
    bool show_frame(int frame);
    // Re-render the current readout for the visible series without moving cursor/view.
    void refresh_readout();

    // Toggle the (first - second) difference band when exactly two series are visible.
    void set_difference(bool on);
    bool difference_possible() const { return lines_.difference_pair().has_value(); }

    // Highlight the time span covering `frames` [first, second] (nullopt clears).
    void set_selected_frames(std::optional<std::pair<int, int>> frames);

private:
    friend class GraphPanelTest;

    bool erase_curves(const std::vector<int>& series_ids);
    void end_batch();
    void refresh_difference();
    void refresh_highlight();
    void update_no_data_label();
    void fit_readout();
    void refresh_readout_lines();
    std::vector<const MetricCurve*> shown_curves() const;
    void hover_readout(double x, double y, bool place_cursor);
    bool frame_readout(int frame, bool place_cursor);
    using ReadoutPick = std::pair<const MetricCurve*, std::size_t>;
    // Selected curve/index pairs for pointer (x, y) and optional snapped crosshair time.
    struct ReadoutPicks {
        std::vector<ReadoutPick> picks;
        std::optional<double> cursor_time;
    };
    ReadoutPicks readout_picks(double x, double y) const;
    std::optional<QString> delta_row(const ReadoutPick& first, const ReadoutPick& second) const;

    const MetricDefinition* metric_;
    PageLines lines_;  // Curves that have data for this metric.
    bool metric_named_ = true;
    bool difference_on_ = false;
    int batch_depth_ = 0;
    bool fit_due_ = false;
    bool difference_due_ = false;
    bool highlight_due_ = false;
    std::optional<std::pair<int, int>> selected_frames_;
    ReadoutStyle style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    // Last readout target (hover position or explicit frame) for refresh_readout().
    struct HoverAt {
        double x = 0;
        double y = 0;
    };
    struct FrameAt {
        int frame = 0;
    };
    std::variant<std::monostate, HoverAt, FrameAt> readout_of_;
    ChartWidget* chart_ = nullptr;
    QLabel* no_data_label_ = nullptr;
    ReadoutLayout readout_layout_;
    FloatingReadout* readout_ = nullptr;
};

}  // namespace vml::app

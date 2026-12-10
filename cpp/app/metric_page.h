// One metric's page of the Metric Graphs tab (graph_panel.h): its chart,
// and the readout of the frame under the pointer, for every line shown.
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

// One run on the graph: its result, name, colour, whether it is shown, and
// the figures its table row shows.
struct SeriesEntry {
    std::shared_ptr<const ComparisonResult> result;
    // The line's whole name: the video's, and " (without film grain)" where
    // it was scored so. Exports, file names and tooltips use it.
    QString label;
    QColor color;
    bool visible = true;
    std::string identity;
    // Each metric's figure for the whole run (its frames' mean, or the
    // whole-video score), by key; nothing where the run has none. Kept here,
    // as the table shows them all at once while pages are built when first
    // shown.
    std::map<std::string, std::optional<double>> means;
    // Frames scoring +inf, by metric, where there are any.
    std::map<std::string, long long> identical;
    // The video's name alone (label without the film grain note), and the
    // label as the window shows it: the name shortened with the other lines'
    // (video_names.h). Empty until the panel sets it.
    QString name{};
    QString shown{};
    // Whether the pages show this result: a line added or given a new result
    // is drawn when the panel's view is brought up to date
    // (GraphPanel::refresh_view).
    bool drawn = false;
    // Its line's style, with `color` its look (VideoColors).
    LineDash dash = LineDash::solid;
};

// The label the window shows for the line (SeriesEntry::shown, else its label).
inline const QString& shown_label(const SeriesEntry& entry) { return entry.shown.isEmpty() ? entry.label : entry.shown; }

// One metric's page: its chart, a note when no line has its data, and the
// readout of the frame under the pointer.
class MetricPage : public QWidget {
    Q_OBJECT

public:
    explicit MetricPage(const MetricDefinition& metric, QWidget* parent = nullptr);

    const MetricDefinition& definition() const { return *metric_; }
    ChartWidget& chart() { return *chart_; }

    // The run's line on this page, from its data now, or none when it has
    // none for this metric.
    void set_curve(int series_id, const SeriesEntry& entry);
    void remove_curves(const std::vector<int>& series_ids);
    // Gives the lines the new ids `renumbered` names (old to new), the
    // panel's order (GraphPanel::apply_order).
    void renumber(const std::map<int, int>& renumbered);
    void set_visible(int series_id, bool visible);
    // The line's name as shown changed (GraphPanel::refresh_view).
    void set_label(int series_id, const QString& label);
    // The page's lines: which frame is when, and the pair of a difference.
    const PageLines& lines() const { return lines_; }
    const MetricCurve* curve(int series_id) const { return lines_.curve(series_id); }
    const std::map<int, MetricCurve>& curves() const { return lines_.curves(); }
    // Whether the tab names a metric (GraphPanel::show_metric_names): while
    // it names none, the note that no line has this metric's data is not
    // shown either, as it names the metric.
    void set_metric_named(bool named);
    // The readout's mode and place; the readout shown is written again.
    void set_readout_style(const ReadoutStyle& style);
    // Whether the readout is up over the chart (shown while it reads a
    // frame), on a page that may itself be out of sight.
    bool readout_shown() const;

    // Changes to several lines at once: while one lasts, the readout is
    // sized and the difference and the highlight drawn once, when it ends,
    // not at each line (each sizing measures every line's readout text).
    class Batch {
    public:
        explicit Batch(MetricPage& page) : page_(page) { ++page_.batch_depth_; }
        ~Batch() { page_.end_batch(); }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

    private:
        MetricPage& page_;
    };

    // The pointer at time `x`, value `y`: the frames to report, and the
    // crosshair on the moment chosen.
    void on_hover(double x, double y);
    // Each shown line's frame that the readout reports for the pointer at
    // time `x`, value `y` (the graph's right-click: that frame in Video
    // Compare); none when no line is shown.
    std::vector<std::pair<const MetricCurve*, int>> frames_at(double x, double y) const;
    // Every shown line at exactly `frame`; whether any has it.
    bool show_frame(int frame);
    // The readout written again for the point it shows (the last hover or
    // Go to frame), for the lines shown now: after a line is shown or
    // hidden. The crosshair and the view stay where they are.
    void refresh_readout();

    // Draws the difference of the two shown lines, the first (in the
    // table's order) minus the second, in a band under them, while exactly
    // two are shown (difference_possible).
    void set_difference(bool on);
    bool difference_possible() const { return lines_.difference_pair().has_value(); }

    // Shades frames `frames.first` to `frames.second` (nothing: none) over
    // the time they take (PageLines::highlight_of).
    void set_selected_frames(std::optional<std::pair<int, int>> frames);

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    friend class GraphPanelTest;  // the graph's tests (tests/app)

    bool erase_curves(const std::vector<int>& series_ids);
    // A Batch ending: what it put off, done once the last one on the page ends.
    void end_batch();
    void refresh_difference();
    void refresh_highlight();
    void update_no_data_label();
    void fit_readout();
    void refresh_readout_lines();
    // The room the page gives the readout's text, in characters.
    int readout_room() const;
    std::vector<const MetricCurve*> shown_curves() const;
    void hover_readout(double x, double y, bool place_cursor);
    bool frame_readout(int frame, bool place_cursor);
    // A line's row in the readout: the line and its point.
    using ReadoutPick = std::pair<const MetricCurve*, std::size_t>;
    // The shown lines' rows for the pointer at time `x`, value `y`, in the
    // table's order (none when no line is shown), and where the crosshair
    // goes: nothing for the first row's point.
    struct ReadoutPicks {
        std::vector<ReadoutPick> picks;
        std::optional<double> cursor_time;
    };
    ReadoutPicks readout_picks(double x, double y) const;
    std::optional<QString> delta_row(const ReadoutPick& first, const ReadoutPick& second) const;

    const MetricDefinition* metric_;
    PageLines lines_;  // only lines with data
    bool metric_named_ = true;  // set_metric_named
    bool difference_on_ = false;
    // Batches open, and what they put off until the last ends.
    int batch_depth_ = 0;
    bool fit_due_ = false;
    bool difference_due_ = false;
    bool highlight_due_ = false;
    std::optional<std::pair<int, int>> selected_frames_;
    ReadoutStyle style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    // What the readout shows, for refresh_readout: nothing, the pointer's
    // place, or a frame asked for.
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

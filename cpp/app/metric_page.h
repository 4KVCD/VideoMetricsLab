// One metric's page of the Metric Graphs tab (graph_panel.h): its chart,
// and the readout of the frame under the pointer, for every line shown.
#pragma once

#include <QColor>
#include <QFont>
#include <QPoint>
#include <QRect>
#include <QSize>
#include <QString>
#include <QWidget>

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "graph_lines.h"
#include "label_widgets.h"
#include "series_colors.h"
#include "vml/metrics.h"
#include "vml/results.h"

class QFrame;
class QLabel;

namespace vml::app {

class ChartWidget;

// Where a frame scored +infinity (XPSNR or PSNR-HVS-M found no difference:
// MetricDefinition::can_be_infinite) is drawn: above every real score, or a
// perfect frame would dip below merely good ones. For drawing only: the
// scores, statistics, readout and exports keep infinity.
inline constexpr double infinity_plot_db = 123.0;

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

// How the readout over the graph is shown (Settings > Appearance > Readout:
// Settings' graph_readout, graph_readout_corner and graph_readout_flip).
struct ReadoutStyle {
    enum class Corner { upper_left, upper_right, lower_left, lower_right };
    // Only the metric shown: the time, and each line's frame and score,
    // without the line's other metrics or each line's own time.
    bool compact = false;
    Corner corner = Corner::upper_left;
    // While the pointer is over it, it moves to the plot's other side.
    bool flip = false;
    bool operator==(const ReadoutStyle&) const = default;
};
// The style the settings' values name; one not known, its default.
ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip);

// The name of a metric's graph's vertical axis; a lower-is-better metric's says so.
QString axis_title(const MetricDefinition& metric);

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
    void on_hover(double x, double y, const std::map<int, SeriesEntry>& entries);
    // Each shown line's frame that the readout reports for the pointer at
    // time `x`, value `y` (the graph's right-click: that frame in Video
    // Compare); none when no line is shown.
    std::vector<std::pair<const SeriesEntry*, int>> frames_at(double x, double y,
                                                              const std::map<int, SeriesEntry>& entries) const;
    // Every shown line at exactly `frame`; whether any has it.
    bool show_frame(int frame, const std::map<int, SeriesEntry>& entries);
    // The readout written again for the point it shows (the last hover or
    // Go to frame), for the lines shown now: after a line is shown or
    // hidden. The crosshair and the view stay where they are.
    void refresh_readout(const std::map<int, SeriesEntry>& entries);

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
    // The chart's resizes: the readout's panel placed again.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    friend class GraphPanelTest;  // the graph's tests (tests/app)

    bool erase_curves(const std::vector<int>& series_ids);
    // A Batch ending: what it put off, done once the last one on the page ends.
    void end_batch();
    void set_frame_curve(int series_id, const SeriesEntry& entry);
    void set_timeline_curve(int series_id, const SeriesEntry& entry);
    void refresh_difference();
    void refresh_highlight();
    void update_no_data_label();
    void fit_hover_label();
    // The readout's panel in the plotting area's corner (style_.corner, or
    // the other side's while flipped_), sized to its text.
    void place_readout();
    // Where the panel goes in `corner`, `size` large: inside the plot by a margin.
    QRect readout_place(ReadoutStyle::Corner corner, QSize size) const;
    // Where a panel `size` large goes while flipped: the other side, or above
    // or below where it is too wide to clear the pointer that way.
    ReadoutStyle::Corner flipped_corner(QSize size) const;
    // The pointer at `position` on the chart (none: it left): with style_.flip,
    // the panel moves to the other side while the pointer is over its own place.
    void follow_pointer(std::optional<QPoint> position);
    void fit_readout_margins();
    std::vector<QString> visible_labels() const;
    QString readout_prefix(const QString& label, int frame, double time) const;
    // Go to frame's first line in the compact readout: the frame and its time.
    static QString compact_frame_line(int frame, double time);
    std::vector<const MetricDefinition*> extra_columns() const;
    void refresh_readout_layout();
    // Where a line's other metrics go on to rows of their own, and how far
    // those rows are indented.
    struct ReadoutRows {
        std::vector<std::size_t> breaks{0};  // the first of columns_ on each row: {0} while they fit on one
        int indent = 0;                      // the most, in characters, for every line
        bool operator==(const ReadoutRows&) const = default;
    };
    ReadoutRows readout_rows() const;
    QString wrapped(const QString& text) const;
    QString readout_row(const QString& prefix, std::optional<double> value,
                        const std::map<std::string, std::optional<double>>& others) const;
    QString readout_missing_frame(const QString& label, int frame) const;
    // The readout's text: its first line (the time or frame), then a line
    // for each of `videos` videos, then any others (the Δ line).
    void set_hover_text(const QString& text, std::size_t videos = 0);
    // hover_text_ as shown: wrapped to the page's width, and, where it is
    // taller than the plot, cut after the last whole video that fits, with
    // a line that says how many more there are.
    QString fitted_readout() const;
    void hover_readout(double x, double y, const std::map<int, SeriesEntry>& entries, bool place_cursor);
    bool frame_readout(int frame, const std::map<int, SeriesEntry>& entries, bool place_cursor);
    // A line's row in the readout: its run, line and point.
    using ReadoutPick = std::tuple<const SeriesEntry*, const MetricCurve*, std::size_t>;
    // The shown lines' rows for the pointer at time `x`, value `y`, in the
    // table's order (none when no line is shown), and where the crosshair
    // goes: nothing for the first row's point.
    struct ReadoutPicks {
        std::vector<ReadoutPick> picks;
        std::optional<double> cursor_time;
    };
    ReadoutPicks readout_picks(double x, double y, const std::map<int, SeriesEntry>& entries) const;
    std::optional<QString> delta_row(const ReadoutPick& first, const ReadoutPick& second) const;

    const MetricDefinition* metric_;
    PageLines lines_;  // only lines with data
    QString placeholder_;
    bool metric_named_ = true;  // set_metric_named
    bool difference_on_ = false;
    // Batches open, and what they put off until the last ends.
    int batch_depth_ = 0;
    bool fit_due_ = false;
    bool difference_due_ = false;
    bool highlight_due_ = false;
    std::optional<std::pair<int, int>> selected_frames_;
    QString hover_text_;
    std::size_t hover_videos_ = 0;  // the videos' lines in it (set_hover_text)
    ReadoutStyle style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    bool flipped_ = false;  // on the side opposite style_.corner's (follow_pointer)
    // What the readout shows, for refresh_readout: nothing (the hint), the
    // pointer's place, or a frame asked for.
    struct HoverAt {
        double x = 0;
        double y = 0;
    };
    struct FrameAt {
        int frame = 0;
    };
    std::variant<std::monostate, HoverAt, FrameAt> readout_of_;
    // The readout's monospaced font, which the label takes from the first
    // hover on; the placeholder before it is in the window's.
    QFont readout_font_;
    bool showing_readout_ = false;
    // The readout's columns, worked out when the lines change, not at each
    // move of the pointer.
    int series_width_ = 0;
    int main_width_ = 0;
    std::vector<std::pair<const MetricDefinition*, int>> columns_;
    // The rows of a line's other metrics now (readout_rows).
    ReadoutRows rows_;
    ChartWidget* chart_ = nullptr;
    QLabel* no_data_label_ = nullptr;
    ReadoutLabel* hover_label_ = nullptr;
    QFrame* readout_panel_ = nullptr;  // hover_label_'s, over the chart, while it reads a frame (place_readout)
};

}  // namespace vml::app

// Custom-painted line chart for per-frame metric scores and bitrates:
// - Downsamples dense series to one min/max vertical stroke per ~1 logical-pixel column aligned to
//   time 0, so render cost scales with widget width rather than video length, no dips are missed,
//   and panning shifts lines without flickering.
// - Caches the rendered chart in a QPixmap so crosshair movement only repaints affected columns.
#pragma once

#include <QColor>
#include <QPixmap>
#include <QPoint>
#include <QRect>
#include <QString>
#include <QWidget>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "series_colors.h"
#include "theme.h"

class QTimer;

namespace vml::app {

// Non-owning view of one series: ascending timestamps (seconds) and values kept alive by `owner`.
struct ChartSeries {
    std::span<const double> times;
    std::span<const float> values;
    std::shared_ptr<const void> owner;
    QColor color;
    bool visible = true;
    // Optional per-point marker indices (0 = no marker, >0 indexes into `mark_colors`).
    std::span<const std::uint8_t> marks = {};
    std::span<const QColor> mark_colors = {};
    LineDash dash = LineDash::solid;
};

// Global chart line width in logical pixels (1.0, 1.5, or 2.0); updating restyles all ChartWidgets.
double chart_line_width();
void set_chart_line_width(double width);
// Maps Settings::graph_line_width ("thin", "medium", "thick") to logical pixels.
double line_width_named(const std::string& name);

// Secondary subplot band drawn beneath the main chart sharing the time axis with its own y-axis
// (used for two-video difference plots). Coloured by theme::ChartColours::difference.
struct ChartBand {
    ChartSeries series;
    QString label;  // Drawn at the band's top-left corner
    // Half-range used when all values are 0, matching the metric's display precision.
    double flat_half_range = 1.0;
};

// Returns a human-friendly time tick step (seconds) producing ~8 ticks across `span`.
double nice_time_step(double span);
// Returns a 1/2/5 * 10^n value tick step producing ~`ticks` ticks across `span`.
double nice_value_step(double span, double ticks = 8);

class HoverPacer;

class ChartWidget : public QWidget {
    Q_OBJECT

public:
    // Minimum highlight width in pixels so a single-frame selection remains visible on long runs.
    static constexpr int shade_least_width = 5;

    // `fixed_y_max`: upper ceiling for bounded scales (e.g. VMAF 100). `invert_y`: places lower
    // values at the top for lower-is-better metrics (e.g. Butteraugli) so upward is always better.
    explicit ChartWidget(QString y_axis_label = {}, std::optional<double> fixed_y_max = std::nullopt,
                         bool invert_y = false, QWidget* parent = nullptr);

    void set_series(int key, ChartSeries series);
    void set_series(std::map<int, ChartSeries> series);
    void set_series_look(int key, const VideoLook& look);
    void set_series_marks(int key, std::span<const std::uint8_t> marks, std::span<const QColor> colors);
    void restyle() { invalidate(); }
    // Overrides global line width for this chart instance (e.g. offscreen export charts).
    void set_line_width(double width) { own_line_width_ = width; }
    void set_y_axis_label(const QString& label);
    const QString& y_axis_label() const { return y_axis_label_; }
    // Resets the chart for a different metric scale, clearing series, zoom, shading, and cursor.
    void set_scale(const QString& y_axis_label, std::optional<double> fixed_y_max, bool invert_y);
    void remove_series(const std::vector<int>& keys);
    // Remaps series keys to change draw order (higher keys draw on top).
    void renumber(const std::map<int, int>& renumbered);
    void set_series_visible(int key, bool visible);
    // Displays `band` beneath the main plot (std::nullopt hides it; all-non-finite bands are ignored).
    void set_band(std::optional<ChartBand> band);
    bool has_band() const { return band_.has_value(); }
    std::pair<double, double> band_range() const { return band_range_; }
    void clear();
    void clear_key_cursor();
    bool has_data() const;

    std::pair<double, double> data_x_range() const;
    void forget_view_off_the_data();
    std::pair<double, double> x_range() const;
    std::pair<double, double> y_range() const { return y_range_; }
    // Adds fractional vertical padding on unbounded axes (clamped at 0 for non-negative data).
    void set_value_margin(double share);
    void reset_view();
    // Pans a zoomed view to centre on `t` if `t` is currently outside the visible range.
    void bring_into_view(double t);
    // Exact keyboard-cursor timestamp during a Menu/Shift+F10 context menu request.
    std::optional<double> keys_menu_time() const { return keys_menu_time_; }

    // Plot geometry: full inner plot area, main lines area, and optional difference band area.
    QRect plot_rect() const;
    QRect lines_rect() const;
    std::optional<QRect> band_rect() const;
    double time_at(int px) const;
    // Maps pixel Y to a main-plot value; over the difference band returns +/-inf so hover selects by time.
    double value_at(int py) const;
    int pixel_for_time(double t) const;
    std::vector<std::pair<int, QString>> time_ticks() const;
    std::vector<std::pair<int, QString>> value_ticks(std::optional<QRect> rect = std::nullopt) const;
    std::vector<std::pair<int, QString>> band_ticks() const;
    double seconds_per_pixel() const;

    // Updates crosshair position (std::nullopt hides it), repainting only the affected columns.
    void set_cursor_time(std::optional<double> t);

    // Shades the selected frame/time range across both main plot and band.
    void set_highlight(std::optional<std::pair<double, double>> seconds);
    const std::optional<std::pair<double, double>>& highlight() const { return highlight_; }
    // Shades additional background intervals (e.g. weak segments on Worst Frames).
    void set_shaded(std::vector<std::pair<double, double>> seconds);
    const std::vector<std::pair<double, double>>& shaded() const { return shaded_; }
    // Enables Shift+drag time-range selection (plain drag still pans).
    void set_range_selection(bool on) { range_selection_ = on; }

    // Renders the chart without crosshair at device pixel ratio using `colours` (for PNG export).
    QPixmap render(const theme::ChartColours& colours = theme::chart_colours(false)) const;

signals:
    void hovered(double time, double value);
    void left();
    void view_changed();
    // Emitted during Shift+drag range selection (`finished` true on mouse release).
    void range_dragged(double start, double now, bool finished);

protected:
    void resizeEvent(QResizeEvent* event) override;
    void changeEvent(QEvent* event) override;
    void paintEvent(QPaintEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    bool event(QEvent* event) override;

private:
    friend class ChartTest;
    friend class GraphPanelTest;
    friend class BitratePanelTest;

    // Stored as (start, span) rather than (start, end) so panning keeps seconds-per-pixel exact.
    struct View {
        double start = 0.0;
        double span = 1.0;
    };
    View current_view() const;
    std::vector<const ChartSeries*> visible_series() const;
    void recompute_y_range();
    void invalidate(bool refit = false);
    void rebuild_cache();
    void draw(QPixmap& pixmap, const theme::ChartColours& colours) const;
    bool cache_matches_display() const;
    void draw_axes(QPainter& painter, const theme::ChartColours& colours) const;
    void draw_band(QPainter& painter, const QRect& rect, const theme::ChartColours& colours) const;
    void draw_shaded(QPainter& painter, const QColor& colour) const;
    void draw_highlight(QPainter& painter, const QRect& rect, const QColor& colour) const;
    void draw_shade(QPainter& painter, const QRect& rect, const QColor& colour,
                    const std::pair<double, double>& seconds) const;
    double time_within_data(int px) const;
    std::vector<std::pair<int, QString>> ticks_for(const QRect& rect, std::pair<double, double> range,
                                                   double count) const;
    void draw_series(QPainter& painter, const QRect& rect, const ChartSeries& series,
                     std::pair<double, double> range) const;
    void report_hover(QPoint pos);
    void end_drag(QPoint pos);
    void request_paint();
    std::optional<int> cursor_pixel() const;

    QString y_axis_label_;
    std::optional<double> own_line_width_;
    std::optional<double> fixed_y_max_;
    bool invert_y_ = false;
    double value_margin_ = 0.0;
    std::map<int, ChartSeries> series_;
    std::optional<ChartBand> band_;
    std::pair<double, double> band_range_{-1.0, 1.0};
    std::optional<QPixmap> cache_;
    bool cache_stale_ = true;
    QString cache_look_;
    // Crosshair position in seconds (not pixels) so it tracks its frame across resize/zoom/pan.
    std::optional<double> cursor_time_;
    // Keyboard navigation cursor timestamp on the first visible series.
    std::optional<double> key_time_;
    std::span<const double> key_times() const;
    void move_key_cursor(double t);
    std::optional<double> keys_menu_time_;
    void keep_key_cursor_on_the_data();
    void read_out_key_cursor_again();
    bool read_out_ = false;
    bool readout_queued_ = false;
    void zoom_by(double anchor, double factor);
    std::optional<View> view_;
    std::pair<double, double> y_range_{0.0, 1.0};
    std::optional<QPoint> pan_origin_;
    std::optional<View> pan_view_;
    std::optional<std::pair<double, double>> highlight_;
    std::vector<std::pair<double, double>> shaded_;
    bool range_selection_ = false;
    std::optional<double> selection_start_;
    // Debounces full cache redraws while interactively resizing the window (stretches cached pixmap meanwhile).
    QTimer* resize_settle_ = nullptr;
    HoverPacer* hover_ = nullptr;
    // Caps full repaints to once per display refresh frame during rapid mouse drags.
    QTimer* paint_pace_ = nullptr;
    bool paint_due_ = false;
};

}  // namespace vml::app

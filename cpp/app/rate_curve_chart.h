// Rate-distortion curve widget for the BD-rate tab: plots anchor and test
// curves (log-scale bitrate vs. score, inverted for lower-is-better metrics)
// and shades their overlapping score range. Custom-painted separately from
// ChartWidget, which is designed for time-series per-frame plots.
#pragma once

#include <QPixmap>
#include <QString>
#include <QWidget>

#include <optional>
#include <vector>

#include "theme.h"
#include "vml/bd_rate.h"

namespace vml::app {

// Compute log-scale bitrate axis ticks (kb/s) for [lo, hi] in log10(kb/s):
// 1/2/5 decades, supplemented with linear nice steps when <2 decade ticks fall inside.
std::vector<double> rate_ticks(double lo, double hi);

class RateCurveChart : public QWidget {
    Q_OBJECT

public:
    explicit RateCurveChart(QWidget* parent = nullptr);

    // One encoder's measured encode dots and interpolated PCHIP curve (empty if unplottable).
    struct Curve {
        QString name;
        std::vector<RatePoint> points;
        std::vector<RatePoint> line;
    };
    struct Plot {
        Curve anchor;
        Curve test;
        QString metric_label;
        bool lower_is_better = false;
        QString label;
    };
    void set_plot(std::optional<Plot> plot, const QString& hint = {});
    const std::optional<Plot>& plot() const { return plot_; }

    // Overlapping score range between anchor and test curves, if any.
    std::optional<std::pair<double, double>> shared_scores() const;

    QSize sizeHint() const override { return {640, 300}; }

    // Render to a high-DPI QPixmap using export `colours`.
    QPixmap render(const theme::ChartColours& colours) const;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    // Paint into `painter` using `colours` (pass explicit `dark` override for exports).
    void draw(QPainter& painter, const theme::ChartColours& colours, std::optional<bool> dark) const;

    std::optional<Plot> plot_;
    QString hint_;
};

}  // namespace vml::app

// Columnar text formatter for the floating Metric Graphs readout.
// Precomputes column widths and line-wrap breaks whenever the visible series
// change so per-hover formatting stays fast and aligned.
#pragma once

#include <QString>
#include <QStringList>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/metrics.h"

namespace vml::app {

// One formatted readout line: primary text plus padded secondary metric fields
// (wrapped onto continuation rows in `shown()`).
struct ReadoutLine {
    QString text;
    QStringList fields{};
    bool operator==(const ReadoutLine&) const = default;
};

class ReadoutLayout {
public:
    explicit ReadoutLayout(const MetricDefinition& metric) : metric_(&metric) {}

    // Configure visible series labels, secondary metrics (in UI order), and compact mode.
    void set_lines(std::vector<QString> labels, const std::vector<const MetricDefinition*>& others, bool compact);
    // Compute row wrap breaks targeting `room` chars (widening up to `most` if it reduces rows).
    void fit_rows(int room, int most);

    static QString time_line(double time);
    static QString timed_frame_line(int frame, double time);
    QString prefix(const QString& label, int frame, double time) const;
    ReadoutLine row(const QString& prefix, std::optional<double> value,
                    const std::map<std::string, std::optional<double>>& others) const;
    QString missing_frame(const QString& label, int frame) const;
    QString difference_line(const QString& first, const QString& second, double difference) const;

    // Render `line` into a display string with wrapped secondary-metric rows.
    QString shown(const ReadoutLine& line) const;

private:
    struct Rows {
        std::vector<std::size_t> breaks{0};  // Starting column index of each wrapped row.
        int indent = 0;                      // Continuation-row indentation (chars).
        int room = 0;                        // Available row width (chars).
    };
    Rows rows_in(int room) const;

    const MetricDefinition* metric_;
    bool compact_ = false;
    std::vector<QString> labels_;
    int series_width_ = 0;  // Character widths for aligned columns.
    int main_width_ = 0;
    std::vector<std::pair<const MetricDefinition*, int>> columns_;
    Rows rows_;
};

}  // namespace vml::app

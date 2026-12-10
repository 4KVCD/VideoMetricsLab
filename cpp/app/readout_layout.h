// The text of the readout over a metric's graph: a line for the time or
// frame, then one for each video, its fields in columns that line up, its
// other metrics on rows of their own where they do not fit. Laid out for the
// lines shown, when they change, not for each text.
#pragma once

#include <QString>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/metrics.h"

namespace vml::app {

class ReadoutLayout {
public:
    explicit ReadoutLayout(const MetricDefinition& metric) : metric_(&metric) {}

    // The lines shown, by their names; the other metrics any of them has, in
    // the app's order; and whether the readout is compact: the metric shown
    // alone, and one time for all.
    void set_lines(std::vector<QString> labels, const std::vector<const MetricDefinition*>& others, bool compact);
    // The rows fitted into `room` characters; whether they are others now.
    bool fit_rows(int room);

    // The first line: the time read, or Go to frame's frame and its time.
    static QString time_line(double time);
    static QString timed_frame_line(int frame, double time);
    // A video's line: the fields before its value, then this metric's and
    // the others' (by key).
    QString prefix(const QString& label, int frame, double time) const;
    QString row(const QString& prefix, std::optional<double> value,
                const std::map<std::string, std::optional<double>>& others) const;
    QString missing_frame(const QString& label, int frame) const;
    // The last line for two lines at the same frame: their difference, the
    // first's score minus the second's, by their names as shown.
    QString difference_line(const QString& first, const QString& second, double difference) const;

    // `text`, of such lines, with their other metrics on their rows.
    QString wrapped(const QString& text) const;
    // The widest and tallest text there can be for the lines shown, wrapped.
    QStringList widest_text() const;

private:
    // Where a line's other metrics go on to rows of their own, and how far
    // those rows are indented.
    struct Rows {
        std::vector<std::size_t> breaks{0};  // the first of columns_ on each row: {0} while they fit on one
        int indent = 0;                      // the most, in characters, for every line
        bool operator==(const Rows&) const = default;
    };

    const MetricDefinition* metric_;
    bool compact_ = false;
    std::vector<QString> labels_;
    int series_width_ = 0;  // in characters, as main_width_ and columns_'
    int main_width_ = 0;
    std::vector<std::pair<const MetricDefinition*, int>> columns_;
    Rows rows_;
};

}  // namespace vml::app

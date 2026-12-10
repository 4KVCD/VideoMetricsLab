// The text of the readout over a metric's graph: a line for the time or
// frame, then one for each video, its fields in columns that line up, its
// other metrics on rows of their own where they do not fit. Laid out for the
// lines shown, when they change, not for each text.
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

// A line of the readout: its text, and for a video its other metrics' fields,
// each as wide as its column at least, kept apart until they are laid out on
// rows.
struct ReadoutLine {
    QString text;
    QStringList fields{};
    bool operator==(const ReadoutLine&) const = default;
};

class ReadoutLayout {
public:
    explicit ReadoutLayout(const MetricDefinition& metric) : metric_(&metric) {}

    // The lines shown, by their names; the other metrics any of them has, in
    // the app's order; and whether the readout is compact: the metric shown
    // alone, and one time for all.
    void set_lines(std::vector<QString> labels, const std::vector<const MetricDefinition*>& others, bool compact);
    // The rows fitted into `room` characters, or into the `most` there are
    // where that saves a row.
    void fit_rows(int room, int most);

    // The first line: the time read, or Go to frame's frame and its time.
    static QString time_line(double time);
    static QString timed_frame_line(int frame, double time);
    // A video's line: the fields before its value, then this metric's and
    // the others' (by key).
    QString prefix(const QString& label, int frame, double time) const;
    ReadoutLine row(const QString& prefix, std::optional<double> value,
                    const std::map<std::string, std::optional<double>>& others) const;
    QString missing_frame(const QString& label, int frame) const;
    // The last line for two lines at the same frame: their difference, the
    // first's score minus the second's, by their names as shown.
    QString difference_line(const QString& first, const QString& second, double difference) const;

    // `line` as shown: on one row, or its other metrics on theirs.
    QString shown(const ReadoutLine& line) const;

private:
    // Where a line's other metrics go on to rows of their own, and how far
    // those rows are indented.
    struct Rows {
        std::vector<std::size_t> breaks{0};  // the first of columns_ on each row: {0} while they fit on one
        int indent = 0;                      // the most, in characters, for every line
        int room = 0;                        // a row's, in characters
    };
    Rows rows_in(int room) const;

    const MetricDefinition* metric_;
    bool compact_ = false;
    std::vector<QString> labels_;
    int series_width_ = 0;  // in characters, as main_width_ and columns_'
    int main_width_ = 0;
    std::vector<std::pair<const MetricDefinition*, int>> columns_;
    Rows rows_;
};

}  // namespace vml::app

#include "readout_layout.h"

#include <QStringList>

#include <algorithm>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/time_format.h"

namespace vml::app {

namespace {

// Stands in for a value when sizing a readout column: digits at their
// widest, so that a column's width never depends on the value under the
// pointer.
constexpr double widest_sample = -88.88;
// The same for the difference of two scores of 0 to 100.
constexpr double widest_difference = -888.88;

// How long a text is as Python counts it: in characters, not UTF-16 units.
int length_of(const QString& text) { return static_cast<int>(text.toUcs4().size()); }

// `text` filled with spaces on the right to `width` characters, as Python's
// f"{text:<{width}}".
QString pad_right(const QString& text, int width) {
    const int missing = width - length_of(text);
    return missing > 0 ? text + QString(missing, ' ') : text;
}

// Between "VMAF=93.21" and the other metrics' fields.
const QString readout_bar = QStringLiteral("  |  ");

QString trimmed_right(QString text) {
    while (!text.isEmpty() && text.back().isSpace()) {
        text.chop(1);
    }
    return text;
}

}  // namespace

void ReadoutLayout::set_lines(std::vector<QString> labels, const std::vector<const MetricDefinition*>& others,
                              bool compact) {
    labels_ = std::move(labels);
    compact_ = compact;
    const auto field_width = [](const MetricDefinition& metric) {
        return length_of(qt_text(metric.label) + "=" + qt_text(metric.format_value(widest_sample)));
    };
    series_width_ = 0;
    for (const QString& label : labels_) {
        series_width_ = std::max(series_width_, length_of("[" + label + "]"));
    }
    main_width_ = std::max(field_width(*metric_), length_of(app::tr("no {metric}", {{"metric", qt_text(metric_->label)}})));
    columns_.clear();
    if (compact) {
        return;  // the metric shown alone
    }
    for (const MetricDefinition* metric : others) {
        columns_.emplace_back(metric, field_width(*metric));
    }
}

bool ReadoutLayout::fit_rows(int room) {
    // Where a line's other metrics go on to a row of their own, for the
    // room there is for the readout now (Metric Graphs' 20-odd metrics
    // ran past its right edge). The same rows for every line, so that the
    // columns still line up: every row is laid out from the widest prefix.
    int start = 0;
    for (const QString& label : labels_) {
        start = std::max(start, length_of(prefix(label, 8'888'888, 0.0)));
    }
    start += main_width_ + length_of(readout_bar);
    // The rows after the first start under the first's fields, or further
    // left where long names leave no room there for the widest field.
    int widest = 0;
    for (const auto& [metric, width] : columns_) {
        widest = std::max(widest, width);
    }
    Rows rows{.breaks = {0}, .indent = std::clamp(room - widest, 0, start)};
    int used = start;
    for (std::size_t column = 0; column < columns_.size(); ++column) {
        const int width = columns_[column].second;
        const bool row_start = column == rows.breaks.back();
        if (!row_start && used + 2 + width > room) {
            rows.breaks.push_back(column);
            used = rows.indent + width;
        } else {
            used += (row_start ? 0 : 2) + width;
        }
    }
    return std::exchange(rows_, rows) != rows;
}

QString ReadoutLayout::time_line(double time) {
    return app::tr("Time: {time}", {{"time", qt_text(format_hms(time, 2))}});
}

QString ReadoutLayout::prefix(const QString& label, int frame, double time) const {
    // The fields before a value, aligned across the lines: the series' name
    // padded to the longest, so that the columns after it do not zig-zag.
    const QString series = pad_right("[" + label + "]", series_width_);
    if (compact_) {  // the time is the readout's first line's alone
        if (metric_->kind == MetricKind::sequence) {
            return app::tr("{series}  second from frame {frame:>6}   ", {{"series", series}, {"frame", frame}});
        }
        return app::tr("{series}  frame {frame:>6}   ", {{"series", series}, {"frame", frame}});
    }
    const QString time_text = qt_text(format_hms(time, 2));
    if (metric_->kind == MetricKind::sequence) {
        return app::tr("{series}  second from frame {frame:>6}   t={time}   ",
                       {{"series", series}, {"frame", frame}, {"time", time_text}});
    }
    return app::tr("{series}  frame {frame:>6}   t={time}   ",
                   {{"series", series}, {"frame", frame}, {"time", time_text}});
}

QString ReadoutLayout::timed_frame_line(int frame, double time) {
    return app::tr("Frame {frame}   Time: {time}", {{"frame", frame}, {"time", qt_text(format_hms(time, 2))}});
}

QString ReadoutLayout::row(const QString& prefix, std::optional<double> value,
                           const std::map<std::string, std::optional<double>>& others) const {
    // One line's readout: the shared fields, this page's metric, then "|"
    // and the other metrics, each padded to a width set by the metric, not
    // by the value, so that the columns line up. A line without a column's
    // value leaves it blank rather than shifting the rest along.
    const QString label = qt_text(metric_->label);
    const QString main =
        value ? label + "=" + qt_text(metric_->format_value(*value)) : app::tr("no {metric}", {{"metric", label}});
    if (columns_.empty()) {
        return prefix + main;
    }
    QStringList fields;
    for (const auto& [metric, width] : columns_) {
        const auto found = others.find(std::string(metric->key));
        const QString text = found == others.end() || !found->second
                                 ? QString()
                                 : qt_text(metric->label) + "=" + qt_text(metric->format_value(*found->second));
        fields.append(pad_right(text, width));
    }
    return trimmed_right(prefix + pad_right(main, main_width_) + readout_bar + fields.join(QStringLiteral("  ")));
}

QString ReadoutLayout::missing_frame(const QString& label, int frame) const {
    return app::tr("{series}  frame {frame:>6}   not in this run",
                   {{"series", pad_right("[" + label + "]", series_width_)}, {"frame", frame}});
}

QString ReadoutLayout::difference_line(const QString& first, const QString& second, double difference) const {
    return QStringLiteral("Δ (%1 − %2) = %3").arg(first, second, qt_text(metric_->format_delta(difference)));
}

QString ReadoutLayout::wrapped(const QString& text) const {
    // `text`'s lines with their other metrics in rows at rows_.breaks, the
    // rows after the first indented to where its fields start, at most
    // rows_.indent. A row with no field filled (a metric this line lacks) is
    // left out; lines with no fields (the time, Δ, a frame not in a run) are
    // as they were.
    const std::vector<std::size_t>& breaks = rows_.breaks;
    if (breaks.size() <= 1) {
        return text;
    }
    QStringList rows;
    for (const QString& line : text.split(QLatin1Char('\n'))) {
        // The bracketed name before it is padded to series_width_: the bar
        // is looked for after it, in case a name has one.
        const qsizetype bar = line.indexOf(readout_bar, std::min<qsizetype>(series_width_, line.size()));
        if (bar < 0) {
            rows.append(line);
            continue;
        }
        const qsizetype first = bar + readout_bar.size();
        QStringList fields;
        qsizetype at = first;
        for (const auto& [metric, width] : columns_) {
            fields.append(line.mid(at, width));
            at += width + 2;
        }
        const QString indent(std::min(length_of(line.left(first)), rows_.indent), QLatin1Char(' '));
        for (std::size_t row = 0; row < breaks.size(); ++row) {
            const auto begin = static_cast<qsizetype>(breaks[row]);
            const auto end = row + 1 < breaks.size() ? static_cast<qsizetype>(breaks[row + 1]) : fields.size();
            const QString row_fields = trimmed_right(fields.mid(begin, end - begin).join(QStringLiteral("  ")));
            if (row == 0) {
                rows.append(trimmed_right(line.left(first) + row_fields));
            } else if (!row_fields.isEmpty()) {
                rows.append(indent + row_fields);
            }
        }
    }
    return rows.join(QLatin1Char('\n'));
}

QStringList ReadoutLayout::widest_text() const {
    QStringList lines{time_line(0.0)};
    if (compact_) {  // Go to frame's first line names the time too (MetricPage::frame_readout)
        lines.append(timed_frame_line(8'888'888, 0.0));
    }
    std::map<std::string, std::optional<double>> widest;
    for (const auto& [metric, width] : columns_) {
        widest[std::string(metric->key)] = widest_sample;
    }
    for (const QString& label : labels_) {
        lines.append(row(prefix(label, 8'888'888, 0.0), widest_sample, widest));
    }
    if (labels_.size() == 2) {
        lines.append(difference_line(labels_[0], labels_[1], widest_difference));
    }
    return wrapped(lines.join(QLatin1Char('\n'))).split(QLatin1Char('\n'));
}

}  // namespace vml::app

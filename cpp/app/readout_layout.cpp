#include "readout_layout.h"

#include <algorithm>
#include <utility>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/time_format.h"

namespace vml::app {

namespace {

// Representative sample value used to size metric columns stably without
// jittering as the pointer moves.
constexpr double widest_sample = -88.88;

// Code-point length of `text` (independent of UTF-16 surrogate pairs).
int length_of(const QString& text) { return static_cast<int>(text.toUcs4().size()); }

QString pad_right(const QString& text, int width) {
    const int missing = width - length_of(text);
    return missing > 0 ? text + QString(missing, ' ') : text;
}

// Separator between the primary metric and secondary metric columns.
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
        return;  // Compact mode shows only the primary metric.
    }
    for (const MetricDefinition* metric : others) {
        columns_.emplace_back(metric, field_width(*metric));
    }
}

void ReadoutLayout::fit_rows(int room, int most) {
    rows_ = rows_in(room);
    if (Rows wider = rows_in(most); wider.breaks.size() < rows_.breaks.size()) {
        rows_ = std::move(wider);
    }
}

ReadoutLayout::Rows ReadoutLayout::rows_in(int room) const {
    // Wrap secondary metric columns uniformly across all series using the
    // widest prefix so columns stay aligned vertically.
    int start = 0;
    for (const QString& label : labels_) {
        start = std::max(start, length_of(prefix(label, 8'888'888, 0.0)));
    }
    start += main_width_ + length_of(readout_bar);
    // Align continuation rows under the first secondary field (clamped if long names leave too little room).
    int widest = 0;
    for (const auto& [metric, width] : columns_) {
        widest = std::max(widest, width);
    }
    Rows rows{.breaks = {0}, .indent = std::clamp(room - widest, 0, start), .room = room};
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
    return rows;
}

QString ReadoutLayout::time_line(double time) {
    return app::tr("Time: {time}", {{"time", qt_text(format_hms(time, 2))}});
}

QString ReadoutLayout::prefix(const QString& label, int frame, double time) const {
    // Pad series label to `series_width_` so subsequent columns align across rows.
    const QString series = pad_right("[" + label + "]", series_width_);
    if (compact_) {  // Compact mode puts time on the shared header line only.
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

ReadoutLine ReadoutLayout::row(const QString& prefix, std::optional<double> value,
                               const std::map<std::string, std::optional<double>>& others) const {
    // Format primary metric + fixed-width secondary metric columns (blank when absent).
    const QString label = qt_text(metric_->label);
    const QString main =
        value ? label + "=" + qt_text(metric_->format_value(*value)) : app::tr("no {metric}", {{"metric", label}});
    if (columns_.empty()) {
        return {prefix + main};
    }
    QStringList fields;
    for (const auto& [metric, width] : columns_) {
        const auto found = others.find(std::string(metric->key));
        const QString text = found == others.end() || !found->second
                                 ? QString()
                                 : qt_text(metric->label) + "=" + qt_text(metric->format_value(*found->second));
        fields.append(pad_right(text, width));
    }
    return {prefix + pad_right(main, main_width_) + readout_bar, std::move(fields)};
}

QString ReadoutLayout::missing_frame(const QString& label, int frame) const {
    return app::tr("{series}  frame {frame:>6}   not in this run",
                   {{"series", pad_right("[" + label + "]", series_width_)}, {"frame", frame}});
}

QString ReadoutLayout::difference_line(const QString& first, const QString& second, double difference) const {
    return QStringLiteral("Δ (%1 − %2) = %3").arg(first, second, qt_text(metric_->format_delta(difference)));
}

QString ReadoutLayout::shown(const ReadoutLine& line) const {
    // Join secondary fields across `rows_.breaks`, indenting continuation rows
    // and omitting empty continuation rows for series missing those metrics.
    QStringList rows;
    const int indent = std::min(length_of(line.text), rows_.indent);
    for (std::size_t row = 0; row < rows_.breaks.size(); ++row) {
        const auto begin = static_cast<qsizetype>(rows_.breaks[row]);
        const auto end =
            row + 1 < rows_.breaks.size() ? static_cast<qsizetype>(rows_.breaks[row + 1]) : line.fields.size();
        const QString fields = trimmed_right(line.fields.mid(begin, end - begin).join(QStringLiteral("  ")));
        if (row == 0) {
            rows.append(line.fields.isEmpty() ? line.text : trimmed_right(line.text + fields));
        } else if (!fields.isEmpty()) {
            rows.append(QString(std::clamp(rows_.room - length_of(fields), 0, indent), QLatin1Char(' ')) + fields);
        }
    }
    return rows.join(QLatin1Char('\n'));
}

}  // namespace vml::app

// Bitrate Viewer chart rendering, zoom/range/frame controls, hover/selection
// readout, statistics, and PNG/CSV/JSON exports.
#include "bitrate_panel.h"
#include "bitrate_panel_parts.h"

#include <QCheckBox>
#include <QLabel>
#include <QMenu>
#include <QRadioButton>
#include <QScopedValueRollback>
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "chart.h"
#include "export_image.h"
#include "formatting.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "i18n.h"
#include "label_widgets.h"
#include "series_colors.h"
#include "theme.h"
#include "vml/analysis_request.h"
#include "vml/frame_times.h"
#include "vml/geometry.h"
#include "vml/python_json.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

using namespace bitrate_parts;

namespace {

std::shared_ptr<const BitratePlot> entry_plot(BitrateEntry& entry, BitrateView shown, bool adjust_start) {
    // A file's line for the graph chosen, worked out once.
    if (!entry.data) {
        return nullptr;
    }
    auto& plot = entry.plots[{shown, adjust_start}];
    if (!plot) {
        plot = std::make_shared<const BitratePlot>(shown == BitrateView::frame ? frame_plot(*entry.data, adjust_start)
                                                   : shown == BitrateView::gop ? gop_plot(*entry.data, adjust_start)
                                                                               : second_plot(*entry.data, adjust_start));
    }
    return plot;
}

QString chart_title(const QString& label) {
    return app::tr("{label} vs time", {{"label", app::tr("Video bitrate")}}) + QStringLiteral(" — ") + label;
}

// Frame-type suffix appended to hover readout lines.
QString frame_type_suffix(std::uint8_t type) {
    switch (type) {
    case frame_type_i:
        return QStringLiteral(" (I)");
    case frame_type_p:
        return QStringLiteral(" (P)");
    case frame_type_b:
        return QStringLiteral(" (B)");
    default:
        return {};
    }
}

// Index of the point in `times` nearest `time` (earlier on tie), or std::nullopt if empty.
std::optional<std::size_t> nearest_point(const std::vector<double>& times, double time) {
    if (times.empty()) {
        return std::nullopt;
    }
    return nearest_index(times, time);
}

// Index of the frame displayed at `time` (clamped to 0 before stream start). `times` must be non-empty.
std::size_t frame_on_screen(const std::vector<double>& times, double time) {
    return last_at_or_before<double>(times, time).value_or(0);
}

// Maps a plot point index to its frame number (direct on frame view; time lookup on stepped views).
std::size_t frame_shown(const std::vector<double>& packet_times, double start, bool frame_graph, std::size_t index,
                        double time) {
    return frame_graph ? index : frame_on_screen(packet_times, time + start);
}

// Collapses identical frame numbers across lines into one number; otherwise lists each line's frame.
QString frames_text(const QStringList& frames) {
    return frames.count(frames.front()) == frames.size() ? frames.front() : frames.join(QStringLiteral(", "));
}

}  // namespace

// ------------------------------------------------------------------ the graph

BitrateView BitratePanel::view() const {
    return frame_radio->isChecked() ? BitrateView::frame
           : gop_radio->isChecked() ? BitrateView::gop
                                    : BitrateView::second;
}

void BitratePanel::show_frame_types_box() {
    frame_types_box->setEnabled(frame_radio->isChecked());
    frame_types_legend->setVisible(frame_radio->isChecked() && frame_types_box->isChecked());
}

// Returns whether the chart uses megabits. Only the interactive chart needs hover data.
bool BitratePanel::draw_lines(ChartWidget& chart, Entries& entries, BitrateView shown, bool adjust_start,
                              bool mark_types, std::vector<DrawnPlot>* drawn) {
    std::vector<std::pair<const BitrateEntry*, std::shared_ptr<const BitratePlot>>> plots;
    for (auto& [key, entry] : entries) {
        if (!entry.enabled) {
            continue;
        }
        if (std::shared_ptr<const BitratePlot> plot = entry_plot(entry, shown, adjust_start)) {
            plots.emplace_back(&entry, std::move(plot));
        }
    }
    // Switch y-axis to megabits once any series reaches 1000 kb/s (matching the table's unit switch).
    const bool mega = std::ranges::any_of(plots, [](const auto& item) {
        const std::vector<float>& values = item.second->values;
        return !values.empty() && *std::ranges::max_element(values) >= 1000;
    });
    if (shown == BitrateView::frame) {
        chart.set_y_axis_label(mega ? app::tr("Frame size (Mbit)") : app::tr("Frame size (kbit)"));
    } else {
        if (shown == BitrateView::gop) {
            chart.set_y_axis_label(mega ? app::tr("GOP bitrate (Mb/s)") : app::tr("GOP bitrate (kb/s)"));
        } else {
            chart.set_y_axis_label(mega ? app::tr("Video bitrate (Mb/s)") : app::tr("Video bitrate (kb/s)"));
        }
    }
    for (const auto& [entry, plot] : plots) {
        // Keep backing buffers alive for ChartSeries spans until replaced.
        struct DrawnLine {
            std::shared_ptr<const BitratePlot> plot;
            std::vector<float> mega_values;
            std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
        };
        // Only the frame graph has a point for each frame.
        auto line = std::make_shared<DrawnLine>(
            DrawnLine{plot, {}, shown == BitrateView::frame ? entry->frame_types : nullptr});
        if (mega) {
            line->mega_values = plot->values;
            for (float& value : line->mega_values) {
                value /= 1000;
            }
        }
        const std::vector<float>& values = mega ? line->mega_values : plot->values;
        ChartSeries series{std::span(plot->times), std::span(values), line, entry->look.color, true};
        series.dash = entry->look.dash;
        if (line->frame_types && mark_types) {
            series.marks = *line->frame_types;
            series.mark_colors = frame_type_colors();
        }
        chart.set_series(entry->series, std::move(series));
        if (drawn) {
            const double start = adjust_start ? entry->data->start_time() : 0;
            drawn->push_back({entry_name(*entry), plot, line->frame_types, entry->data, entry->series, start});
        }
    }
    return mega;
}

void BitratePanel::refresh_plot() {
    // Every ticked file's line, for the graph chosen. The zoom is kept, as in Metric Graphs: a line ticked, read or
    // removed leaves the time range in view; another graph or Adjust start resets it.
    chart->clear();
    current_plots_.clear();
    const BitrateView shown = view();
    const bool mega = draw_lines(*chart, entries_, shown, adjust_start_checkbox->isChecked(),
                                 frame_types_box->isChecked(), &current_plots_);
    value_scale_ = mega ? 1000 : 1;
    value_unit_ = shown == BitrateView::frame ? (mega ? app::tr("Mbit") : app::tr("kbit"))
                                              : (mega ? app::tr("Mb/s") : app::tr("kb/s"));
    // Go to frame and the range boxes reach the longest video's last frame.
    long long frames = 0;
    for (const DrawnPlot& drawn : current_plots_) {
        frames = std::max(frames, drawn.data->frame_count());
    }
    frame_controls->set_bounds(0, static_cast<int>(std::max(0LL, frames - 1)));
    // Switch range controls to seconds when plotted videos have differing frame rates.
    bool other_rates = false;
    for (std::size_t i = 1; i < current_plots_.size(); ++i) {
        other_rates = other_rates || other_frame_rates(*current_plots_.front().data, *current_plots_[i].data);
    }
    const bool was_in_seconds = frame_controls->range_in_seconds();
    frame_controls->set_range_in_seconds(
        other_rates, app::tr("These videos have different frame rates, so a frame number is a different moment in "
                             "each: give the range in time, below, or drag across the graph."));
    if (was_in_seconds != other_rates || frame_controls->selected_seconds()) {
        // The range cleared (the whole videos' figures again), or in seconds,
        // whose frames move with Adjust start and the lines drawn.
        on_range_changed(true);
    }
    refresh_highlight();
    refresh_difference();
    on_hover_left();
    update_buttons();
}

void BitratePanel::refresh_difference() {
    // The first line (in the table's order) minus the second, in a band under the graph, while the box is on and
    // exactly two lines are drawn: frame by frame on the frame graph, over time on the stepped ones.
    const bool possible = current_plots_.size() == 2;
    const bool frames = view() == BitrateView::frame;
    difference_box->setEnabled(possible);
    difference_box->setToolTip(
        !possible ? app::tr("Show exactly two videos to draw their difference.")
        : frames  ? app::tr("Plots frame-by-frame size difference (first video minus second) in a separate band below "
                            "the graph.")
                  : app::tr("Plots bitrate difference (first video minus second) in a separate band below the graph."));
    difference_.reset();
    if (possible && difference_box->isChecked()) {
        const DrawnPlot& first = current_plots_[0];
        const DrawnPlot& second = current_plots_[1];
        auto plot = std::make_shared<BitratePlot>(frames ? frame_difference_plot(*first.plot, *second.plot)
                                                         : step_difference_plot(*first.plot, *second.plot));
        for (float& value : plot->values) {
            value /= static_cast<float>(value_scale_);  // in the lines' unit
        }
        difference_ = plot;
        difference_label_ = QStringLiteral("%1 − %2").arg(first.name, second.name);
        // Flat: +- the readout's last decimal (on_hovered)
        chart->set_band(ChartBand{{std::span(plot->times), std::span(plot->values), plot, QColor(), true},
                                  difference_label_, value_scale_ > 1 ? 0.001 : 0.01});
        if (!chart->has_band()) {
            difference_.reset();  // no time in common: no band drawn, nothing to read out
        }
    } else {
        chart->set_band(std::nullopt);
    }
    // The time, then each line, then the difference
    hover_label->reserve_lines(1 + static_cast<int>(current_plots_.size()) + (difference_ ? 1 : 0));
}

void BitratePanel::write_readout(double time, const std::vector<std::optional<ReadoutPoint>>& points,
                                 std::optional<int> asked_frame) {
    // The time and frame, each line's value, then their difference.
    QStringList lines;
    QStringList frames;
    for (std::size_t i = 0; i < current_plots_.size(); ++i) {
        const DrawnPlot& drawn = current_plots_[i];
        if (!points[i]) {
            if (asked_frame) {
                lines.append(app::tr("{series}  frame {frame:>6}   not in this run",
                                     {{"series", drawn.name}, {"frame", *asked_frame}}));
            }
            continue;
        }
        const auto [index, frame] = *points[i];
        frames.append(python_format("{frame:,}", {{"frame", static_cast<long long>(frame)}}));
        QString line = python_format("{name}: {value:,.2f} {unit}",
                                     {{"name", drawn.name},
                                      {"value", static_cast<double>(drawn.plot->values[index]) / value_scale_},
                                      {"unit", value_unit_}});
        if (drawn.frame_types && index < drawn.frame_types->size()) {
            line += frame_type_suffix((*drawn.frame_types)[index]);
        }
        lines.append(line);
    }
    QString heading = app::tr("Time: {time}", {{"time", qt_text(format_hms(time, 3))}});
    if (!frames.isEmpty()) {
        heading += QStringLiteral("   ") + app::tr("Frame {frame}", {{"frame", frames_text(frames)}});
    }
    lines.prepend(heading);
    if (difference_) {
        const auto index = nearest_point(difference_->times, time);
        if (index && std::isfinite(difference_->values[*index])) {
            // In Mb/s to the kilobit: two encodes a few kb/s apart do not read "-0.00"
            lines.append(python_format(value_scale_ > 1 ? "Δ ({names}) = {value:,.3f} {unit}"
                                                        : "Δ ({names}) = {value:,.2f} {unit}",
                                       {{"names", difference_label_},
                                        {"value", static_cast<double>(difference_->values[*index])},
                                        {"unit", value_unit_}}));
        }
    }
    hover_label->set_text(lines.join('\n'));
}

void BitratePanel::on_hovered(double time) {
    // Each line's point nearest the pointer.
    chart->set_cursor_time(time);
    const bool frame_graph = view() == BitrateView::frame;
    std::vector<std::optional<ReadoutPoint>> points;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        const std::optional<std::size_t> index = nearest_point(plot->times, time);
        points.push_back(index ? std::optional(ReadoutPoint{*index, frame_shown(packets->times, start, frame_graph,
                                                                                *index, time)})
                               : std::nullopt);
    }
    write_readout(time, points, std::nullopt);
}

void BitratePanel::on_frame_requested(int frame) {
    // Each line at its own frame `frame` (videos differ in frame rate and
    // start), the readout's time the first's; a shorter video says it lacks
    // it.
    const bool frame_graph = view() == BitrateView::frame;
    std::vector<std::optional<ReadoutPoint>> points;
    std::optional<double> time;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        if (frame < 0 || frame >= packets->frame_count() || plot->times.empty()) {
            points.emplace_back();
            continue;
        }
        const auto number = static_cast<std::size_t>(frame);
        const double at = packets->times[number] - start;
        // The frame graph's points are its frames; a stepped graph's step is
        // the one the frame starts in.
        points.push_back(ReadoutPoint{frame_graph ? number : frame_on_screen(plot->times, at), number});
        if (!time) {
            time = at;
        }
    }
    if (!time) {
        hover_label->set_text(app::tr("Frame {frame}: no visible series.", {{"frame", frame}}));
        return;
    }
    chart->bring_into_view(*time);  // a zoomed graph moves to the frame
    chart->set_cursor_time(*time);
    write_readout(*time, points, frame);
}

std::optional<double> BitratePanel::time_of_frame(int frame) const {
    for (const DrawnPlot& drawn : current_plots_) {
        if (frame >= 0 && frame < drawn.data->frame_count()) {
            return drawn.data->times[static_cast<std::size_t>(frame)] - drawn.start;
        }
    }
    return std::nullopt;
}

std::optional<int> BitratePanel::frame_at_time(double seconds, bool at_or_after) const {
    // The first line the time is not past the end of answers, as the first
    // line with the frame does in time_of_frame.
    std::vector<LineTimes> lines;
    for (const DrawnPlot& drawn : current_plots_) {
        lines.push_back({{}, drawn.data->times, drawn.start});
    }
    return vml::frame_at_time(lines, seconds, at_or_after);
}

std::optional<int> BitratePanel::frame_at(double time) const {
    const bool frame_graph = view() == BitrateView::frame;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        if (const std::optional<std::size_t> index = nearest_point(plot->times, time)) {
            return static_cast<int>(frame_shown(packets->times, start, frame_graph, *index, time));
        }
    }
    return std::nullopt;
}

void BitratePanel::on_range_dragged(double start, double now, bool finished) {
    if (frame_controls->range_in_seconds()) {
        frame_controls->set_dragged_seconds(start, now, finished);  // the graph's seconds, as dragged
        return;
    }
    const std::optional<int> first = frame_at(start);
    const std::optional<int> last = frame_at(now);
    if (first && last) {
        frame_controls->set_dragged_range(*first, *last, finished);
    }
}

void BitratePanel::on_range_changed(bool finished) {
    // Shaded while a drag lasts; the figures, read from every video's
    // packets, once it ends.
    refresh_highlight();
    refresh_range_label();
    if (finished) {
        for (auto& [key, entry] : entries_) {
            update_range_summary(entry);
        }
        refresh_table_values();
    }
}

bool BitratePanel::range_chosen() const {
    return frame_controls->selected_frames() || frame_controls->selected_seconds();
}

void BitratePanel::update_range_summary(BitrateEntry& entry) const {
    std::optional<std::pair<long long, long long>> frames;
    if (const std::optional<std::pair<int, int>> chosen = frame_controls->selected_frames()) {
        frames = *chosen;
    } else if (const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
               seconds && entry.data) {
        // Its own frames in those seconds, on the graph's time (Adjust start).
        const double start = adjust_start_checkbox->isChecked() ? entry.data->start_time() : 0;
        frames = frames_between(*entry.data, seconds->first + start, seconds->second + start);
    }
    entry.range_summary =
        frames && entry.data ? frames_summary(*entry.data, frames->first, frames->second) : std::nullopt;
}

void BitratePanel::refresh_highlight() {
    std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
    if (const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames()) {
        // Resolve start/end timestamps from the first line containing each frame so ranges extending
        // past a shorter video still highlight up to the longer video's end.
        const DrawnPlot* longest = nullptr;  // where no line has the last frame
        const DrawnPlot* at_first = nullptr;
        const DrawnPlot* at_last = nullptr;
        for (const DrawnPlot& drawn : current_plots_) {
            const long long count = drawn.data->frame_count();
            if (count > 0 && (!longest || count > longest->data->frame_count())) {
                longest = &drawn;
            }
            if (!at_first && frames->first < count) {
                at_first = &drawn;
            }
            if (!at_last && frames->second < count) {
                at_last = &drawn;
            }
        }
        if (at_first && frames->second >= 0) {
            const DrawnPlot& ending = at_last ? *at_last : *longest;
            const std::vector<double>& times = ending.data->times;
            const auto last =
                static_cast<std::size_t>(std::min<long long>(frames->second, ending.data->frame_count() - 1));
            const auto first = static_cast<std::size_t>(std::max(0, frames->first));
            const double start = at_first->data->times[first] - at_first->start;
            double end = times[last] + ending.data->durations[last] - ending.start;
            if (end <= start && last + 1 < times.size()) {
                end = times[last + 1] - ending.start;  // frames without a duration: up to the next one
            }
            seconds = std::pair(start, end);
        }
    }
    chart->set_highlight(seconds);
}

void BitratePanel::refresh_range_label() {
    const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames();
    const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
    range_label->setText(frames    ? app::tr("Statistics of frames {first} to {last}.",
                                             {{"first", frames->first}, {"last", frames->second}})
                         : seconds ? app::tr("Statistics for {start} to {end} (matching each video's frames).",
                                             {{"start", FrameControls::time_text(seconds->first)},
                                              {"end", FrameControls::time_text(seconds->second)}})
                                   : QString());
}

void BitratePanel::on_hover_left() {
    chart->set_cursor_time(std::nullopt);
    hover_label->set_hint(app::tr(hover_hint));
}

QString BitratePanel::export_title() const {
    // The graph chosen (the axis gives only the unit), then the range the
    // table's figures are of.
    const QRadioButton* view = frame_radio->isChecked() ? frame_radio : gop_radio->isChecked() ? gop_radio : second_radio;
    QString title = chart_title(view->text());
    if (const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames()) {
        title += app::tr(" — frames {first} to {last}", {{"first", frames->first}, {"last", frames->second}});
    } else if (const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds()) {
        title += app::tr(" — {start} to {end}", {{"start", FrameControls::time_text(seconds->first)},
                                                 {"end", FrameControls::time_text(seconds->second)}});
    }
    return title;
}

ExportTable BitratePanel::export_table(const Entries& entries, bool selected) {
    // The lines drawn (refresh_plot's), in the table's order, with its
    // columns' figures.
    ExportTable exported{{app::tr("Series"), app::tr("Duration"), app::tr("Frames"), app::tr("Average"),
                          app::tr("Minimum"), app::tr("Maximum")},
                         {}};
    for (const auto& [key, entry] : entries) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        const std::optional<BitrateSummary> summary = shown_summary(entry, selected);
        const QString name = entry_name(entry);
        exported.second.emplace_back(
            entry.reference ? app::tr("{name} (the reference)", {{"name", name}}) : name,
            entry.look,
            std::vector<QString>{qt_text(format_hms(entry.data->duration(), 2)),
                                 python_format("{count:,}", {{"count", entry.data->frame_count()}}),
                                 summary ? rate_text(summary->average_kbps) : QString(),
                                 summary ? rate_text(summary->minimum_kbps) : QString(),
                                 summary ? rate_text(summary->maximum_kbps) : QString()});
    }
    return exported;
}

std::function<QPixmap(const QString& title)> BitratePanel::graph_picture() const {
    // As Metric Graphs' image: the bare chart's lines say nothing once the
    // file leaves the app. The frame types' dots are keyed after the title,
    // as beside their box: the table keys only the lines.
    std::vector<ExportKey> keys;
    if (frame_radio->isChecked() && frame_types_box->isChecked()) {
        const std::span<const QColor> colors = frame_type_colors();
        keys = {{QStringLiteral("I"), colors[frame_type_i]},
                {QStringLiteral("P"), colors[frame_type_p]},
                {QStringLiteral("B"), colors[frame_type_b]}};
    }
    const theme::ChartColours colours = exports_.export_colours();
    return [graph = chart->render(colours), table = export_table(entries_, range_chosen()),
            font = font(), colours, keys](const QString& title) {
        return export_image(graph, title, table, font, colours, keys);
    };
}

QPixmap BitratePanel::render_export_image() { return graph_picture()(export_title()); }

std::optional<BitrateState> BitratePanel::state_of(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    return entry == nullptr ? std::nullopt : std::optional(entry->data ? BitrateState::complete : entry->state);
}

std::shared_ptr<const BitrateData> BitratePanel::data_of(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    return entry == nullptr ? nullptr : entry->data;
}

bool BitratePanel::wants_reading(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    if (entry != nullptr && entry->data) {
        return file_identity(path) != entry->read_as;
    }
    return entry == nullptr || entry->state == BitrateState::ready || entry->state == BitrateState::stopped;
}

BitratePanel::DrawFiles BitratePanel::files_to_draw(
    const std::vector<std::filesystem::path>& paths,
    std::map<std::filesystem::path, std::optional<SavedBitrate>> saved) const {
    DrawFiles files;
    bool first = true;
    for (const std::filesystem::path& path : paths) {
        const QString key = path_key(path);
        const bool reference = std::exchange(first, false);
        if (files.contains(key)) {
            continue;
        }
        BitrateEntry entry;
        if (const auto as_saved = saved.find(path); as_saved != saved.end()) {
            if (!as_saved->second) {
                continue;
            }
            SavedBitrate& bitrate = *as_saved->second;
            // Named by its file's path, not the export's key for it; but
            // coloured by the key: an older comparison of the file now at
            // that path, drawn beside it, is a line of its own.
            entry.path = bitrate.info.path.empty() ? path : bitrate.info.path;
            entry.look = colors_->look_for(path);
            entry.look_path = path;
            entry.info = std::move(bitrate.info);
            entry.data = std::make_shared<const BitrateData>(std::move(bitrate.data));
            entry.frame_types = std::make_shared<const std::vector<std::uint8_t>>(
                std::move(bitrate.frame_types).value_or(std::vector<std::uint8_t>()));
        } else {
            const BitrateEntry* read = listed(key);
            if (read == nullptr || !read->data) {
                continue;
            }
            entry.path = read->path;
            entry.look = read->look;
            entry.look_path = read->look_path;
            entry.info = read->info;
            entry.data = read->data;
            entry.frame_types = read->frame_types;
            entry.read_as = read->read_as;
        }
        entry.reference = reference;
        entry.state = BitrateState::complete;
        files.insert(key, std::move(entry));
    }
    return files;
}

BitratePanel::Entries BitratePanel::ordered_files(const DrawFiles& files, const std::vector<std::filesystem::path>& paths) {
    Entries entries;
    std::set<QString> seen;
    std::map<QString, int> uses;
    for (const auto& path : paths) {
        const QString key = path_key(path);
        const auto found = files.constFind(key);
        if (found == files.cend() || !seen.insert(key).second) continue;
        auto& entry = entries.emplace_back(key, *found).second;
        entry.series = static_cast<int>(entries.size() - 1);
        // Different saved versions of the same filename get distinct labels.
        const QString name = name_of(entry.path);
        if (const int use = ++uses[name]; use > 1) {
            entry.label = name + QStringLiteral(" (%1)").arg(use);
        }
    }
    return entries;
}

QPixmap BitratePanel::render_files(const DrawFiles& files, const std::vector<std::filesystem::path>& paths,
                                   const theme::ChartColours& colours, QSize size, double line_width) {
    Entries entries = ordered_files(files, paths);
    ChartWidget graph(app::tr("Video bitrate (kb/s)"));
    graph.resize(size);
    graph.set_value_margin(0.05);
    graph.set_line_width(line_width);
    draw_lines(graph, entries, BitrateView::second, true, false);
    return export_image(graph.render(colours), chart_title(app::tr("Second based")), export_table(entries, false),
                        graph.font(), colours);
}

QString BitratePanel::png_name() const {
    // Named as Metric Graphs' export: after the one test video shown, or
    // else after the reference (the first file shown when none is one).
    const BitrateEntry* first = nullptr;
    const BitrateEntry* reference = nullptr;
    const BitrateEntry* test = nullptr;
    int tests = 0;
    for (const auto& [key, entry] : entries_) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        first = first ? first : &entry;
        if (entry.reference) {
            reference = reference ? reference : &entry;
        } else {
            test = test ? test : &entry;
            ++tests;
        }
    }
    const BitrateEntry* named = tests == 1 ? test : reference ? reference : first;
    return named ? suggested_file_name(text_of(named->path.stem()) + "_bitrate", ".png")
                 : QStringLiteral("bitrate_plot.png");
}

void BitratePanel::on_export_png() {
    if (!chart->has_data()) {
        return;  // its items are offered only with a graph drawn
    }
    exports_.save_graph_as(dialogs, app::tr("Export bitrate plot"), png_name(), export_title(), graph_picture());
}

std::vector<QuickFile> BitratePanel::data_files_of(const std::vector<std::string>& formats) const {
    // Each file drawn, named after its file as the command line names them:
    // <name>_bitrate.json; <name>_bitrate_frames.csv, _seconds and _gops.
    std::vector<QuickFile> files;
    const bool adjust_start = adjust_start_checkbox->isChecked();
    for (const auto& [key, entry] : entries_) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        const QString stem = text_of(entry.path.stem()) + QStringLiteral("_bitrate");
        const std::shared_ptr<const BitrateData> figures = entry.data;
        const std::optional<VideoInfo> info = entry.info;
        for (const std::string& format : formats) {
            if (format == "json") {
                files.push_back({suggested_file_name(stem, ".json"), [figures, info, adjust_start,
                                                                      path = entry.path](const QString& out) {
                                     nlohmann::ordered_json document{{"path", platform::path_text(path)}};
                                     if (info) {
                                         document["codec"] = info->codec_name;
                                         document["width"] = info->width;
                                         document["height"] = info->height;
                                         document["fps"] = info->fps;
                                     }
                                     document["adjust_start"] = adjust_start;
                                     document.update(figures_json(*figures, adjust_start));
                                     return write_export_file(out, python_json_dumps(document) + "\n");
                                 }});
                continue;
            }
            const std::pair<const char*, std::string (*)(const BitrateData&, bool)> tables[] = {
                {"_frames", &frames_csv}, {"_seconds", &seconds_csv}, {"_gops", &gops_csv}};
            for (const auto& [suffix, write_table] : tables) {
                files.push_back({suggested_file_name(stem + QString::fromUtf8(suffix), ".csv"),
                                 [figures, adjust_start, write_table](const QString& out) {
                                     return write_export_file(out, write_table(*figures, adjust_start));
                                 }});
            }
        }
    }
    return files;
}

void BitratePanel::on_export_data(const std::string& format) {
    // The files drawn at the click, whatever is read while the folder is chosen.
    std::vector<QuickFile> files = data_files_of({format});
    const QuickSaves saves = exports_.quick_saves();
    const QString folder = dialogs.choose_folder(app::tr("Export bitrate data to"), saves.export_folder());
    if (!folder.isEmpty()) {
        saves.save(folder, std::move(files), exports_.reporter());
    }
}

void BitratePanel::fill_graph_menu(QMenu& menu) {
    if (!chart->has_data()) {
        return;
    }
    connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { on_export_png(); });
    connect(menu.addAction(app::tr("Bitrate data as JSON...")), &QAction::triggered, this,
            [this] { on_export_data("json"); });
    connect(menu.addAction(app::tr("Bitrate data as CSV...")), &QAction::triggered, this,
            [this] { on_export_data("csv"); });
}

}  // namespace vml::app

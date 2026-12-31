#include "graph_panel.h"

#include <QFileInfo>
#include <QMenu>
#include <QPixmap>
#include <QTabBar>

#include <algorithm>
#include <limits>
#include <utility>

#include "chart.h"
#include "export_image.h"
#include "file_writes.h"
#include "formatting.h"
#include "i18n.h"
#include "line_statistics.h"
#include "results_export.h"
#include "window_helpers.h"
#include "vml/append.h"
#include "vml/csv_rows.h"
#include "vml/export_csv.h"
#include "vml/metric_presentation.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_summary.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

// ------------------------------------------------------------------ Exports

std::vector<LineStatistics> GraphPanel::shown_stats() {
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = current_page();
    const auto frames = highlighted_frames();
    std::vector<LineStatistics> shown;
    for (const auto& [id, curve] : page->curves()) {
        const auto found = entries_.find(id);
        if (!curve.visible || found == entries_.end()) {
            continue;
        }
        const SeriesEntry& entry = found->second;
        shown.push_back(line_statistics(curve, *entry.result, metric, frames, entry.label,
                                        {.color = entry.color, .dash = entry.dash}));
    }
    return shown;
}

ExportTable GraphPanel::export_table() { return app::export_table(shown_stats(), current_metric()); }

QString GraphPanel::export_title() const { return graph_title(current_metric(), highlighted_frames()); }

std::function<QPixmap(const QString& title)> GraphPanel::graph_picture() {
    refresh_view();  // Ensure up-to-date when exported while the tab is hidden.
    const theme::ChartColours colours = exports_.export_colours();
    return [chart = current_page()->chart().render(colours), table = export_table(), font = font(),
            colours](const QString& title) { return export_image(chart, title, table, font, colours); };
}

QPixmap GraphPanel::render_export_image() { return graph_picture()(export_title()); }

std::string saved_run_identity(const std::filesystem::path& file) {
    std::error_code error;
    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(std::filesystem::absolute(file, error), error);
    return "saved-file:" + platform::path_text(resolved);
}

void GraphPanel::on_add_saved_run() {
    const QString chosen = dialogs.open_file(
        app::tr("Import run file"),
        app::tr("Run files (*{suffix})",
                {{"suffix", QString::fromUtf8(result_suffix.data(), static_cast<int>(result_suffix.size()))}}));
    if (chosen.isEmpty()) {
        return;
    }
    const std::filesystem::path path = path_of(chosen);
    try {
        auto [result, label] = load_run(path);
        add_run({std::make_shared<const ComparisonResult>(std::move(result)), QString::fromStdString(label),
                 saved_run_identity(path)});
    } catch (const RunFileError& error) {
        exports_.notify_failed(app::tr("Not imported: {file}", {{"file", QFileInfo(chosen).fileName()}}),
                               tr_message(QString::fromStdString(error.what())));
    }
}

QString GraphPanel::export_stem() const {
    // Use the single visible test video's label, or the reference stem when multiple are visible.
    const std::string key(current_metric().key);
    const SeriesEntry* first = nullptr;
    int lines = 0;
    for (const auto& [id, entry] : entries_) {  // In table order.
        if (entry.visible && entry.result->has_metric(key)) {
            first = first ? first : &entry;
            ++lines;
        }
    }
    return !first ? QStringLiteral("comparison") : lines == 1 ? first->label : text_of(first->result->source.stem());
}

QString GraphPanel::statistics_stem() const {
    return export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)) + "_statistics";
}

std::string GraphPanel::statistics_text(const std::vector<LineStatistics>& lines, bool json) const {
    const MetricDefinition& metric = current_metric();
    const std::string key(metric.key);
    std::string text;
    if (json) {
        // Tabular JSON using untranslated schema keys ("label", "mean"/"score",
        // score_stat_keys(), threshold labels) with numeric values or null if unscored.
        using Json = nlohmann::ordered_json;
        const bool per_video = metric.kind == MetricKind::sequence;
        Json columns = Json::array({"label", per_video ? "score" : "mean"});
        if (has_harmonic_mean(metric.key)) {
            columns.push_back("harmonic_mean");
        }
        for (const std::string& stat : score_stat_keys()) {
            columns.push_back(stat);
        }
        for (const Threshold& threshold : metric.thresholds) {
            columns.push_back(threshold_label(threshold).toStdString());
        }
        Json list = Json::array();
        for (const LineStatistics& line : lines) {
            const bool scored = line.stats.count > 0;
            const std::optional<double> first = per_video ? line.whole
                                                : scored  ? std::optional<double>(line.stats.mean)
                                                          : std::nullopt;
            Json row = Json::array({line.label.toStdString(), json_number(first)});
            if (has_harmonic_mean(metric.key)) {
                row.push_back(scored ? json_number(line.stats.harmonic_mean) : Json(nullptr));
            }
            for (const std::string& stat : score_stat_keys()) {
                row.push_back(scored ? json_number(score_stat(line.stats, stat)) : Json(nullptr));
            }
            for (std::size_t band = 0; band < metric.thresholds.size(); ++band) {
                row.push_back(scored && band < line.stats.thresholds.size()
                                  ? json_number(line.stats.thresholds[band].percentage)
                                  : Json(nullptr));
            }
            list.push_back(std::move(row));
        }
        const std::optional<std::pair<int, int>> range = highlighted_frames();
        nlohmann::ordered_json frames = nullptr;
        if (range) {
            frames = {{"first_frame", range->first}, {"last_frame", range->second}};
        }
        text = python_json_dumps(nlohmann::ordered_json{
                   {"metric", key}, {"frames", frames}, {"columns", columns}, {"rows", list}}) +
               "\n";
    } else {
        const auto [headers, rows] = app::export_table(lines, metric);
        const auto line = [](const std::vector<QString>& shown) {
            std::vector<std::string> cells;
            for (const QString& cell : shown) {
                cells.push_back(cell.toStdString());
            }
            return csv_line(cells);
        };
        text = line(headers);
        for (const auto& [label, colour, cells] : rows) {
            std::vector<QString> shown{label};
            append(shown, cells);
            text += line(shown);
        }
    }
    return text;
}

void GraphPanel::export_statistics(bool json) {
    if (!shown_graph()) {
        return;
    }
    exports_.save_data_as(dialogs, app::tr("Export statistics"), statistics_stem(), json ? "json" : "csv",
                          [text = statistics_text(shown_stats(), json)] { return text; });
}

bool GraphPanel::shown_graph() const {
    MetricPage* page = current_page();
    return page != nullptr && page->chart().has_data();
}

QString GraphPanel::png_name() const {
    return suggested_file_name(export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)), ".png");
}

void GraphPanel::on_export_png() {
    if (shown_graph()) {
        exports_.save_graph_as(dialogs, app::tr("Export graph"), png_name(), export_title(), graph_picture());
    }
}

void GraphPanel::on_export_difference() {
    // Exports all-metric (first - second) difference CSV on the background WriteQueue.
    const std::optional<std::pair<int, int>> pair = difference_on_ ? shown_difference_pair() : std::nullopt;
    if (!pair) {
        return;
    }
    // Pin both results before opening the save dialog in case entries_ mutates meanwhile.
    const std::shared_ptr<const ComparisonResult> first = entries_.at(pair->first).result;
    const std::shared_ptr<const ComparisonResult> second = entries_.at(pair->second).result;
    const QString path =
        dialogs.save_file(app::tr("Export the difference"), difference_name(*pair), app::tr("CSV file (*.csv)"));
    if (!path.isEmpty()) {
        write_difference(first, second, path);
    }
}

QString GraphPanel::difference_name(const std::pair<int, int>& pair) const {
    // Match CLI --difference naming (test video stems); fall back to series labels if stems match or are empty.
    const SeriesEntry& first = entries_.at(pair.first);
    const SeriesEntry& second = entries_.at(pair.second);
    const std::string first_name = platform::path_text(first.result->distorted.stem());
    const std::string second_name = platform::path_text(second.result->distorted.stem());
    const bool by_video = !first_name.empty() && !second_name.empty() && first_name != second_name;
    return QString::fromStdString(
        safe_filename_stem(by_video ? difference_label(first_name, second_name)
                                    : difference_label(first.label.toStdString(), second.label.toStdString())) +
        ".csv");
}

void GraphPanel::write_difference(std::shared_ptr<const ComparisonResult> first,
                                  std::shared_ptr<const ComparisonResult> second, const QString& path) {
    // Write off the UI thread and report completion to the export indicator.
    const QString description = app::tr("export {name}", {{"name", name_of(path_of(path))}});
    file_writes_->submit(
        description,
        [first = std::move(first), second = std::move(second), out = path_of(path)] {
            export_difference_csv(*first, *second, out);
        },
        [this, path, description](const QString& error) {
            report_to(exports_.reporter(),
                      error.isEmpty()
                          ? ExportOutcome{QStringList{path}, {}, {}}
                          : ExportOutcome{{},
                                          tr_message(error),
                                          app::tr("Could not {description}: {error}",
                                                  {{"description", description}, {"error", tr_message(error)}})});
        });
}

std::optional<std::pair<int, int>> GraphPanel::shown_difference_pair() const {
    const MetricPage* page = current_page();
    return page == nullptr ? std::nullopt : page->lines().difference_pair();
}

std::vector<std::string> GraphPanel::selected_identities() {
    refresh_view();  // Ensure table rows match current entries_.
    std::vector<std::string> identities;
    for (const int line : stats_table_->selected_lines()) {
        if (const auto entry = entries_.find(line); entry != entries_.end()) {
            identities.push_back(entry->second.identity);
        }
    }
    return identities;
}

void GraphPanel::fill_stats_menu(QMenu& menu, int row) {
    // Offer per-video ZIP export (if exportable by the host) followed by statistics/difference exports.
    const std::optional<int> line = stats_table_->line_at(row);
    if (const auto entry = line ? entries_.find(*line) : entries_.end();
        entry != entries_.end() && !entry->second.identity.empty() &&
        host_.video_exportable(entry->second.identity)) {
        const std::vector<std::string> chosen = host_.export_items();
        QAction* this_video = menu.addAction(export_action_text(ExportScope::this_video, chosen));
        this_video->setEnabled(!export_contents(chosen).isEmpty());
        connect(this_video, &QAction::triggered, this,
                [this, identity = entry->second.identity] { emit video_export_requested(identity); });
        menu.addSeparator();
    }
    add_statistics_items(menu);
}

void GraphPanel::add_statistics_items(QMenu& menu) {
    if (!shown_graph()) {
        return;
    }
    connect(menu.addAction(app::tr("Statistics as CSV...")), &QAction::triggered, this,
            [this] { export_statistics(false); });
    connect(menu.addAction(app::tr("Statistics as JSON...")), &QAction::triggered, this,
            [this] { export_statistics(true); });
    add_difference_item(menu);
}

void GraphPanel::add_difference_item(QMenu& menu) {
    if (difference_on_ && shown_difference_pair()) {
        connect(menu.addAction(app::tr("Difference as CSV...")), &QAction::triggered, this,
                [this] { on_export_difference(); });
    }
}

void GraphPanel::fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position) {
    // Offer "Show frame in Video Compare" for the frame under the cursor (even
    // for imported runs — MainWindow explains if it cannot be opened), plus graph exports.
    const ChartWidget& chart = page.chart();
    std::vector<std::pair<const MetricCurve*, int>> frames;
    if (const std::optional<double> keys_at = chart.keys_menu_time()) {
        // Keyboard context menu: use the exact cursor timestamp directly so sub-pixel
        // frame spacing does not round to an adjacent frame.
        frames = page.frames_at(*keys_at, std::numeric_limits<double>::infinity());
    } else if (chart.plot_rect().contains(position)) {
        frames = page.frames_at(chart.time_at(position.x()), chart.value_at(position.y()));
    }
    const auto add_open = [this](QMenu& into, const QString& text, std::string identity, int frame) {
        connect(into.addAction(text), &QAction::triggered, this,
                [this, identity = std::move(identity), frame] { emit video_compare_requested(identity, frame); });
    };
    if (frames.size() == 1) {
        add_open(menu, app::tr("Show frame {frame} in Video Compare", {{"frame", frames.front().second}}),
                 frames.front().first->identity, frames.front().second);
    } else if (!frames.empty()) {
        // Multiple curves: group under a submenu by curve label.
        QMenu* videos = menu.addMenu(app::tr("Show frame in Video Compare"));
        for (const auto& [line, frame] : frames) {
            add_open(*videos, app::tr("{video}: frame {frame}", {{"video", line->label}, {"frame", frame}}),
                     line->identity, frame);
        }
    }
    if (!frames.empty()) {
        menu.addSeparator();
    }
    if (shown_graph()) {
        connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { on_export_png(); });
        add_difference_item(menu);
    }
}

void GraphPanel::show_graph_menu(MetricPage& page, const QPoint& position) {
    QMenu menu(this);
    fill_graph_menu(menu, page, position);
    if (!menu.isEmpty()) {
        menu.exec(page.chart().mapToGlobal(position));
    }
}

void GraphPanel::show_stats_menu(const QPoint& position) {
    QMenu menu(this);
    fill_stats_menu(menu, stats_table_->rowAt(position.y()));
    if (!menu.isEmpty()) {
        menu.exec(stats_table_->viewport()->mapToGlobal(position));
    }
}

}  // namespace vml::app

#include "saved_results_panel.h"
#include "saved_results_parts.h"

#include <QAbstractButton>
#include <QApplication>
#include <QButtonGroup>
#include <QCoreApplication>
#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLayout>
#include <QMenu>
#include <QPalette>
#include <QRadioButton>
#include <QScrollArea>
#include <QSizePolicy>
#include <QStyle>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <utility>
#include <variant>

#include "i18n.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/cvvdp.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/results_summary.h"
#include "vml/stats.h"

namespace vml::app {

namespace {

using saved_results_parts::metric_label;
using saved_results_parts::time_text;

// Formats a saved score's aggregate value using its metric's precision (or "—" if unavailable).
QString score_text(const std::string& key, const MetricResult& score, const ScoreStats* stats) {
    std::optional<double> value;
    if (const auto* sequence = std::get_if<SequenceMetricResult>(&score)) {
        value = sequence->score;  // Whole-video JOD is independent of the timeline mean.
    } else {
        const auto& frames = std::get<FrameMetricResult>(score);
        if (!stats || frames.key != saved_as(key)) {
            value = frames.aggregate();  // Unknown metric or archive key differs from its file name.
        } else if (stats->count) {
            value = stats->mean;
        }
    }
    if (const MetricDefinition* metric = find_metric(key); metric != nullptr) {
        return qt_text(metric->format_value(value));
    }
    return value ? QString::number(*value) : QStringLiteral("—");
}

const MetricProvenance& score_provenance(const MetricResult& score) {
    return std::visit([](const auto& metric) -> const MetricProvenance& { return metric.provenance; }, score);
}

QString score_device(const MetricProvenance& provenance) {
    return made_on_gpu(provenance) ? QStringLiteral("GPU") : QStringLiteral("CPU");
}

}  // namespace

void SavedResultsPanel::clear_layout(QLayout* layout) {
    // Recursively delete child widgets inside nested layouts (deleting a layout alone leaves them behind).
    while (QLayoutItem* item = layout->takeAt(0)) {
        if (QLayout* inner = item->layout()) {
            clear_layout(inner);
        }
        delete item->widget();
        delete item;
    }
}

void SavedResultsPanel::show_details(const QModelIndexList& rows) {
    clear_layout(details_grid_);
    // Equal column widths across the score card grid.
    for (int column = 0; column < tiles_a_row; ++column) {
        details_grid_->setColumnStretch(column, 1);
    }
    details_name_->clear_text();
    details_button_->setEnabled(false);  // Enabled once background score read completes
    if (rows.size() != 1) {
        auto* none = new QLabel(rows.empty() ? app::tr("Select a result to see its saved scores.")
                                             : app::tr("Select one result to see its saved scores."));
        none->setWordWrap(true);
        // Span all columns without alignment so the wrapped placeholder fills the column width.
        details_grid_->addWidget(none, 0, 0, 1, -1);
        return;
    }
    const SavedComparison& saved = comparison(rows.front());
    details_name_->set_text(qt_text(saved.label), qt_text(saved.label));
    if (details_read_ && details_read_->folder == saved.folder) {
        details_button_->setEnabled(true);
        show_scores(saved);
        return;
    }
    // Load full score files off the UI thread so large per-frame histories do not freeze selection.
    details_grid_->addWidget(new QLabel(app::tr("Reading...")), 0, 0, 1, -1, Qt::AlignLeft | Qt::AlignTop);
    if (details_reading_->isRunning() && !details_cancel_.cancelled() && details_reading_folder_ == saved.folder) {
        return;  // Already reading this folder for the current listing
    }
    details_cancel_.cancel();
    details_cancel_ = CancelToken();
    details_reading_folder_ = saved.folder;
    details_reading_->setFuture(QtConcurrent::run([saved, listing = listing_, cancel = details_cancel_] {
        ReadScores read{saved.folder, {}, {}, listing};
        const auto reader = saved_score_reader();
        for (const SavedScoreFile& file : saved.scores) {
            if (cancel.cancelled()) {
                return read;  // Incomplete read is discarded by finished handler
            }
            const auto [entry, added] = read.scores.try_emplace(file.file);
            if (!added) continue;  // A Y plane can share the plain metric's file.
            entry->second = reader(file.file);
            if (const auto& score = entry->second) {
                if (const MetricDefinition* metric = find_metric(file.key)) {
                    const std::vector<float>& values = std::visit(
                        [](const auto& result) -> const std::vector<float>& { return result.values; }, score->metric);
                    read.stats[file.file] = compute_stats(values, *metric);
                }
            }
        }
        read.complete = true;
        return read;
    }));
}

void SavedResultsPanel::wait_for_details() {
    details_reading_->waitForFinished();
    QCoreApplication::sendPostedEvents(details_reading_);
}

const SavedScore* SavedResultsPanel::read_score(const std::filesystem::path& file) const {
    if (!details_read_) return nullptr;
    const auto read = details_read_->scores.find(file);
    return read != details_read_->scores.end() && read->second ? &*read->second : nullptr;
}

const ScoreStats* SavedResultsPanel::read_stats(const std::filesystem::path& file) const {
    if (!details_read_) return nullptr;
    const auto found = details_read_->stats.find(file);
    return found == details_read_->stats.end() ? nullptr : &found->second;
}

QString SavedResultsPanel::unusable_note(const SavedScore* score) {
    if (score == nullptr) {
        return app::tr("can't be read");
    }
    // Flag outdated scores that the Videos tab would recalculate.
    return score->outdated ? app::tr("out of date: scored again when compared") : QString();
}

std::optional<std::filesystem::path> SavedResultsPanel::used_file(const SavedComparison& saved,
                                                                  const std::string& key) const {
    if (const auto picked = picked_.find(saved.folder); picked != picked_.end()) {
        if (const auto file = picked->second.find(key);
            file != picked->second.end() && unusable_note(read_score(file->second)).isEmpty()) {
            return file->second;
        }
    }
    // Cards, details and used_score all require the selected folder's completed read.
    const auto score_of = [this](const std::filesystem::path& file) { return read_score(file); };
    const auto videos = [this, &saved, &key](const SavedScoreChoice& choice) {
        return host_.videos_would_use(saved, key, choice);
    };
    return saved_score_by_rule(saved, key, saved_score_rule(settings_), score_of, videos);
}

std::optional<std::filesystem::path> SavedResultsPanel::used_score(const std::string& key) const {
    const auto rows = visible_rows();
    if (rows.size() != 1 || !details_read_ || details_read_->folder != comparison(rows.front()).folder) {
        return std::nullopt;
    }
    return used_file(comparison(rows.front()), key);
}

void SavedResultsPanel::fill_provenance(SavedScoreRow& row, const MetricResult& score) const {
    const auto& provenance = score_provenance(score);
    row.device = score_device(provenance);
    row.made = qt_text(made_text(provenance)).trimmed();
    if (const auto model = provenance.parameters.find("model"); model != provenance.parameters.end()) {
        // Display the short model name for bundled VMAF models rather than the full path.
        row.model = qt_text(model_shown(qt_text(model->second).remove(QLatin1Char('"')).toStdString()));
    }
    if (const auto* cvvdp = std::get_if<SequenceMetricResult>(&score)) {
        if (const std::optional<CvvdpSettings> display = cvvdp_display_of(*cvvdp)) {
            const std::optional<CvvdpPreset> preset = matching_cvvdp_preset(*display, settings_.cvvdp_presets_json, "");
            row.model = preset ? app::tr(qt_text(preset->name)) : app::tr("a display of its own");
        }
    }
}

std::vector<SavedScoreRow> SavedResultsPanel::detail_rows(const SavedComparison& saved) const {
    std::vector<SavedScoreRow> rows;
    rows.reserve(saved.scores.size());
    for (const std::string& key : in_order_shown(saved.keys())) {
        const auto used = used_file(saved, key);
        const auto files = score_files_in_load_order(saved, key, {});
        for (const SavedScoreFile* file : files) {
            SavedScoreRow& row = rows.emplace_back();
            row.key = key;
            row.file = file->file;
            row.saved = time_text(file->saved);
            row.used = used == row.file;
            row.versions = static_cast<int>(files.size());
            const SavedScore* score = read_score(row.file);
            row.note = unusable_note(score);
            if (score) {
                const ScoreStats* stats = read_stats(row.file);
                row.score = score_text(key, score->metric, stats);
                if (stats) row.stats = *stats;
                fill_provenance(row, score->metric);
            } else {
                row.score = QStringLiteral("\u2014");
            }
        }
    }
    return rows;
}

SavedScoresPanel* SavedResultsPanel::open_details() {
    const auto rows = visible_rows();
    if (rows.size() != 1 || !details_read_ || details_read_->folder != comparison(rows.front()).folder) {
        return nullptr;
    }
    const SavedComparison& saved = comparison(rows.front());
    auto* panel = new SavedScoresPanel(app::tr("Score summary of {name}", {{"name", qt_text(saved.label)}}),
                                       detail_rows(saved), settings_.saved_details_columns, this);
    panel->setAttribute(Qt::WA_DeleteOnClose);
    panel->set_anchor(details_button_);
    panel->picked = [this, folder = saved.folder](const std::string& key, const std::filesystem::path& file) {
        picked_[folder][key] = file;
        show_details();  // Refresh cards in place while keeping the popup open
    };
    connect(panel, &SavedScoresPanel::settings_requested, this, [this] { emit scores_settings_requested(); });
    // Wire the popup's SaveButton for quick-saving or Save As (JSON / CSV).
    SaveButton* save = panel->save_button();
    save->why_not = [this] { return host_.quick_formats().empty() ? no_format_text() : QString(); };
    save->describe = [this] { return quick_save_tooltip(app::tr("this score summary"), host_.quick_formats()); };
    save->save = [this] {
        load_selected([this](const std::vector<LoadedSavedResult>& results) { host_.save_score_summary(results); });
    };
    save->save_as = [this](QMenu& menu) {
        for (const auto& [text, kind] : {std::pair(app::tr("Score summary as JSON..."), Export::score_summary_json),
                                         std::pair(app::tr("Score summary as CSV..."), Export::score_summary_csv)}) {
            connect(menu.addAction(text), &QAction::triggered, this, [this, kind] { export_selected(kind); });
        }
    };
    panel->show_under(details_button_);
    return panel;
}

void SavedResultsPanel::show_scores(const SavedComparison& saved) {
    // Build score cards: either one card per metric (active score) or one per saved version
    // with radio buttons to switch the active version.
    const bool each = settings_.saved_score_versions == "each";
    int placed = 0;
    QWidget* last_pick = nullptr;
    for (const std::string& key : in_order_shown(saved.keys())) {
        const auto used = used_file(saved, key);
        const auto files = score_files_in_load_order(saved, key, {});
        const int versions = static_cast<int>(files.size());
        const bool picks = each && versions > 1;
        const QString label = metric_label(key);
        QButtonGroup* group = nullptr;  // Owned by the first radio button in this metric's group
        for (const SavedScoreFile* file : files) {
            const bool active = used == file->file;
            if (!each && !active) continue;
            const SavedScore* score = read_score(file->file);
            const QString value = score ? score_text(key, score->metric, read_stats(file->file)) : QStringLiteral("\u2014");
            const QString note = unusable_note(score);
            QString line = note.isEmpty() && score ? score_device(score_provenance(score->metric)) : note;
            QString tip;
            QString badge;  // Highlighted count badge (e.g. "2 saved") when multiple versions exist
            if (picks) {
                line += QStringLiteral(" \u00B7 ") + time_text(file->saved);
            } else if (versions > 1) {
                badge = ntr("{count} saved", "{count} saved", versions);
                tip = ntr("{count} saved score for this metric. Open the details panel above to choose which one is "
                          "used.",
                          "{count} saved scores for this metric. Open the details panel above to choose which one is "
                          "used.",
                          versions);
            }
            QWidget* name = nullptr;
            if (picks) {
                auto* pick = new QRadioButton(label);
                pick->setObjectName("pick_" + QString::fromStdString(key));
                pick->setChecked(active);
                pick->setEnabled(note.isEmpty());
                pick->setToolTip(app::tr("Use this score"));
                group = group != nullptr ? group : new QButtonGroup(pick);
                group->addButton(pick);
                connect(pick, &QRadioButton::toggled, this,
                        [this, key, folder = saved.folder, path = file->file](bool on) {
                            if (on) picked_[folder][key] = path;
                        });
                name = pick;
            } else {
                name = new QLabel(label);
            }
            details_grid_->addWidget(make_tile(key, name, value, line, badge, tip), placed / tiles_a_row,
                                     placed % tiles_a_row);
            ++placed;
            if (picks) {
                // Keep newly created radio buttons in visual tab order inside the Saved Scores column.
                QWidget::setTabOrder(last_pick != nullptr ? last_pick : details_scroll_, name);
                last_pick = name;
            }
        }
    }
}

QLabel* SavedResultsPanel::saved_badge(const std::string& key, const QString& text, const QString& tip) {
    // Bold link-colored badge so users notice when multiple saved versions exist.
    auto* badge = new QLabel(text);
    badge->setObjectName("saved_" + QString::fromStdString(key));
    badge->setToolTip(tip);
    theme::style(badge, "color: {link}; font-weight: bold;");
    return badge;
}

QWidget* SavedResultsPanel::make_tile(const std::string& key, QWidget* name, const QString& score,
                                      const QString& line, const QString& badge, const QString& badge_tip) const {
    // Styled card frame: muted metric name + optional badge, large score, and muted subtitle.
    auto* tile = new QFrame;
    tile->setObjectName("tile_" + QString::fromStdString(key));
    tile->setFrameShape(QFrame::StyledPanel);
    theme::set_role(tile, "tile");
    tile->setFixedHeight(tile_height());
    auto* tile_layout = new QVBoxLayout(tile);
    tile_layout->setContentsMargins(8, 5, 8, 5);
    tile_layout->setSpacing(1);
    if (qobject_cast<QLabel*>(name) != nullptr) {
        theme::style(name, "color: {muted};");
    }
    auto* name_row = new QHBoxLayout;
    name_row->setSpacing(4);
    name_row->addWidget(name);
    name_row->addStretch(1);
    if (!badge.isEmpty()) {
        name_row->addWidget(saved_badge(key, badge, badge_tip));
    }
    tile_layout->addLayout(name_row);
    auto* score_label = new QLabel(score);
    score_label->setObjectName("score_" + QString::fromStdString(key));
    QFont large = score_label->font();
    large.setPointSizeF(large.pointSizeF() * 1.4);
    large.setWeight(QFont::DemiBold);
    score_label->setFont(large);
    tile_layout->addWidget(score_label);
    auto* made = new ElidedLabel;
    made->setObjectName("made_" + QString::fromStdString(key));
    made->set_text(line);
    theme::style(made, "color: {muted};");
    tile_layout->addWidget(made);
    tile_layout->addStretch(1);
    // Expose "Metric: Score" as a single accessible label for screen readers.
    const auto* name_label = qobject_cast<QLabel*>(name);
    const auto* name_button = qobject_cast<QAbstractButton*>(name);
    const QString metric = name_label != nullptr    ? name_label->text()
                           : name_button != nullptr ? name_button->text()
                                                    : QString();
    tile->setAccessibleName(metric.isEmpty() ? score : metric + QStringLiteral(": ") + score);
    return tile;
}

int SavedResultsPanel::tile_height() const {
    // Uniform card height: title/radio row + large score + subtitle + margins/borders.
    const QFontMetrics text = fontMetrics();
    QFont large = font();
    large.setPointSizeF(large.pointSizeF() * 1.4);
    const int name = std::max(text.height(), style()->pixelMetric(QStyle::PM_ExclusiveIndicatorHeight) + 2);
    return name + QFontMetrics(large).height() + text.height() + 10 + 2 * 1 + 4;
}

int SavedResultsPanel::scores_column_width() const {
    // Compute column width to fit `tiles_a_row` cards wide enough for the longest metric label or score.
    const QFontMetrics text = fontMetrics();
    QFont large = font();
    large.setPointSizeF(large.pointSizeF() * 1.4);
    large.setWeight(QFont::DemiBold);
    int card = QFontMetrics(large).horizontalAdvance(QStringLiteral("100.0000"));
    const int radio = style()->pixelMetric(QStyle::PM_ExclusiveIndicatorWidth) +
                      style()->pixelMetric(QStyle::PM_RadioButtonLabelSpacing);  // Reserve space for radio indicator
    for (const MetricDefinition& metric : metrics()) {
        card = std::max(card, text.horizontalAdvance(qt_text(metric.short_label)) + radio);
    }
    card += 16 + 2;
    const int spacing = std::max(style()->pixelMetric(QStyle::PM_LayoutHorizontalSpacing), 6);
    return tiles_a_row * card + (tiles_a_row - 1) * spacing + 2 * 12 + style()->pixelMetric(QStyle::PM_ScrollBarExtent);
}

void SavedResultsPanel::scores_settings_changed() { show_details(); }

void SavedResultsPanel::draw_details_icon() {
    // Render the ⓘ icon in the current theme's window text color.
    details_button_->setIcon(info_icon(palette().color(QPalette::WindowText), devicePixelRatioF()));
}

void SavedResultsPanel::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if ((event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange) &&
        details_button_ != nullptr) {
        draw_details_icon();  // Match updated theme text color
    }
}

SavedResultsPanel::LoadJob SavedResultsPanel::load_job() const {
    LoadJob job;
    for (const QModelIndex& row : ordered_rows()) {
        const auto& saved = comparison(row);
        job.comparisons.push_back(saved);
        if (const auto picked = picked_.find(saved.folder); picked != picked_.end()) {
            job.picks.insert(*picked);
        }
        if (details_read_ && details_read_->folder == saved.folder) {
            job.shown = details_read_;
        }
    }
    job.settings = settings_;
    return job;
}

std::vector<LoadedSavedResult> SavedResultsPanel::load(const LoadJob& job) {
    const SavedScoreRule rule = saved_score_rule(job.settings);
    // Replicate the Videos tab's "videos" pick rule off-thread using the snapshotted settings.
    VideosWouldUse would_use(job.settings, vship_available);
    std::vector<LoadedSavedResult> results;
    results.reserve(job.comparisons.size());
    const SavedScoreReads empty;
    for (const SavedComparison& saved : job.comparisons) {
        // A cached failure is a completed read. Only absent files need a worker-local read.
        const auto& shown = job.shown && job.shown->folder == saved.folder ? job.shown->scores : empty;
        SavedScoreReads reads;
        const auto reader = saved_score_reader();
        const auto score_of = [&](const std::filesystem::path& file) -> const SavedScore* {
            const auto found = shown.find(file);
            if (found == shown.end()) return read_once(reads, file, reader);
            return found->second ? &*found->second : nullptr;
        };
        auto chosen = saved_scores_by_rule(saved, rule, score_of, &would_use);
        // Apply user-picked overrides when still valid and not outdated.
        if (const auto picked = job.picks.find(saved.folder); picked != job.picks.end()) {
            for (const auto& [key, file] : picked->second) {
                if (const SavedScore* score = score_of(file); score && !score->outdated) {
                    chosen[key] = file;
                }
            }
        }
        // Copy only usable scores requested by the loader, leaving the displayed histories intact.
        const auto read = [&](const std::filesystem::path& file) -> std::optional<SavedScore> {
            const auto found = shown.find(file);
            if (found == shown.end()) return take_read(reads, file, reader);
            const auto& score = found->second;
            return score && !score->outdated ? score : std::nullopt;
        };
        std::optional<std::pair<ComparisonResult, std::string>> loaded = load_saved_comparison(saved, chosen, read);
        if (!loaded) {
            continue;
        }
        auto result = std::make_shared<ComparisonResult>(std::move(loaded->first));
        // Hide companion YUV plane scores unless YUV planes are enabled in Settings
        // (standalone planes saved via CLI `-m psnr_yuv_u` are preserved).
        if (!job.settings.show_yuv_planes) {
            drop_planes_of_scored_metrics(result->metric_results);
        }
        // Record each active score file's saved timestamp from the directory listing.
        std::map<std::string, std::chrono::system_clock::time_point> times;
        for (const SavedScoreFile& file : saved.scores) {
            if (const auto used = chosen.find(file.key); used != chosen.end() && used->second == file.file) {
                times[file.key] = file.saved;
            }
        }
        results.push_back({std::move(result), qt_text(loaded->second), saved.folder, std::move(times)});
    }
    return results;
}

std::vector<LoadedSavedResult> SavedResultsPanel::selected_results() const { return load(load_job()); }

namespace {

// RAII busy cursor guard for asynchronous selection loads.
struct BusyCursor {
    BusyCursor() { QApplication::setOverrideCursor(Qt::BusyCursor); }
    ~BusyCursor() { QApplication::restoreOverrideCursor(); }
    BusyCursor(const BusyCursor&) = delete;
    BusyCursor& operator=(const BusyCursor&) = delete;
};

}  // namespace

void SavedResultsPanel::load_selected(std::function<void(std::vector<LoadedSavedResult>)> then) {
    using Loading = QFutureWatcher<std::vector<LoadedSavedResult>>;
    auto* loading = new Loading(this);
    connect(loading, &Loading::finished, this,
            [loading, busy = std::make_shared<BusyCursor>(), then = std::move(then)]() mutable {
                std::vector<LoadedSavedResult> results = loading->future().takeResult();
                loading->deleteLater();
                busy.reset();  // Restore normal cursor before an export opens a Save dialog
                then(std::move(results));
            });
    loading->setFuture(QtConcurrent::run(&SavedResultsPanel::load, load_job()));
}

}  // namespace vml::app

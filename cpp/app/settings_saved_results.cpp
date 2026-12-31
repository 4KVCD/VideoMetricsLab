// Settings > Saved Results page: score version selection, details columns,
// cache summary counting, index rebuild, and scoped deletion.
#include "settings_panel.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDate>
#include <QDateEdit>
#include <QDateTime>
#include <QEasingCurve>
#include <QFormLayout>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QPalette>
#include <QPromise>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>
#include <QVariantAnimation>
#include <QtConcurrent>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "dialogs.h"
#include "file_writes.h"
#include "formatting.h"
#include "i18n.h"
#include "label_widgets.h"
#include "saved_deletion.h"
#include "saved_period.h"
#include "saved_score_details.h"
#include "setting_controls.h"
#include "settings_panel_parts.h"
#include "theme.h"
#include "vml/app_log.h"
#include "vml/black_bars.h"
#include "vml/cancel.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "vml/saved_scores.h"
#include "vml/saved_results.h"
#include "window_helpers.h"

namespace vml::app {

using settings_parts::control_row;
using settings_parts::open_folder;
using settings_parts::text_of;

struct SavedResultsState : QObject {
    explicit SavedResultsState(QObject* parent)
        : QObject(parent),
          counting_(new QFutureWatcher<CacheSummary>(this)),
          rebuilding_(new QFutureWatcher<std::optional<int>>(this)),
          deletion_listing_(new QFutureWatcher<std::vector<SavedComparison>>(this)) {}

    QFutureWatcher<CacheSummary>* counting_ = nullptr;
    CancelToken counting_cancel_;
    std::unique_ptr<const CacheSummary> counted_;
    std::filesystem::path counted_folder_;
    QFutureWatcher<std::optional<int>>* rebuilding_ = nullptr;
    CancelToken rebuilding_cancel_;
    std::shared_ptr<std::optional<ClearedResults>> cleared_;
    QFutureWatcher<std::vector<SavedComparison>>* deletion_listing_ = nullptr;
    CancelToken deletion_cancel_;
    std::filesystem::path deletion_folder_;
    bool dates_chosen_ = false;
    QString deleted_note_;
    QVariantAnimation* delete_pulse_ = nullptr;
    QLabel* delete_days_label_ = nullptr;
    QLabel* delete_to_label_ = nullptr;
};

void SettingsPanel::init_saved_results() {
    saved_results_ = new SavedResultsState(this);
    connect(saved_results_->counting_, &QFutureWatcher<CacheSummary>::finished, this,
            [this] { show_cache_summary(); });
    connect(saved_results_->rebuilding_, &QFutureWatcher<std::optional<int>>::finished, this,
            [this] { show_index_rebuilt(); });
    connect(saved_results_->deletion_listing_, &QFutureWatcher<std::vector<SavedComparison>>::finished, this,
            [this] { ask_and_delete(saved_results_->deletion_listing_->future().takeResult()); });
}

void SettingsPanel::shutdown_saved_results() {
    if (saved_results_ == nullptr) {
        return;
    }
    saved_results_->counting_cancel_.cancel();
    saved_results_->rebuilding_cancel_.cancel();
    saved_results_->deletion_cancel_.cancel();
}

void SettingsPanel::start_cache_count() {
    saved_results_->counted_.reset();
    saved_results_->counted_folder_ = cache_folder();
    saved_results_->counting_cancel_.cancel();
    saved_results_->counting_cancel_ = CancelToken();
    saved_results_->counting_->setFuture(
        QtConcurrent::run([folder = saved_results_->counted_folder_, cancel = saved_results_->counting_cancel_] {
            return vml::cache_summary(folder, [&cancel] { return cancel.cancelled(); });
        }));
}

void SettingsPanel::test_supply_count(CacheSummary summary) {
    saved_results_->counted_folder_ = cache_folder();
    saved_results_->deletion_folder_ = saved_results_->counted_folder_;
    QPromise<CacheSummary> result;
    result.start();
    result.addResult(std::move(summary));
    result.finish();
    saved_results_->counting_->setFuture(result.future());
    wait_for_count();
}

bool SettingsPanel::test_ask_and_delete_started(const std::vector<SavedComparison>& listed) {
    ask_and_delete(listed);
    return static_cast<bool>(saved_results_->cleared_);
}

void SettingsPanel::test_finish_delete(std::optional<ClearedResults> outcome) {
    saved_results_->cleared_ = std::make_shared<std::optional<ClearedResults>>(std::move(outcome));
    emit file_writes_.became_idle();
    wait_for_count();
}

QGroupBox* SettingsPanel::build_saved_scores_box() {
    // Saved Results display rules: version-selection rule, card layout, and details columns.
    auto* box = new QGroupBox(app::tr("Saved scores"));
    auto* layout = new QVBoxLayout(box);
    auto* versions = new QLabel(app::tr("When a metric has several saved scores:"));
    versions->setWordWrap(true);
    layout->addWidget(versions);
    saved_pick = combo(&Settings::saved_score_pick,
                       {{app::tr("Match Videos tab settings"), QStringLiteral("videos")},
                        {app::tr("Newest score"), QStringLiteral("newest")},
                        {app::tr("Newest app version"), QStringLiteral("newest_app")}});
    saved_pick->setObjectName(QStringLiteral("savedScorePick"));
    saved_pick->setToolTip(app::tr(
        "Chooses which saved score is shown on each card and used by Metric Graphs and exports (unless you select "
        "another in the details panel). \"Match Videos tab settings\" matches your current settings and falls "
        "back to the newest score."));
    saved_device = combo(&Settings::saved_score_device, {{app::tr("Any device"), QStringLiteral("any")},
                                                          {app::tr("Prefer GPU"), QStringLiteral("gpu")},
                                                          {app::tr("Prefer CPU"), QStringLiteral("cpu")}});
    saved_engine = combo(&Settings::saved_score_engine,
                         {{app::tr("Any engine"), QStringLiteral("any")},
                          {app::tr("Prefer VideoMetricsLab"), QStringLiteral("app")},
                          {app::tr("Prefer FFmpeg"), QStringLiteral("ffmpeg")}});
    for (QComboBox* first : {saved_device, saved_engine}) {
        first->setToolTip(app::tr("When multiple scores tie for newest, prefers scores from this device or engine. "
                                  "Ignored when \"Match Videos tab settings\" is selected."));
    }
    const auto follow_pick = [this] {
        const bool own = saved_pick->currentData().toString() != QStringLiteral("videos");
        saved_device->setEnabled(own);
        saved_engine->setEnabled(own);
    };
    connect(saved_pick, &QComboBox::currentIndexChanged, this, follow_pick);
    follow_pick();
    layout->addLayout(control_row(app::tr("Use:"), {saved_pick, saved_device, saved_engine}));
    // Card display mode: one active card per metric vs one card per saved version.
    saved_versions_used = new QRadioButton(app::tr("One card per metric (with version count)"));
    saved_versions_used->setToolTip(
        app::tr("Shows the active score on each card. Open the details panel to view and switch between all saved "
                "versions."));
    auto* saved_versions_each = new QRadioButton(app::tr("Separate card for each saved version"));
    saved_versions_each->setToolTip(
        app::tr("Shows a separate card with its save date for each version; click the radio button on a card to "
                "select it."));
    saved_versions_used->setProperty("value", "used");
    saved_versions_each->setProperty("value", "each");
    auto* group = new QButtonGroup(box);
    group->addButton(saved_versions_used);
    group->addButton(saved_versions_each);
    auto* versions_shown = new QWidget;
    auto* show_row = new QHBoxLayout(versions_shown);
    show_row->setContentsMargins(0, 0, 0, 0);
    show_row->addWidget(new QLabel(app::tr("Show:")));
    show_row->addWidget(saved_versions_used);
    show_row->addWidget(saved_versions_each);
    show_row->addStretch(1);
    layout->addWidget(versions_shown);
    bind(group, &Settings::saved_score_versions);

    auto* columns = new QLabel(app::tr("Columns shown in the score details panel (in addition to metric and score):"));
    columns->setWordWrap(true);
    layout->addWidget(columns);
    // Arrange details-column checkboxes in 4-row vertical groups (basic stats, worst tails, metadata).
    auto* grid = new QGridLayout;
    const std::vector<std::string>& keys = saved_details_column_keys();
    for (int index = 0; index < static_cast<int>(keys.size()); ++index) {
        const std::string& key = keys[static_cast<std::size_t>(index)];
        const auto [label, tip] = saved_details_column(key);
        auto* tick = new QCheckBox(label);
        tick->setObjectName(QStringLiteral("savedDetails_") + QString::fromStdString(key));
        tick->setToolTip(tip);
        saved_details_boxes[key] = tick;
        grid->addWidget(tick, index % 4, index / 4);
    }
    bind(saved_details_boxes, keys, &Settings::saved_details_columns);
    grid->setColumnStretch(4, 1);
    layout->addLayout(grid);
    return box;
}

QGroupBox* SettingsPanel::build_saved_results_box() {
    // Cache folder location, summary count, index rebuild, scoped deletion, and reuse toggle.
    auto* saved_box = new QGroupBox(app::tr("Saved results"));
    auto* saved_form = new QFormLayout(saved_box);
    cache_edit = new QLineEdit(text_of(settings_.cache_dir));
    cache_edit->setObjectName("savedResultsFolder");
    const FolderRow cache = folder_row(cache_edit, app::tr("blank = shared user-profile folder"),
                                       app::tr("Where should saved results be kept?"));
    auto* open_cache = new QPushButton(app::tr("Open"));
    connect(open_cache, &QPushButton::clicked, this, [this] { open_folder(cache_folder()); });
    cache.row->addWidget(open_cache);
    saved_form->addRow(app::tr("Folder:"), cache.row);
    run_locked_.insert(run_locked_.end(), {cache_edit, cache.browse});

    cache_summary = new QLabel;
    cache_summary->setObjectName("savedResultsSummary");
    cache_summary->setWordWrap(true);
    saved_form->addRow("", cache_summary);

    // Rebuild the saved-results index from disk (needed only after external edits inside folders).
    rebuild_index_button = new QPushButton(app::tr("Rebuild index"));
    rebuild_index_button->setObjectName("rebuildSavedIndex");
    connect(rebuild_index_button, &QPushButton::clicked, this, [this] { rebuild_index(); });
    rebuild_index_note = new QLabel;
    rebuild_index_note->setObjectName("rebuildSavedIndexNote");
    auto* rebuild_row = new QHBoxLayout;
    rebuild_row->addWidget(rebuild_index_button);
    rebuild_row->addWidget(rebuild_index_note, 1);
    saved_form->addRow("", rebuild_row);
    // Use WrappingLabel so wrapped height matches actual width without QLabel's 80-col vertical padding.
    auto* rebuild_hint = new WrappingLabel;
    rebuild_hint->setObjectName("rebuildSavedIndexHint");
    rebuild_hint->set_text(
        app::tr("Only needed if saved result folders were modified outside VideoMetricsLab. Re-scans all folders "
                "to rebuild the index without deleting or recalculating any scores."));
    theme::style(rebuild_hint, "color: {muted};");
    rebuild_index_button->setAccessibleDescription(rebuild_hint->full_text());
    saved_form->addRow("", rebuild_hint);

    // Scoped deletion controls (all, older than N days, or date range) with live count preview.
    delete_scope = new QComboBox;
    delete_scope->setObjectName("deleteSavedScope");
    delete_scope->addItem(app::tr("Every saved result"), QVariant::fromValue(DeleteScope::all));
    delete_scope->addItem(app::tr("Those saved more than"), QVariant::fromValue(DeleteScope::older));
    delete_scope->addItem(app::tr("Those saved from"), QVariant::fromValue(DeleteScope::between));
    delete_scope->setCurrentIndex(std::max(0, delete_scope->findData(QVariant::fromValue(DeleteScope::older))));
    delete_days = new QSpinBox;
    delete_days->setObjectName("deleteSavedDays");
    delete_days->setRange(1, 3650);
    delete_days->setValue(90);
    saved_results_->delete_days_label_ = new QLabel;
    saved_results_->delete_days_label_->setObjectName("deleteSavedDaysLabel");
    const auto format_days = [this] { saved_results_->delete_days_label_->setText(ntr("day ago", "days ago", delete_days->value())); };
    format_days();
    delete_from = new QDateEdit(QDate::currentDate().addDays(-90));
    delete_to = new QDateEdit(QDate::currentDate());
    saved_results_->delete_to_label_ = new QLabel(app::tr("to"));
    saved_results_->delete_to_label_->setObjectName("deleteSavedToLabel");
    for (QDateEdit* date : {delete_from, delete_to}) {
        date->setCalendarPopup(true);
        date->setDisplayFormat(QLocale().dateFormat(QLocale::ShortFormat));
        connect(date, &QDateEdit::dateChanged, this, [this] {
            saved_results_->dates_chosen_ = true;
            show_delete_preview();
        });
    }
    delete_from->setObjectName("deleteSavedFrom");
    delete_to->setObjectName("deleteSavedTo");
    delete_button = new QPushButton(app::tr("Delete..."));
    delete_button->setObjectName("deleteSavedResults");
    theme::set_role(delete_button, "danger");  // Destructive action
    connect(delete_button, &QPushButton::clicked, this, [this] { delete_saved_results(); });
    connect(delete_scope, &QComboBox::currentIndexChanged, this, [this] {
        show_delete_scope();
        show_delete_preview();
    });
    connect(delete_days, &QSpinBox::valueChanged, this, [this, format_days] {
        format_days();
        show_delete_preview();
    });
    auto* delete_row = new QHBoxLayout;
    delete_row->addWidget(delete_scope);
    delete_row->addWidget(delete_days);
    delete_row->addWidget(saved_results_->delete_days_label_);
    delete_row->addWidget(delete_from);
    delete_row->addWidget(saved_results_->delete_to_label_);
    delete_row->addWidget(delete_to);
    delete_row->addStretch(1);
    delete_row->addWidget(delete_button);
    saved_form->addRow(app::tr("Delete:"), delete_row);
    delete_preview = new QLabel;
    delete_preview->setObjectName("deleteSavedPreview");
    delete_preview->setWordWrap(true);  // Allow wrapping for longer translated status lines
    theme::style(delete_preview, "color: {muted};");
    saved_form->addRow("", delete_preview);
    show_delete_scope();
    run_locked_.insert(run_locked_.end(), {delete_scope, delete_days, delete_from, delete_to, delete_button});

    use_cache = checkbox(
        &Settings::use_cache, app::tr("Reuse a saved result when a video is added again"),
        app::tr("Automatically loads previously saved scores when you add the same reference and test video again, "
                "skipping recalculation."));
    saved_form->addRow("", use_cache);
    // Pointer to the remux-recognition checkbox now grouped under Storage > Extra video scans.
    saved_form->addRow(
        "", muted_note(app::tr("Recognizing remuxed test videos: Settings > Storage > Extra video scans.")));
    return saved_box;
}

SettingsPanel::DeleteScope SettingsPanel::deletion_scope() const {
    return delete_scope->currentData().value<DeleteScope>();
}

SavedPeriod SettingsPanel::deletion_period() const {
    switch (deletion_scope()) {
        case DeleteScope::older:
            return SavedPeriod::older_than(delete_days->value(), std::chrono::system_clock::now());
        case DeleteScope::between:
            return SavedPeriod::between(delete_from->date(), delete_to->date());
        case DeleteScope::all:
            break;
    }
    return {};
}

void SettingsPanel::show_delete_scope() {
    const DeleteScope scope = deletion_scope();
    for (QWidget* widget : {static_cast<QWidget*>(delete_days), static_cast<QWidget*>(saved_results_->delete_days_label_)}) {
        widget->setVisible(scope == DeleteScope::older);
    }
    for (QWidget* widget : {static_cast<QWidget*>(delete_from), static_cast<QWidget*>(saved_results_->delete_to_label_),
                            static_cast<QWidget*>(delete_to)}) {
        widget->setVisible(scope == DeleteScope::between);
    }
}

void SettingsPanel::pulse_delete_preview() {
    // Briefly highlight deletion feedback in bold WindowText, then smoothly fade color
    // and font weight back to muted regular over 2 seconds (after a 2-second hold).
    // Read WindowText from the panel palette since delete_preview's stylesheet overrides its own.
    const QColor from = palette().color(QPalette::WindowText);
    const QColor to = theme::color("muted");
    const auto at = [this, from, to](double t) {
        const auto mix = [t](int a, int b) { return static_cast<int>(std::lround(a + (b - a) * t)); };
        const QColor colour(mix(from.red(), to.red()), mix(from.green(), to.green()), mix(from.blue(), to.blue()));
        delete_preview->setStyleSheet(
            QStringLiteral("color: %1; font-weight: %2;").arg(colour.name()).arg(mix(700, 400)));
    };
    if (saved_results_->delete_pulse_ == nullptr) {
        saved_results_->delete_pulse_ = new QVariantAnimation(this);
        saved_results_->delete_pulse_->setDuration(2000);
        saved_results_->delete_pulse_->setStartValue(0.0);
        saved_results_->delete_pulse_->setEndValue(1.0);
        saved_results_->delete_pulse_->setEasingCurve(QEasingCurve::InOutQuad);
        connect(saved_results_->delete_pulse_, &QVariantAnimation::finished, this,
                [this] { theme::style(delete_preview, "color: {muted};"); });
    }
    saved_results_->delete_pulse_->stop();
    disconnect(saved_results_->delete_pulse_, &QVariantAnimation::valueChanged, this, nullptr);
    connect(saved_results_->delete_pulse_, &QVariantAnimation::valueChanged, this,
            [at](const QVariant& value) { at(value.toDouble()); });
    at(0.0);
    QTimer::singleShot(2000, saved_results_->delete_pulse_, [this] { saved_results_->delete_pulse_->start(); });
}

void SettingsPanel::show_delete_preview() {
    if (!saved_results_->deleted_note_.isEmpty()) {  // Show post-deletion result once before resuming normal preview
        delete_preview->setText(saved_results_->deleted_note_);
        saved_results_->deleted_note_.clear();
        return;
    }
    if (!saved_results_->counted_ || saved_results_->counted_folder_ != cache_folder()) {
        delete_preview->setText(app::tr("Counting the saved results..."));
        return;
    }
    int count = static_cast<int>(saved_results_->counted_->saved.size());
    std::uintmax_t bytes = saved_results_->counted_->bytes;  // Includes bitrate readings only when deleting everything
    if (deletion_scope() != DeleteScope::all) {
        const SavedPeriod period = deletion_period();
        count = 0;
        bytes = 0;
        for (const auto& saved : saved_results_->counted_->saved) {
            if (period.holds(saved.saved)) {
                ++count;
                bytes += saved.bytes;
            }
        }
    }
    delete_preview->setText(count == 0 ? app::tr("No saved results in that range.")
                                       : ntr("Would delete {count} saved result, {size}.",
                                             "Would delete {count} saved results, {size}.", count,
                                             {{"size", saved_size_text(bytes)}}));
}

void SettingsPanel::delete_saved_results() {
    if (saved_results_->cleared_) {
        delete_preview->setText(app::tr("Saved results are already being deleted."));
        pulse_delete_preview();
        return;
    }
    // List comparisons off-thread (including unreadable saves and reference checks) so
    // the confirmation dialog can report how many cannot be rescored.
    saved_results_->deletion_folder_ = cache_folder();
    delete_button->setEnabled(false);
    delete_preview->setText(app::tr("Counting the saved results..."));
    saved_results_->deletion_listing_->setFuture(QtConcurrent::run([folder = saved_results_->deletion_folder_, cancel = saved_results_->deletion_cancel_] {
        return list_saved_comparisons(
            folder, [&cancel] { return cancel.cancelled(); }, ReferenceCheck::now, UnreadableSaves::listed);
    }));
}

void SettingsPanel::wait_for_deletion_count() {
    saved_results_->deletion_listing_->waitForFinished();
    QCoreApplication::sendPostedEvents(saved_results_->deletion_listing_);
}

void SettingsPanel::wait_for_count() {
    saved_results_->counting_->waitForFinished();
    QCoreApplication::sendPostedEvents(saved_results_->counting_);
}

void SettingsPanel::ask_and_delete(std::vector<SavedComparison> chosen) {
    delete_button->setEnabled(!run_active_);
    show_delete_preview();
    const std::filesystem::path directory = saved_results_->deletion_folder_;
    const bool everything = deletion_scope() == DeleteScope::all;
    if (!everything) {
        std::erase_if(chosen, [period = deletion_period()](const SavedComparison& saved) {
            return !period.holds(saved.saved);
        });
    }
    const bool include_bitrates = everything && saved_results_->counted_ && saved_results_->counted_folder_ == directory;
    if (chosen.empty() && !(include_bitrates && saved_results_->counted_->bytes > 0)) {
        delete_preview->setText(app::tr("No saved results in that range: nothing deleted."));
        pulse_delete_preview();
        return;
    }
    SavedDeletion deletion = saved_deletion(chosen, directory);
    deletion.everything = everything;
    if (include_bitrates) {
        deletion.bytes = saved_results_->counted_->bytes;
    }
    // Abort if cancelled or if a run/deletion started while the confirmation dialog was open.
    if (dialogs_.message(saved_deletion_message(deletion)).button != 0 || run_active_ || saved_results_->cleared_) {
        return;
    }
    // Queue deletion on FileWrites so any pending score writes finish first, and capture
    // `directory` by value so a later folder change never deletes the wrong directory.
    saved_results_->cleared_ = std::make_shared<std::optional<ClearedResults>>();
    if (everything) {
        file_writes_.submit(app::tr("delete saved results"), [directory, cleared = saved_results_->cleared_] {
            // Also remove cached black-bar crop detections when clearing the whole cache.
            black_bars::forget_answers();
            std::error_code error;
            const std::filesystem::path black_bars = directory / black_bars_file;
            std::filesystem::remove(black_bars, error);
            if (error) {
                app_log::write(app_log::Level::warning, "vml.crop_detect",
                               "Could not delete " + platform::path_text(black_bars) + ": " + error.message());
            }
            *cleared = vml::clear_saved_results(directory);
        });
    } else {
        // Delete only the exact comparisons shown in the confirmation prompt.
        file_writes_.submit(app::tr("delete saved results"),
                            [directory, chosen = std::move(chosen), cleared = saved_results_->cleared_] {
                                *cleared = vml::delete_and_count(directory, chosen);
                            });
    }
    delete_preview->setText(app::tr("Deleting saved results..."));
}

std::filesystem::path SettingsPanel::cache_folder() const { return cache_folder_of(settings_); }

void SettingsPanel::rebuild_index() {
    // Ignore re-clicks while running rather than disabling the button (avoids shifting keyboard focus).
    if (saved_results_->rebuilding_->isRunning()) {
        return;
    }
    rebuild_index_note->setText(app::tr("Reading the saved results' folders..."));
    saved_results_->rebuilding_->setFuture(QtConcurrent::run([folder = cache_folder(), cancel = saved_results_->rebuilding_cancel_] {
        return vml::rebuild_saved_index(folder, [&cancel] { return cancel.cancelled(); });
    }));
}

void SettingsPanel::show_index_rebuilt() {
    const std::optional<int> read = saved_results_->rebuilding_->result();
    rebuild_index_note->setText(
        read ? ntr("Read {count} saved result into the index.", "Read {count} saved results into the index.", *read)
             : app::tr("The index could not be made in this folder; the saved results are read from their "
                       "folders."));
    refresh_status();  // Recount from the newly rebuilt index
}

void SettingsPanel::show_cache_summary() {
    // Display comparison count, total size, and date span (initializing date pickers until edited).
    saved_results_->counted_ = std::make_unique<const CacheSummary>(saved_results_->counting_->future().takeResult());
    const auto& summary = *saved_results_->counted_;
    if (summary.saved.empty()) {
        cache_summary->setText(app::tr("No saved results in {directory}", {{"directory", text_of(saved_results_->counted_folder_)}}));
    } else {
        const QString first = saved_date_text(summary.saved.back().saved);
        const QString last = saved_date_text(summary.saved.front().saved);
        const std::vector<NamedValue> values{{"size", saved_size_text(summary.bytes)},
                                             {"first", first},
                                             {"last", last},
                                             {"directory", text_of(saved_results_->counted_folder_)}};
        cache_summary->setText(first == last
                                   ? ntr("{count} saved result, {size}, saved {first}, in {directory}",
                                         "{count} saved results, {size}, saved {first}, in {directory}",
                                         static_cast<int>(summary.saved.size()), values)
                                   : ntr("{count} saved result, {size}, saved {first} to {last}, in {directory}",
                                         "{count} saved results, {size}, saved {first} to {last}, in {directory}",
                                         static_cast<int>(summary.saved.size()), values));
        if (!saved_results_->dates_chosen_) {  // Default date-range pickers to the full saved span until edited
            const QSignalBlocker from_blocker(delete_from);
            const QSignalBlocker to_blocker(delete_to);
            const auto day = [](std::chrono::system_clock::time_point when) {
                return QDateTime::fromMSecsSinceEpoch(
                           std::chrono::duration_cast<std::chrono::milliseconds>(when.time_since_epoch()).count())
                    .date();
            };
            delete_from->setDate(day(summary.saved.back().saved));
            delete_to->setDate(day(summary.saved.front().saved));
        }
    }
    show_delete_preview();
}

void SettingsPanel::on_file_writes_idle() {
    // Wait until the entire write queue (including our deletion) has drained.
    if (!saved_results_->cleared_ || !file_writes_.idle()) {
        return;
    }
    const std::optional<ClearedResults> cleared = *saved_results_->cleared_;
    saved_results_->cleared_.reset();
    if (cleared) {
        // Show deletion outcome inline under Delete... until the next refresh replaces it.
        QStringList said;
        if (cleared->removed > 0 || cleared->failed.empty()) {
            said << ntr("Deleted {count} saved result.", "Deleted {count} saved results.", cleared->removed);
        }
        if (!cleared->failed.empty()) {
            said << not_deleted_text(static_cast<int>(cleared->failed.size()));
        }
        saved_results_->deleted_note_ = said.join(QStringLiteral(" "));
        delete_preview->setText(saved_results_->deleted_note_);
        pulse_delete_preview();
    }  // On write failure, MainWindow reports it via FileWrites::write_failed
    refresh_status();
    emit saved_results_cleared();
}

}  // namespace vml::app

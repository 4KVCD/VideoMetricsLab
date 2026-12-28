#include "saved_results_panel.h"

#include <QAction>
#include <QApplication>
#include <QButtonGroup>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QItemSelection>
#include <QAbstractButton>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLayout>
#include <QPalette>
#include <QSizePolicy>
#include <QLineEdit>
#include <QMenu>
#include <QMouseEvent>
#include <QPixmap>
#include <QPushButton>
#include <QRadioButton>
#include <QScopedValueRollback>
#include <QScrollArea>
#include <QStyle>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <utility>
#include <variant>

#include "i18n.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "relocate_dialog.h"
#include "results_export.h"
#include "saved_audit_dialog.h"
#include "saved_deletion.h"
#include "stay_open_menu.h"
#include "table_widgets.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/cvvdp.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/blocking_calls.h"
#include "vml/results_summary.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/stats.h"

namespace vml::app {

namespace {

enum Column : int { col_test, col_reference, col_saved, col_metrics, col_size, column_count };

// Settings keys corresponding to each Column index.
constexpr const char* column_keys[column_count] = {"test", "reference", "saved", "metrics", "size"};

QString time_text(std::chrono::system_clock::time_point when) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(when.time_since_epoch()).count();
    return QLocale().toString(QDateTime::fromSecsSinceEpoch(seconds), QLocale::ShortFormat);
}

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

QString metric_label(const std::string& key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr ? qt_text(metric->short_label) : qt_text(key);
}

// Table item that sorts numerically by Qt::UserRole instead of display text.
class SortItem : public QTableWidgetItem {
public:
    SortItem(const QString& text, double order) : QTableWidgetItem(text) { setData(Qt::UserRole, order); }
    bool operator<(const QTableWidgetItem& other) const override {
        return data(Qt::UserRole).toDouble() < other.data(Qt::UserRole).toDouble();
    }
};

}  // namespace

SavedResultsPanel::SavedResultsPanel(const Settings& settings, const Dialogs& dialogs, FileWrites& file_writes,
                                     Host& host, QWidget* parent)
    : QWidget(parent),
      settings_(settings),
      dialogs_(dialogs),
      file_writes_(file_writes),
      host_(host),
      reading_(new QFutureWatcher<std::vector<SavedComparison>>(this)) {
    connect(&file_writes_, &FileWrites::became_idle, this, [this] { on_writes_idle(); });
    details_reading_ = new QFutureWatcher<ReadScores>(this);
    connect(details_reading_, &QFutureWatcher<ReadScores>::finished, this, [this] {
        ReadScores read = details_reading_->future().takeResult();
        if (read.complete && read.listing == listing_) {
            details_read_ = std::make_shared<const ReadScores>(std::move(read));
        }
        show_details();  // Refresh if still selected; otherwise starts a new read
    });
    connect(reading_, &QFutureWatcher<std::vector<SavedComparison>>::finished, this,
            [this] { show_list(reading_->future().takeResult()); });
    checking_ = new QFutureWatcher<std::vector<bool>>(this);
    connect(checking_, &QFutureWatcher<std::vector<bool>>::finished, this, [this] { show_references(); });
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { reorder_metrics(); });
    auto* layout = new QVBoxLayout(this);
    auto* note = muted_note(app::tr("Every result VideoMetricsLab has saved. Open them in Metric Graphs, or export "
                                    "their scores, per-frame scores, graphs and weak segments, without adding the "
                                    "videos again."));
    layout->addWidget(note);
    auto* top = new QHBoxLayout;
    folder_label_ = new QLabel;
    top->addWidget(folder_label_, 1);
    filter_ = new QLineEdit;
    filter_->setPlaceholderText(app::tr("Filter by file name"));
    filter_->setAccessibleName(app::tr("Filter by file name"));
    filter_->setClearButtonEnabled(true);
    filter_->setMinimumWidth(theme::scaled(240));
    connect(filter_, &QLineEdit::textChanged, this, [this] { apply_filter(); });
    top->addWidget(filter_);
    auto* refresh_button = new QPushButton(app::tr("Refresh"));
    connect(refresh_button, &QPushButton::clicked, this, [this] { refresh(); });
    top->addWidget(refresh_button);
    // Top-right quick-save button for the selected results.
    save_button_ = new SaveButton(app::tr("Save results"), SaveKind::data);
    save_button_->why_not = [this] { return save_issue(visible_rows().empty()); };
    save_button_->describe = [this] { return save_description(visible_rows()); };
    save_button_->save = [this] {
        load_selected([this](const std::vector<LoadedSavedResult>& results) { host_.save_results(results); });
    };
    save_button_->save_as = [this](QMenu& menu) { add_quick_items(menu, export_selection()); };
    top->addWidget(save_button_);
    layout->addLayout(top);

    table_ = new QTableWidget(0, column_count);
    // Let Tab move focus out of the table while arrow keys navigate cells.
    table_->setTabKeyNavigation(false);
    table_->setAccessibleName(app::tr("Saved results"));
    table_->setHorizontalHeaderLabels(
        {app::tr("Test video"), app::tr("Reference"), app::tr("Saved"), app::tr("Metrics"), app::tr("Size")});
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    make_read_only(table_);
    // All columns are user-resizable with the last visible column stretching; until resized
    // manually, fit_columns() sizes Saved/Metrics/Size to contents and splits the rest.
    QHeaderView* header = table_->horizontalHeader();
    header->setSectionResizeMode(QHeaderView::Interactive);
    header->setStretchLastSection(true);
    widths_.assign(column_count, 0);
    const std::vector<int>& widths = settings.saved_results_column_widths;
    if (widths.size() == static_cast<std::size_t>(column_count) &&
        std::all_of(widths.begin(), widths.end(), [](int width) { return width > 0; })) {
        widths_ = widths;
        own_widths_ = true;
        for (int column = 0; column < column_count; ++column) {
            header->resizeSection(column, widths_[static_cast<std::size_t>(column)]);
        }
    }
    const std::vector<std::string>& hidden = settings.saved_results_hidden_columns;
    for (int column = col_reference; column < column_count; ++column) {
        table_->setColumnHidden(column, std::find(hidden.begin(), hidden.end(), column_keys[column]) != hidden.end());
    }
    quick_clicks_count(header);
    header->viewport()->installEventFilter(this);
    table_->viewport()->installEventFilter(this);
    connect(header, &QHeaderView::sectionResized, this,
            [this] { resized_by_hand_ = resized_by_hand_ || (header_pressed_ && !fitting_); });
    header->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(header, &QWidget::customContextMenuRequested, this, [this, header](const QPoint& position) {
        auto* menu = new StayOpenMenu(this);
        menu->setAttribute(Qt::WA_DeleteOnClose);
        fill_column_menu(*menu);
        menu->popup(header->viewport()->mapToGlobal(position));
    });
    table_->setMinimumHeight(theme::scaled(200));
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { selection_changed(); });
    connect(table_, &QTableWidget::cellDoubleClicked, this, [this] { emit open_requested(selected_results()); });
    table_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(table_, &QWidget::customContextMenuRequested, this, [this](const QPoint& position) {
        QMenu menu(this);
        fill_context_menu(menu);
        if (!menu.isEmpty()) {
            menu.exec(table_->viewport()->mapToGlobal(position));
        }
    });

    // Left-hand Saved Scores column: grid of score cards (tiles_a_row per row) inside a
    // scroll area, with an info button (ⓘ) that opens the full SavedScoresPanel popup.
    details_ = new QGroupBox(app::tr("Saved scores"));
    details_->setObjectName(QStringLiteral("savedScoresColumn"));
    details_->setFixedWidth(scores_column_width());
    auto* details_layout = new QVBoxLayout(details_);
    auto* details_head = new QHBoxLayout;
    details_name_ = new ElidedLabel;
    theme::style(details_name_, "color: {muted};");
    details_head->addWidget(details_name_, 1);
    details_button_ = new QToolButton;
    details_button_->setObjectName(QStringLiteral("savedScoresDetailsButton"));
    details_button_->setAutoRaise(true);
    details_button_->setToolTip(app::tr("Shows all saved scores for this result, including statistics, save date, and "
                                        "engine details."));
    details_button_->setAccessibleName(app::tr("Details"));
    draw_details_icon();
    PopupPanel::open_on_press(details_button_, [this] { open_details(); });
    details_head->addWidget(details_button_);
    details_layout->addLayout(details_head);
    auto* scroll = new QScrollArea;
    details_scroll_ = scroll;
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto* grid_holder = new QWidget;
    // Top-align the card grid so extra vertical space stays below the cards.
    auto* holder_layout = new QVBoxLayout(grid_holder);
    holder_layout->setContentsMargins(0, 0, 0, 0);
    details_grid_ = new QGridLayout;
    holder_layout->addLayout(details_grid_);
    holder_layout->addStretch(1);
    details_grid_->setContentsMargins(0, 0, 0, 0);
    scroll->setWidget(grid_holder);
    scroll->viewport()->setAutoFillBackground(false);  // Inherit group box background
    grid_holder->setAutoFillBackground(false);
    details_layout->addWidget(scroll, 1);
    auto* middle = new QHBoxLayout;
    middle->addWidget(details_);
    middle->addWidget(table_, 1);
    layout->addLayout(middle, 1);

    auto* buttons = new QHBoxLayout;
    open_button_ = new QPushButton(app::tr("Open in Metric Graphs"));
    theme::set_role(open_button_, "primary");  // Primary tab action in VML Modern theme
    connect(open_button_, &QPushButton::clicked, this, [this] { emit open_requested(selected_results()); });
    buttons->addWidget(open_button_);
    relocate_button_ = new QPushButton(app::tr("Relocate files..."));
    relocate_button_->setObjectName(QStringLiteral("savedRelocateButton"));
    relocate_button_->setToolTip(app::tr("Updates saved file paths when videos move to a new folder or network share, "
                                         "verifying each file before rewriting."));
    connect(relocate_button_, &QPushButton::clicked, this, [this] { relocate_files(); });
    buttons->addWidget(relocate_button_);
    reports_button_ = new QPushButton(app::tr("Reports..."));
    reports_button_->setObjectName("savedReports");
    reports_button_->setToolTip(app::tr("Opens the Health Report and Report Card for all saved results (missing or "
                                        "stale files, older formats, duplicates, scores, and missing metrics)."));
    connect(reports_button_, &QPushButton::clicked, this, [this] { open_reports(); });
    buttons->addWidget(reports_button_);
    buttons->addStretch(1);
    delete_note_ = new QLabel;
    delete_note_->setObjectName("savedDeleteNote");
    delete_note_->setTextFormat(Qt::PlainText);
    delete_note_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    delete_note_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // Prevent long error text from widening the tab
    // Use theme template so light/dark switches recolor the error note while visible.
    theme::style(delete_note_, "color: {failed}; font-weight: 600;");
    buttons->addWidget(delete_note_, 1);
    buttons->addSpacing(8);
    delete_button_ = new QPushButton(app::tr("Delete..."));
    theme::set_role(delete_button_, "danger");
    connect(delete_button_, &QPushButton::clicked, this, [this] { delete_selected(); });
    buttons->addWidget(delete_button_);
    layout->addLayout(buttons);
    // Explicit tab order: top bar -> table -> Saved Scores column -> bottom action buttons.
    const std::vector<QWidget*> order{filter_,         refresh_button, save_button_, table_,
                                      details_button_, scroll,         open_button_, relocate_button_, reports_button_,
                                      delete_button_};
    for (std::size_t i = 1; i < order.size(); ++i) {
        QWidget::setTabOrder(order[i - 1], order[i]);
    }

    selection_changed();
}

SavedResultsPanel::~SavedResultsPanel() {
    listing_cancel_.cancel();
    reading_->waitForFinished();
    checking_cancel_.cancel();
    checking_->waitForFinished();
    details_cancel_.cancel();
    details_reading_->waitForFinished();
}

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

std::filesystem::path SavedResultsPanel::base() const { return cache_folder_of(settings_); }

void SavedResultsPanel::refresh() {
    folder_label_->setText(app::tr("Reading {directory}...", {{"directory", text_of(base())}}));
    // Cancel any in-flight listing before starting the replacement scan.
    listing_cancel_.cancel();
    listing_cancel_ = CancelToken();
    reading_->setFuture(QtConcurrent::run([folder = base(), cancel = listing_cancel_] {
        return list_saved_comparisons(folder, [&cancel] { return cancel.cancelled(); }, ReferenceCheck::later);
    }));
}

void SavedResultsPanel::check_references() {
    checking_cancel_.cancel();  // Cancel any reference check from the previous listing
    checking_cancel_ = CancelToken();
    checking_listing_ = listing_;
    checking_->setFuture(QtConcurrent::run([list = list_, cancel = checking_cancel_] {
        return references_found(list, [&cancel] { return cancel.cancelled(); });
    }));
}

void SavedResultsPanel::show_references() {
    // Consume the future result once (delete_selected() may call show_references() early
    // before the queued finished signal arrives).
    const QFuture<std::vector<bool>> future = checking_->future();
    if (checking_listing_ != listing_ || !future.isValid() || !future.isFinished() || future.resultCount() == 0) {
        return;
    }
    const std::vector<bool> found = future.result();
    checking_->setFuture(QFuture<std::vector<bool>>());
    if (found.size() != list_.size()) {
        return;  // Cancelled before completion
    }
    for (std::size_t i = 0; i < list_.size(); ++i) {
        list_[i].reference_found = found[i];
        list_[i].reference_checked = true;
    }
    {
        const QSignalBlocker blocker(table_);
        const bool sorting = table_->isSortingEnabled();
        table_->setSortingEnabled(false);  // Disable sorting while mutating cells so rows don't jump mid-loop
        for (int row = 0; row < table_->rowCount(); ++row) {
            const QTableWidgetItem* test = table_->item(row, col_test);
            QTableWidgetItem* reference = table_->item(row, col_reference);
            const int place = test ? test->data(Qt::UserRole).toInt() : -1;
            if (reference && place >= 0 && place < static_cast<int>(list_.size())) {
                show_reference(reference, list_[static_cast<std::size_t>(place)]);
            }
        }
        table_->setSortingEnabled(sorting);
    }
    fit_columns();
    emit references_checked();
}

void SavedResultsPanel::show_reference(QTableWidgetItem* item, const SavedComparison& saved) const {
    QFont font = item->font();
    font.setItalic(!saved.reference_found);
    item->setFont(font);
    if (saved.reference_found) {
        item->setText(name_of(saved.source));
        item->setToolTip(text_of(saved.source));
        return;
    }
    // Flag missing references visibly since these scores cannot be recomputed without them.
    item->setText(app::tr("{name} (not found)", {{"name", name_of(saved.source)}}));
    item->setToolTip(app::tr("{path}\n\nNot found there: without it, these scores could not be "
                             "calculated again.",
                             {{"path", text_of(saved.source)}}));
}

// Formats the Metrics column in the user's current metric display order.
QString SavedResultsPanel::metrics_text(const SavedComparison& saved) {
    QStringList metrics;
    for (const std::string& key : in_order_shown(saved.keys())) {
        metrics.append(metric_label(key));
    }
    return metrics.join(", ");
}

// Refreshes the Metrics column and score cards after the user reorders metrics.
void SavedResultsPanel::reorder_metrics() {
    const QSignalBlocker blocker(table_);
    const bool sorting = table_->isSortingEnabled();
    table_->setSortingEnabled(false);  // a row sorted elsewhere as its text changed would be passed over
    for (int row = 0; row < table_->rowCount(); ++row) {
        QTableWidgetItem* test = table_->item(row, col_test);
        QTableWidgetItem* metrics = table_->item(row, col_metrics);
        if (test != nullptr && metrics != nullptr) {
            metrics->setText(metrics_text(list_.at(test->data(Qt::UserRole).toUInt())));
        }
    }
    table_->setSortingEnabled(sorting);
    show_details();
}

void SavedResultsPanel::show_list(std::vector<SavedComparison> list) {
    list_ = std::move(list);
    details_read_.reset();  // Invalidate cached score reads since files may have changed
    emit listed();
    ++listing_;
    details_cancel_.cancel();
    folder_label_->setText(ntr("{count} saved result in {directory}", "{count} saved results in {directory}",
                               static_cast<long long>(list_.size()), {{"directory", text_of(base())}}));
    const QSignalBlocker blocker(table_);
    table_->setSortingEnabled(false);
    table_->clearContents();
    table_->setRowCount(static_cast<int>(list_.size()));
    for (int row = 0; row < static_cast<int>(list_.size()); ++row) {
        const SavedComparison& saved = list_[static_cast<std::size_t>(row)];
        auto* test = new QTableWidgetItem(qt_text(saved.label));
        test->setToolTip(text_of(saved.distorted));
        test->setData(Qt::UserRole, row);  // Stable index into list_ across table sorts
        table_->setItem(row, col_test, test);
        auto* reference = new QTableWidgetItem();
        show_reference(reference, saved);
        table_->setItem(row, col_reference, reference);
        table_->setItem(row, col_saved,
                        new SortItem(time_text(saved.saved),
                                     static_cast<double>(saved.saved.time_since_epoch().count())));
        table_->setItem(row, col_metrics, new QTableWidgetItem(metrics_text(saved)));
        table_->setItem(row, col_size, new SortItem(saved_size_text(saved.bytes), static_cast<double>(saved.bytes)));
    }
    table_->setSortingEnabled(true);
    fit_columns();
    apply_filter();
    selection_changed();
    // Check reference file existence asynchronously after populating the table so slow shares don't block display.
    check_references();
}

bool SavedResultsPanel::eventFilter(QObject* watched, QEvent* event) {
    if (watched == table_->horizontalHeader()->viewport()) {
        // Commit user-resized column widths on mouse release rather than on every drag step.
        // Track left-button presses only so right-click context menus do not trigger a save.
        if ((event->type() == QEvent::MouseButtonPress || event->type() == QEvent::MouseButtonDblClick) &&
            static_cast<QMouseEvent*>(event)->button() == Qt::LeftButton) {
            header_pressed_ = true;
        } else if (event->type() == QEvent::MouseButtonRelease) {
            header_pressed_ = false;
            if (std::exchange(resized_by_hand_, false)) {
                own_widths_ = true;
                keep_widths();
                emit columns_changed();
            }
        }
    } else if (watched == table_->viewport() && event->type() == QEvent::Resize) {
        fit_columns();
    }
    return QWidget::eventFilter(watched, event);
}

void SavedResultsPanel::fit_columns() {
    if (own_widths_ || fitting_) {
        return;
    }
    const QScopedValueRollback<bool> fitting(fitting_, true);
    QHeaderView* header = table_->horizontalHeader();
    const QAbstractItemView* view = table_;  // Cast to access public QAbstractItemView::sizeHintForColumn
    int used = 0;
    for (const int column : {int(col_saved), int(col_metrics), int(col_size)}) {
        if (!table_->isColumnHidden(column)) {
            const int width = std::max(header->sectionSizeHint(column), view->sizeHintForColumn(column));
            header->resizeSection(column, width);
            used += width;
        }
    }
    const int names = table_->isColumnHidden(col_reference) ? 1 : 2;
    const int width = std::max((table_->viewport()->width() - used) / names, header->sectionSizeHint(col_reference));
    header->resizeSection(col_test, width);
    header->resizeSection(col_reference, width);
}

void SavedResultsPanel::keep_widths() {
    const QHeaderView* header = table_->horizontalHeader();
    for (int column = 0; column < column_count; ++column) {
        int& width = widths_[static_cast<std::size_t>(column)];
        if (!table_->isColumnHidden(column)) {
            width = header->sectionSize(column);
        } else if (width <= 0) {
            // Fallback width for columns that were hidden before manual resizing.
            width = std::max(header->sectionSizeHint(column), header->defaultSectionSize());
        }
    }
}

std::vector<int> SavedResultsPanel::column_widths() const {
    return own_widths_ ? widths_ : std::vector<int>{};
}

std::vector<std::string> SavedResultsPanel::hidden_columns() const {
    std::vector<std::string> hidden;
    for (int column = col_reference; column < column_count; ++column) {
        if (table_->isColumnHidden(column)) {
            hidden.emplace_back(column_keys[column]);
        }
    }
    return hidden;
}

void SavedResultsPanel::show_column(int column, bool shown) {
    if (column == col_test || table_->isColumnHidden(column) != shown) {
        return;
    }
    if (own_widths_) {
        keep_widths();  // Remember current width before hiding so re-showing restores it
    }
    table_->setColumnHidden(column, !shown);
    if (shown && own_widths_) {
        table_->horizontalHeader()->resizeSection(column, widths_[static_cast<std::size_t>(column)]);
    }
    fit_columns();
    emit columns_changed();
}

void SavedResultsPanel::fill_column_menu(QMenu& menu) {
    menu.setToolTipsVisible(true);
    for (int column = 0; column < column_count; ++column) {
        QAction* action = menu.addAction(table_->horizontalHeaderItem(column)->text());
        action->setCheckable(true);
        action->setChecked(!table_->isColumnHidden(column));
        if (column == col_test) {
            // Test video column is mandatory so rows remain identifiable.
            action->setEnabled(false);
            action->setToolTip(app::tr("The test video's column is always shown."));
            continue;
        }
        connect(action, &QAction::toggled, this, [this, column](bool checked) { show_column(column, checked); });
    }
    menu.addSeparator();
    QAction* reset = menu.addAction(app::tr("Reset column widths"));
    reset->setToolTip(app::tr("Resets column widths to automatically fit the window."));
    reset->setEnabled(own_widths_);
    connect(reset, &QAction::triggered, this, [this] {
        own_widths_ = false;
        widths_.assign(column_count, 0);
        fit_columns();
        emit columns_changed();
    });
}

void SavedResultsPanel::apply_filter() {
    const SavedFilter filter(filter_->text().toStdString());
    for (int row = 0; row < table_->rowCount(); ++row) {
        // Match against SavedComparison metadata directly rather than cell tooltips
        // (missing-reference tooltips contain extra explanatory text).
        const int place = table_->item(row, col_test)->data(Qt::UserRole).toInt();
        table_->setRowHidden(row, !filter.matches(list_[static_cast<std::size_t>(place)]));
    }
    // Deselect newly hidden rows so selection, details, and action buttons reflect only visible rows.
    QItemSelection hidden;
    for (const QModelIndex& index : table_->selectionModel()->selectedRows()) {
        if (table_->isRowHidden(index.row())) {
            hidden.select(index, index.siblingAtColumn(table_->columnCount() - 1));
        }
    }
    if (!hidden.isEmpty()) {
        table_->selectionModel()->select(hidden, QItemSelectionModel::Deselect | QItemSelectionModel::Rows);
    }
}

QModelIndexList SavedResultsPanel::visible_rows() const {
    auto rows = table_->selectionModel()->selectedRows(col_test);
    rows.removeIf([this](const QModelIndex& index) { return table_->isRowHidden(index.row()); });
    return rows;
}

const SavedComparison& SavedResultsPanel::comparison(const QModelIndex& row) const {
    return list_[row.data(Qt::UserRole).toUInt()];
}

QModelIndexList SavedResultsPanel::ordered_rows() const {
    auto rows = visible_rows();
    std::ranges::sort(rows, {}, &QModelIndex::row);
    return rows;
}

void SavedResultsPanel::selection_changed() {
    const auto rows = visible_rows();
    const auto listing = listing_;
    show_details(rows);
    if (listing == listing_) update_buttons(rows);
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
        for (const SavedScoreFile& file : saved.scores) {
            if (cancel.cancelled()) {
                return read;  // Incomplete read is discarded by finished handler
            }
            const auto [entry, added] = read.scores.try_emplace(file.file);
            if (!added) continue;  // A Y plane can share the plain metric's file.
            entry->second = read_saved_score(file.file);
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

void SavedResultsPanel::pick_score(const std::string& key, const std::filesystem::path& file) {
    const auto rows = visible_rows();
    if (rows.size() != 1) {
        return;
    }
    picked_[comparison(rows.front()).folder][key] = file;
    show_details(rows);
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
                            if (on) {
                                // Defer rebuild until after this signal returns because show_details() destroys the radio button.
                                picked_[folder][key] = path;
                                QMetaObject::invokeMethod(this, [this] { show_details(); }, Qt::QueuedConnection);
                            }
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
        const auto score_of = [&](const std::filesystem::path& file) -> const SavedScore* {
            const auto found = shown.find(file);
            if (found == shown.end()) return read_once(reads, file);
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
            if (found == shown.end()) return take_read(reads, file);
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

std::vector<QString> SavedResultsPanel::selected_labels() const {
    std::vector<QString> labels;
    for (const QModelIndex& row : ordered_rows()) {
        labels.push_back(qt_text(comparison(row).label));
    }
    return labels;
}

std::vector<std::pair<QString, QString>> SavedResultsPanel::segment_rule_choices() const {
    std::vector<std::pair<QString, QString>> choices;
    const auto [profiles, active] = selected_segment_profiles(settings_);
    const auto& in_use = profiles[active];
    choices.emplace_back(QStringLiteral("in-use"),
                         app::tr("Profile in use ({name})",
                                 {{"name", in_use.name.empty() ? app::tr("Default") : qt_text(in_use.name)}}));
    for (const auto& profile : profiles) {
        choices.emplace_back(QStringLiteral("profile:") + qt_text(profile.name),
                             app::tr("Profile: {name}",
                                     {{"name", profile.name.empty() ? app::tr("Default") : qt_text(profile.name)}}));
    }
    for (const SegmentPreset& preset : segment_presets()) {
        choices.emplace_back(QStringLiteral("preset:") + qt_text(std::string(preset.key)),
                             app::tr("Preset: {name}", {{"name", app::tr(preset.name)}}));
    }
    return choices;
}

void SavedResultsPanel::pick_segment_rules(const QString& choice) {
    rules_choice_ = choice;
}

SegmentRules SavedResultsPanel::segment_rules() const {
    // Resolve the selected preset/profile, falling back to the active profile if deleted.
    const std::string choice = rules_choice_.toStdString();
    if (choice.starts_with("preset:")) {
        if (const SegmentPreset* preset = segment_preset(choice.substr(7))) {
            return preset->rules;
        }
    } else if (choice.starts_with("profile:")) {
        auto profiles = segment_profiles(settings_);
        auto index = segment_profile_index(profiles, choice.substr(8));
        if (!index) index = segment_profile_index(profiles, settings_.weak_segment_profile);
        return std::move(profiles[index.value_or(0)].rules);
    }
    return segment_profile_in_use(settings_).rules;
}

namespace {

// Normalizes a path lexically (and case-folds on Windows) without touching the disk,
// so locked_by_run() stays fast even for large selections on network shares.
QString run_key(const std::filesystem::path& path) {
    QString text = text_of(path.lexically_normal().make_preferred());
#ifdef _WIN32
    text = text.toCaseFolded();
#endif
    return text;
}

// Composite key for a (reference, test) pair used by run_pairs_.
QString pair_key(const std::filesystem::path& reference, const std::filesystem::path& test) {
    return run_key(reference) + QLatin1Char('\n') + run_key(test);
}

}  // namespace

void SavedResultsPanel::set_run_active(
    bool active, const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& pairs) {
    run_active_ = active;
    run_pairs_.clear();
    run_folders_.clear();
    run_folders_known_ = false;
    if (active) {
        for (const auto& [reference, test] : pairs) {
            run_pairs_.insert(pair_key(reference, test));
        }
    }
    update_buttons();
}

void SavedResultsPanel::add_run_folders(const std::vector<std::filesystem::path>& folders, bool all) {
    if (!run_active_) {
        return;  // Ignore late notification arriving after the run ended
    }
    for (const std::filesystem::path& folder : folders) {
        run_folders_.insert(run_key(folder));
    }
    run_folders_known_ = run_folders_known_ || all;
    update_buttons();
}

void SavedResultsPanel::open_reports() {
    if (reports_) {
        reports_->raise();
        reports_->activateWindow();
        return;
    }
    // Pass a snapshot of the current listing; the audit dialog only reads files.
    reports_ = new SavedAuditDialog(window(), list_, settings_, segment_rules(), dialogs_, host_.quick_saves(),
                                    [this](const ExportOutcome& outcome) { host_.report_export(outcome); });
    reports_->setAttribute(Qt::WA_DeleteOnClose);
    reports_->show();
}

bool SavedResultsPanel::locked_by_run(const SavedComparison& saved) const {
    return folder_locked_by_run(saved.folder) ||
           (run_active_ && run_pairs_.contains(pair_key(saved.source, saved.distorted)));
}

bool SavedResultsPanel::folder_locked_by_run(const std::filesystem::path& folder) const {
    return run_active_ && (!run_folders_known_ || run_folders_.contains(run_key(folder)));
}

void SavedResultsPanel::relocate_files() {
    // Suggest parent folders of missing references, ordered by most affected results first.
    std::map<QString, int> missing;
    for (const SavedComparison& saved : list_) {
        if (saved.reference_checked && !saved.reference_found && !saved.source.empty()) {
            ++missing[text_of(saved.source.parent_path())];
        }
    }
    std::vector<std::pair<QString, int>> folders(missing.begin(), missing.end());
    std::stable_sort(folders.begin(), folders.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    QStringList suggested;
    for (const auto& [folder, count] : folders) {
        suggested << folder;
    }
    RelocateDialog dialog(this, base(), suggested,
                          [this](const std::filesystem::path& folder) {
                              if (!run_active_) {
                                  return false;  // Skip list scan when no run is active
                              }
                              // Fall back to folder-only lock check if the run created a folder after the last refresh.
                              const auto found = std::find_if(list_.begin(), list_.end(), [&folder](const auto& saved) {
                                  return saved.folder == folder;
                              });
                              return found != list_.end() ? locked_by_run(*found) : folder_locked_by_run(folder);
                          },
                          dialogs_.choose_folder);
    dialog.exec();
    if (dialog.rewritten() > 0) {
        refresh();
    }
}

QString SavedResultsPanel::save_issue(bool empty) const {
    if (empty) return app::tr("Select the results to save.");
    return host_.quick_formats().empty() ? no_format_text() : QString();
}

QString SavedResultsPanel::save_description(const QModelIndexList& rows) const {
    const QString what = rows.size() == 1
                             ? app::tr("the selected result ({name})",
                                       {{"name", text_of(comparison(rows.front()).distorted.filename())}})
                             : app::tr("the selected results ({count})",
                                       {{"count", static_cast<long long>(rows.size())}});
    return quick_save_tooltip(what, host_.quick_formats());
}

void SavedResultsPanel::update_buttons(const QModelIndexList& rows) {
    const bool locked = run_active_ && std::any_of(rows.begin(), rows.end(), [this](const QModelIndex& row) {
        return locked_by_run(comparison(row));
    });
    const QString issue = save_issue(rows.empty());
    const QString tip = issue.isEmpty() ? save_description(rows) : issue;
    open_button_->setEnabled(!rows.empty());
    save_button_->setEnabled(issue.isEmpty());
    save_button_->set_description(tip);
    delete_button_->setEnabled(!rows.empty() && !locked && !deleting_);
    delete_button_->setToolTip(locked ? app::tr("Locked while metrics are calculated: the run saves its "
                                                "scores there.")
                                      : QString());
}

void SavedResultsPanel::add_quick_grabs(QMenu& menu, bool enabled, const std::function<void(Export)>& chosen,
                                        const std::map<Export, QString>& refused) {
    menu.setToolTipsVisible(true);
    const auto add = [&menu, enabled, &chosen, &refused](const QString& text, Export kind) {
        QAction* action = menu.addAction(text);
        const auto why = refused.find(kind);
        action->setEnabled(enabled && why == refused.end());
        if (enabled && why != refused.end()) {
            action->setToolTip(why->second);
        }
        QObject::connect(action, &QAction::triggered, &menu, [chosen, kind] { chosen(kind); });
        return action;
    };
    add(app::tr("Results as JSON..."), Export::results_json);
    add(app::tr("Results as CSV..."), Export::results_csv);
    add(app::tr("Per-frame scores as JSON..."), Export::frames_json);
    add(app::tr("Per-frame scores as CSV..."), Export::frames_csv);
    add(app::tr("Score summary as JSON..."), Export::score_summary_json);
    add(app::tr("Score summary as CSV..."), Export::score_summary_csv);
    QAction* graphs = add(app::tr("Graphs as ZIP..."), Export::graphs);
    if (!enabled || !refused.contains(Export::graphs)) {  // Show contents tooltip when not refused
        graphs->setToolTip(app::tr("Exports PNG graphs for every metric per video, combined graphs when multiple "
                                   "videos share a reference, and bitrate graphs if the video files are still present."));
    }
    add(app::tr("Weak segments as JSON or CSV..."), Export::segments);
    menu.addSeparator();
    add(app::tr("Run file (.metrics.json)..."), Export::run_file);
}

void SavedResultsPanel::add_quick_items(QMenu& menu, ExportSelection selection) {
    // Add quick-grab items, disabling multi-reference-incompatible exports with an explanation.
    std::map<Export, QString> refused;
    if (selection.mixed) {
        refused[Export::graphs] = one_reference_text();
        refused[Export::segments] = one_reference_text();
    }
    add_quick_grabs(menu, selection.count != 0,
                    [this](Export kind) { export_selected(kind); }, refused);
}

void SavedResultsPanel::export_selected(Export kind) {
    load_selected(
        [this, kind](const std::vector<LoadedSavedResult>& results) { emit export_requested(kind, results); });
}

QString SavedResultsPanel::segment_rule_choice() const {
    for (const auto& [choice, text] : segment_rule_choices()) {
        if (choice == rules_choice_) {
            return choice;
        }
    }
    return QStringLiteral("in-use");  // Fall back if the previously chosen profile was deleted
}

void SavedResultsPanel::add_export_items(QMenu& menu, ExportSelection selection) {
    if (!selection.count) {
        return;
    }
    const std::vector<std::string> items = exported_items(settings_);
    const ExportScope scope = selection.count == 1 ? ExportScope::this_video : ExportScope::selected_videos;
    QAction* contents = menu.addAction(export_action_text(scope, items));
    const bool needs_one_reference = std::find(items.begin(), items.end(), "graphs") != items.end() ||
                                     std::find(items.begin(), items.end(), "weak_segments") != items.end();
    const bool refused = needs_one_reference && selection.mixed;
    contents->setEnabled(!export_contents(items).isEmpty() && !refused);
    if (refused) {
        menu.setToolTipsVisible(true);
        contents->setToolTip(one_reference_text());
    }
    connect(contents, &QAction::triggered, this, [this] { export_selected(Export::contents); });
    menu.addSeparator();
    add_quick_items(menu, selection);
}

SavedResultsPanel::ExportSelection SavedResultsPanel::export_selection() const {
    const auto rows = visible_rows();
    if (rows.size() < 2) return {rows.size(), false};
    const auto& source = comparison(rows.front()).source;
    const bool mixed = std::any_of(rows.begin() + 1, rows.end(), [this, &source](const QModelIndex& row) {
        return !same_path(comparison(row).source, source);
    });
    return {rows.size(), mixed};
}

void SavedResultsPanel::fill_context_menu(QMenu& menu) {
    // Mirror the main actions in context: Open in Metric Graphs, Export items, and Delete.
    const auto selection = export_selection();
    if (!selection.count) {
        return;
    }
    connect(menu.addAction(app::tr("Open in Metric Graphs")), &QAction::triggered, this,
            [this] { emit open_requested(selected_results()); });
    menu.addSeparator();
    add_export_items(menu, selection);
    menu.addSeparator();
    QAction* remove = menu.addAction(app::tr("Delete..."));
    remove->setEnabled(delete_button_->isEnabled());
    remove->setToolTip(delete_button_->toolTip());
    menu.setToolTipsVisible(true);
    connect(remove, &QAction::triggered, this, [this] { delete_selected(); });
}

void SavedResultsPanel::delete_selected() {
    // Copy selected entries because the confirmation dialog runs a nested event loop
    // during which a background refresh may replace list_.
    std::vector<SavedComparison> chosen;
    for (const QModelIndex& row : ordered_rows()) {
        chosen.push_back(comparison(row));
    }
    // Re-check lock status after the modal dialog in case a run started while it was open.
    const auto locked = [this, &chosen] {
        return deleting_ || std::any_of(chosen.begin(), chosen.end(),
                                        [this](const SavedComparison& saved) { return locked_by_run(saved); });
    };
    if (chosen.empty() || locked()) {
        return;
    }
    // Wait for any in-flight reference existence check so the confirmation accurately
    // reports how many selected results cannot be rescored.
    if (checking_->isRunning()) {
        QApplication::setOverrideCursor(Qt::WaitCursor);
        platform::blocking_call("saved list's reference check");
        checking_->waitForFinished();
        QApplication::restoreOverrideCursor();
    }
    show_references();
    // Index by folder to avoid O(N*M) lookup when thousands of rows are selected.
    std::map<std::filesystem::path, bool> found;
    for (const SavedComparison& listed : list_) {
        found.emplace(listed.folder, listed.reference_found);
    }
    for (SavedComparison& saved : chosen) {
        if (const auto same = found.find(saved.folder); same != found.end()) {
            saved.reference_found = same->second;
        }
    }
    // Show the shared danger confirmation dialog (saved_deletion.h).
    if (dialogs_.message(saved_deletion_message(saved_deletion(chosen, base()))).button != 0 || locked()) {
        return;
    }
    // Run deletion on FileWrites so it executes after any queued score writes (otherwise
    // a late write could recreate a deleted folder without context.json).
    deleting_ = std::make_shared<ClearedResults>();
    delete_note_->clear();
    update_buttons();
    file_writes_.submit(app::tr("delete saved results"),
                        [folder = base(), chosen = std::move(chosen), deleting = deleting_] {
                            *deleting = delete_and_count(folder, chosen);
                        });
}

void SavedResultsPanel::on_writes_idle() {
    // Wait until the entire write queue (including our delete) has drained.
    if (!deleting_ || !file_writes_.idle()) {
        return;
    }
    const int failed = static_cast<int>(deleting_->failed.size());
    deleting_.reset();
    update_buttons();
    if (failed > 0) {
        // Display partial-failure count inline next to Delete until the next Delete attempt.
        delete_note_->setText(QString::fromUtf8("\xE2\x9C\x95 ") + not_deleted_text(failed));
    }
    emit deleted();
    refresh();
}

}  // namespace vml::app

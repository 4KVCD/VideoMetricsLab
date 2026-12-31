#include "saved_results_panel.h"
#include "saved_results_parts.h"

#include <QAction>
#include <QEvent>
#include <QFontMetrics>
#include <QFutureWatcher>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QItemSelection>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMouseEvent>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QScrollArea>
#include <QSizePolicy>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <utility>

#include "i18n.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "saved_deletion.h"
#include "stay_open_menu.h"
#include "table_widgets.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/metrics.h"
#include "vml/results_summary.h"

namespace vml::app {

namespace {

using saved_results_parts::metric_label;
using saved_results_parts::time_text;

enum Column : int { col_test, col_reference, col_saved, col_metrics, col_size, column_count };

// Settings keys corresponding to each Column index.
constexpr const char* column_keys[column_count] = {"test", "reference", "saved", "metrics", "size"};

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

}  // namespace vml::app

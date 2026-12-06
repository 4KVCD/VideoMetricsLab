#include "widgets.h"

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QHelpEvent>
#include <QToolTip>
#include <QWheelEvent>
#include <QWidgetAction>
#include <QTextDocument>
#include <QApplication>
#include <QComboBox>
#include <QContextMenuEvent>
#include <QCursor>
#include <QCoreApplication>
#include <QDragEnterEvent>
#include <QDragLeaveEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QFileInfo>
#include <QFocusEvent>
#include <QFrame>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QItemSelectionModel>
#include <QKeyEvent>
#include <QMenu>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPointer>
#include <QAccessibleWidget>
#include <QPainterPath>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QStyleOptionSlider>
#include <QResizeEvent>
#include <QScrollBar>
#include <QShowEvent>
#include <QSizePolicy>
#include <QStyle>
#include <QStandardItemModel>
#include <QStyleOption>
#include <QStyleOptionButton>
#include <QStyleOptionHeader>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>
#include <QTableView>
#include <QUrl>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "app_dialog.h"
#include "i18n.h"
#include "theme.h"

namespace vml::app {

namespace {

constexpr int indicator_margin = 4;
// The fill column's narrowest, in characters: with many columns shown the
// table scrolls sideways rather than squeeze it further (a file name of 24
// characters stays readable).
constexpr int min_fill_characters = 24;

}  // namespace

QString two_line_heading(const QString& text, const QFontMetrics& metrics) {
    QString best = text;
    int best_width = metrics.horizontalAdvance(text);
    for (qsizetype space = text.indexOf(QLatin1Char(' ')); space >= 0;
         space = text.indexOf(QLatin1Char(' '), space + 1)) {
        const QString first = text.left(space);
        const QString second = text.mid(space + 1);
        const int wider = std::max(metrics.horizontalAdvance(first), metrics.horizontalAdvance(second));
        if (wider < best_width) {
            best_width = wider;
            best = first + QLatin1Char('\n') + second;
        }
    }
    return best;
}

// ----------------------------------------------------------- CheckableHeaderView

CheckableHeaderView::CheckableHeaderView(const QMap<int, bool>& checkable, QWidget* parent)
    : QHeaderView(Qt::Horizontal, parent), checked_(checkable) {
    setSectionsClickable(true);
}

bool CheckableHeaderView::is_checked(int section) const { return checked_.value(section, false); }

void CheckableHeaderView::set_checked(int section, bool value) {
    if (checked_.contains(section) && checked_.value(section) != value) {
        checked_[section] = value;
        updateSection(section);
    }
}

QRect CheckableHeaderView::indicator_rect(const QRect& rect) const {
    const int size = style()->pixelMetric(QStyle::PM_IndicatorWidth, nullptr, this);
    return {rect.x() + indicator_margin, rect.y() + (rect.height() - size) / 2, size, size};
}

void CheckableHeaderView::paintSection(QPainter* painter, const QRect& rect, int logical_index) const {
    painter->save();
    QHeaderView::paintSection(painter, rect, logical_index);
    painter->restore();
    if (!checked_.contains(logical_index)) {
        return;
    }
    QStyleOptionButton option;
    option.rect = indicator_rect(rect);
    option.state = QStyle::State_Enabled | (checked_.value(logical_index) ? QStyle::State_On : QStyle::State_Off);
    style()->drawPrimitive(QStyle::PE_IndicatorCheckBox, &option, painter, this);
}

QSize CheckableHeaderView::sectionSizeFromContents(int logical_index) const {
    QSize size = QHeaderView::sectionSizeFromContents(logical_index);
    if (checked_.contains(logical_index)) {
        // Qt's size hint knows only the centred text, not the checkbox painted
        // over its left edge: room on both sides, so that at its default width
        // the label cannot overlap the checkbox.
        const int indicator = style()->pixelMetric(QStyle::PM_IndicatorWidth, nullptr, this);
        size.setWidth(size.width() + 2 * (indicator + indicator_margin));
    }
    return size;
}

QRect CheckableHeaderView::section_indicator_rect(int section) const {
    return indicator_rect(QRect(sectionViewportPosition(section), 0, sectionSize(section), height()));
}

bool CheckableHeaderView::toggle_at(const QPoint& position) {
    const int index = logicalIndexAt(position);
    if (!checked_.contains(index) || !section_indicator_rect(index).contains(position)) {
        return false;
    }
    checked_[index] = !checked_.value(index);
    updateSection(index);
    emit sectionToggled(index, checked_.value(index));
    return true;
}

void CheckableHeaderView::mousePressEvent(QMouseEvent* event) {
    if (toggle_at(event->position().toPoint())) {
        return;
    }
    // Anywhere else in the section is an ordinary header click: dragging the
    // edge to resize the column, or sorting. A click anywhere in the section
    // must not toggle: every near miss of the checkbox would quietly change
    // what the next run calculates.
    QHeaderView::mousePressEvent(event);
}

void CheckableHeaderView::mouseDoubleClickEvent(QMouseEvent* event) {
    // Windows sends a quick second click as a double-click with no second
    // press: on a checkbox it toggles it again, as a QCheckBox's does, and
    // is no double-click on the heading (which sorts, as a click does).
    if (toggle_at(event->position().toPoint())) {
        return;
    }
    QHeaderView::mouseDoubleClickEvent(event);
}

// ------------------------------------------------------------- FrozenColumnsView

// freeze_leading_columns' view: the table's leading columns again, over the
// table's own, in the strip of those columns (frozen_strip). It is a child of
// the table's viewport, not a sibling over it: Qt scrolls a widget by moving
// its pixels (a blit) only while no sibling lies over it, and otherwise
// redraws only what no opaque sibling covers, which for a sibling as large as
// the viewport is nothing: the cells on screen would go stale. Its heading is
// a FrozenHeader of its own, over the table's header.
//
// It only shows: whatever is done over it (presses, mouse moves, the wheel,
// a context menu, a tooltip) is passed on to the table, at the same place in
// the table's viewport, and the table then finds the cell drawn here
// (indexAt, visualRect). One view then holds the selection's anchor, the
// pressed cell and the drag, wherever the user clicks. Its own hover stays
// its own, for the cells it draws; a mouse move passed on brings the table's.
// Drags and drops it does not take at all: Qt hands them to the first widget
// under the mouse that takes them, the table, at its own coordinates. Passed
// on, they came straight back: Qt sends a drag's moves and its drop to the
// widget that took its start, which was this view, and the app overflowed
// its stack and closed.
class FrozenColumnsView : public QTableView {
public:
    explicit FrozenColumnsView(FillColumnTable& table) : QTableView(table.viewport()), table_(table) {}

protected:
    bool viewportEvent(QEvent* event) override {
        switch (event->type()) {
            case QEvent::MouseButtonPress:
            case QEvent::MouseButtonRelease:
            case QEvent::MouseButtonDblClick:
            case QEvent::MouseMove: {
                const auto* mouse = static_cast<QMouseEvent*>(event);
                QMouseEvent moved(mouse->type(), to_table(mouse->position()), mouse->scenePosition(),
                                  mouse->globalPosition(), mouse->button(), mouse->buttons(), mouse->modifiers(),
                                  mouse->pointingDevice());
                moved.setTimestamp(mouse->timestamp());  // double-clicks are told by it
                return pass_on(event, moved);
            }
            case QEvent::Wheel: {
                const auto* wheel = static_cast<QWheelEvent*>(event);
                QWheelEvent moved(to_table(wheel->position()), wheel->globalPosition(), wheel->pixelDelta(),
                                  wheel->angleDelta(), wheel->buttons(), wheel->modifiers(), wheel->phase(),
                                  wheel->inverted(), wheel->source(), wheel->pointingDevice());
                moved.setTimestamp(wheel->timestamp());
                return pass_on(event, moved);
            }
            case QEvent::ContextMenu: {
                const auto* menu = static_cast<QContextMenuEvent*>(event);
                QContextMenuEvent moved(menu->reason(), to_table(menu->pos()), menu->globalPos(), menu->modifiers());
                return pass_on(event, moved);
            }
            case QEvent::ToolTip:
            case QEvent::QueryWhatsThis:
            case QEvent::WhatsThis: {
                const auto* help = static_cast<QHelpEvent*>(event);
                QHelpEvent moved(help->type(), to_table(help->pos()), help->globalPos());
                return pass_on(event, moved);
            }
            default:
                return QTableView::viewportEvent(event);
        }
    }

    void paintEvent(QPaintEvent* event) override {
        QTableView::paintEvent(event);
        table_.paint_drop_line(viewport());
    }

private:
    // A point on this view's viewport, on the table's.
    QPointF to_table(QPointF position) const { return position + viewport()->mapTo(table_.viewport(), QPoint()); }
    QPoint to_table(QPoint position) const { return position + viewport()->mapTo(table_.viewport(), QPoint()); }

    // Sends `moved`, the table's copy of `event`, to the table's viewport,
    // and gives `event` its answer.
    bool pass_on(QEvent* event, QEvent& moved) {
        QCoreApplication::sendEvent(table_.viewport(), &moved);
        event->setAccepted(moved.isAccepted());
        return true;
    }

    FillColumnTable& table_;
};

namespace {

// The frozen columns' heading, over the table's header at frozen_'s strip.
// It draws the sort arrow of the table's own header (which the sorting sets).
// A child of the table, like the header itself, not of the header's
// viewport: that one is scrolled outside of scrollContentsBy too.
class FrozenHeader : public QHeaderView {
public:
    FrozenHeader(const QTableView& table, QWidget* parent) : QHeaderView(Qt::Horizontal, parent), table_(table) {}

protected:
    // Some styles (Windows 11's) draw header sections see-through, over the
    // table's base; the table's own scrolled heading lies under this one, so
    // fill the base first or its text shows through.
    void paintEvent(QPaintEvent* event) override {
        {
            QPainter painter(viewport());
            painter.fillRect(event->rect(), table_.palette().brush(QPalette::Base));
        }
        QHeaderView::paintEvent(event);
    }

    void initStyleOptionForIndex(QStyleOptionHeader* option, int logical_index) const override {
        QHeaderView::initStyleOptionForIndex(option, logical_index);
        const QHeaderView* header = table_.horizontalHeader();
        if (!header->isSortIndicatorShown() || header->sortIndicatorSection() != logical_index) {
            option->sortIndicator = QStyleOptionHeader::None;
        } else {
            // As QHeaderView draws its own.
            option->sortIndicator = header->sortIndicatorOrder() == Qt::AscendingOrder ? QStyleOptionHeader::SortDown
                                                                                         : QStyleOptionHeader::SortUp;
        }
    }

private:
    const QTableView& table_;
};

}  // namespace

// --------------------------------------------------------------- FillColumnTable

FillColumnTable::FillColumnTable(int rows, int columns, int fill_column, std::vector<int> other_columns,
                                 QWidget* parent)
    : QTableWidget(rows, columns, parent), fill_column_(fill_column), other_columns_(std::move(other_columns)) {
    connect(horizontalHeader(), &QHeaderView::sectionResized, this, &FillColumnTable::on_section_resized);
    // Tab leaves the table for the next control; the arrows move between its cells.
    setTabKeyNavigation(false);
}

void FillColumnTable::select_row_if_none_is(int row) {
    if (row < 0 || row >= rowCount() || selectionModel()->hasSelection()) {
        return;
    }
    // The current cell in the first column shown, where the keyboard goes on.
    int column = 0;
    while (column < columnCount() - 1 && isColumnHidden(column)) {
        ++column;
    }
    selectionModel()->setCurrentIndex(model()->index(row, column),
                                      QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Rows);
}

QItemSelectionModel::SelectionFlags FillColumnTable::selectionCommand(const QModelIndex& index,
                                                                     const QEvent* event) const {
    if (index.isValid() && event != nullptr &&
        std::find(unselecting_columns.begin(), unselecting_columns.end(), index.column()) !=
            unselecting_columns.end() &&
        (event->type() == QEvent::MouseButtonPress || event->type() == QEvent::MouseMove)) {
        return QItemSelectionModel::NoUpdate;
    }
    return QTableWidget::selectionCommand(index, event);
}

void FillColumnTable::keep_a_row_selected() {
    keeps_a_row_ = true;
    connect(selectionModel(), &QItemSelectionModel::selectionChanged, this, [this] {
        const QModelIndexList rows = selectionModel()->selectedRows();
        if (!rows.isEmpty()) {
            last_selected_row_ = currentRow() >= 0 && selectionModel()->isRowSelected(currentRow(), {})
                                     ? currentRow()
                                     : rows.front().row();
            return;
        }
        // Once control is back in the event loop, not here: rows are removed
        // one by one (removeRow) while their owner's own list of them is
        // still being changed, and a row selected now would be read from it.
        if (!reselect_pending_) {
            reselect_pending_ = true;
            QMetaObject::invokeMethod(this, [this] {
                reselect_pending_ = false;
                if (rowCount() > 0) {
                    select_row_if_none_is(std::clamp(last_selected_row_, 0, rowCount() - 1));
                }
            }, Qt::QueuedConnection);
        }
    });
}

void FillColumnTable::mousePressEvent(QMouseEvent* event) {
    // Where there is no row: nothing, rather than no row selected (Qt clears
    // the selection there), and no drag to select from there.
    if (keeps_a_row_ && rowCount() > 0 && !indexAt(event->position().toPoint()).isValid()) {
        event->accept();
        return;
    }
    QTableWidget::mousePressEvent(event);
}

void FillColumnTable::setHorizontalHeader(QHeaderView* header) {
    // A new header does not have the connection the constructor made to the
    // old one; without it, the fill column would stop following the other
    // columns' resizing.
    QTableWidget::setHorizontalHeader(header);
    connect(header, &QHeaderView::sectionResized, this, &FillColumnTable::on_section_resized);
    if (frozen_ != nullptr) {
        watch_sort_arrow(header);
        frozen_header_->raise();  // over the new header too
        place_frozen_view();
    }
}

void FillColumnTable::resizeEvent(QResizeEvent* event) {
    QTableWidget::resizeEvent(event);
    recalculate_fill_column();
}

QStringList FillColumnTable::dropped_files(const QMimeData* mime) {
    QStringList files;
    if (mime == nullptr || !mime->hasUrls()) {
        return files;
    }
    for (const QUrl& url : mime->urls()) {
        if (!url.isLocalFile()) {
            continue;
        }
        const QString path = url.toLocalFile();
        if (!path.isEmpty() && QFileInfo(path).isFile()) {
            files.append(path);
        }
    }
    return files;
}

FillColumnTable::DropKind FillColumnTable::drop_kind(QDropEvent* event) const {
    if (!drops_allowed) {
        return DropKind::none;
    }
    if (event->source() == this) {
        return selectionModel()->selectedRows().isEmpty() ? DropKind::none : DropKind::rows;
    }
    return dropped_files(event->mimeData()).isEmpty() ? DropKind::none : DropKind::files;
}

int FillColumnTable::insertion_row(QDropEvent* event) const {
    const int y = event->position().toPoint().y();
    const int row = rowAt(y);
    if (row < 0) {
        return y > 0 ? rowCount() : 0;
    }
    const int middle = rowViewportPosition(row) + rowHeight(row) / 2;
    return y < middle ? row : row + 1;
}

void FillColumnTable::set_drop_line(std::optional<int> row) {
    if (row != drop_line_) {
        drop_line_ = row;
        viewport()->update();
        if (frozen_ != nullptr) {
            frozen_->viewport()->update();  // the line runs under frozen_ too
        }
    }
}

void FillColumnTable::dragEnterEvent(QDragEnterEvent* event) {
    drag_kind_ = drop_kind(event);
    if (drag_kind_ == DropKind::none) {
        event->ignore();
        return;
    }
    event->setDropAction(drag_kind_ == DropKind::rows ? Qt::MoveAction : Qt::CopyAction);
    event->accept();
}

void FillColumnTable::dragMoveEvent(QDragMoveEvent* event) {
    const DropKind kind = drops_allowed ? drag_kind_ : DropKind::none;
    if (kind == DropKind::none) {
        set_drop_line(std::nullopt);
        event->ignore();
        return;
    }
    set_drop_line(kind == DropKind::rows ? std::optional(insertion_row(event)) : std::nullopt);
    event->setDropAction(kind == DropKind::rows ? Qt::MoveAction : Qt::CopyAction);
    event->accept();
}

void FillColumnTable::dragLeaveEvent(QDragLeaveEvent* event) {
    drag_kind_ = DropKind::none;
    set_drop_line(std::nullopt);
    QTableWidget::dragLeaveEvent(event);
}

void FillColumnTable::dropEvent(QDropEvent* event) {
    set_drop_line(std::nullopt);
    drag_kind_ = DropKind::none;
    const DropKind kind = drop_kind(event);
    if (kind == DropKind::none) {
        event->ignore();
        return;
    }
    if (kind == DropKind::rows) {
        QList<int> rows;
        for (const QModelIndex& index : selectionModel()->selectedRows()) {
            rows.append(index.row());
        }
        std::sort(rows.begin(), rows.end());
        const int target = insertion_row(event);
        // Reported as a copy (a drag from this table offers both), because on
        // a move, Qt's drag would delete the dragged rows itself. A drag that
        // offers only a move is turned down.
        event->setDropAction(Qt::CopyAction);
        if (event->dropAction() != Qt::CopyAction) {
            event->ignore();
            return;
        }
        event->accept();
        emit rowsMoved(rows, target);
        return;
    }
    const QStringList files = dropped_files(event->mimeData());
    event->setDropAction(Qt::CopyAction);
    event->accept();
    // Said once the drop has returned: what the files start may ask a
    // question ("Already added"), and one opened while the system's drag
    // and drop is still running opened at the window's corner, not centred
    // over it (issue #202).
    QMetaObject::invokeMethod(this, [this, files] { emit filesDropped(files); }, Qt::QueuedConnection);
}

void FillColumnTable::paintEvent(QPaintEvent* event) {
    QTableWidget::paintEvent(event);
    paint_drop_line(viewport());
}

void FillColumnTable::paint_drop_line(QWidget* port) const {
    if (!drop_line_) {
        return;
    }
    int y = 0;
    if (*drop_line_ < rowCount()) {
        y = rowViewportPosition(*drop_line_);
    } else if (rowCount() > 0) {
        const int last = rowCount() - 1;
        y = rowViewportPosition(last) + rowHeight(last) - 1;
    }
    QPainter painter(port);
    painter.setPen(QPen(palette().highlight().color(), 2));
    painter.drawLine(0, y, port->width(), y);
}

// frozen_ draws the current cell's focus frame while the table has the focus.
void FillColumnTable::focusInEvent(QFocusEvent* event) {
    QTableWidget::focusInEvent(event);
    if (frozen_ != nullptr) {
        frozen_->viewport()->update();
    }
}

void FillColumnTable::focusOutEvent(QFocusEvent* event) {
    QTableWidget::focusOutEvent(event);
    if (frozen_ != nullptr) {
        frozen_->viewport()->update();
    }
}

void FillColumnTable::on_section_resized(int logical_index, int /*old_size*/, int new_size) {
    // A frozen column's width, the fill column's included, is frozen_'s and
    // its heading's too, and moves the edge of its strip.
    if (frozen_ != nullptr && is_frozen(logical_index)) {
        frozen_->setColumnWidth(logical_index, new_size);
        if (frozen_header_->sectionSize(logical_index) != new_size) {
            frozen_header_->resizeSection(logical_index, new_size);
        }
        place_frozen_view();
    }
    if (recalculating_) {
        return;
    }
    if (logical_index == fill_column_) {
        fill_column_user_width_ = new_size;  // a manual drag of the fill column's own edge
        return;
    }
    recalculate_fill_column();
}

void FillColumnTable::recalculate_fill_column() {
    if (recalculating_) {
        return;
    }
    const int others = std::accumulate(other_columns_.begin(), other_columns_.end(), 0,
                                       [this](int total, int column) { return total + columnWidth(column); });
    const int narrowest = fontMetrics().averageCharWidth() * min_fill_characters;
    const int natural = std::max(narrowest, viewport()->width() - others);
    const int target = fill_column_user_width_ ? std::max(natural, *fill_column_user_width_) : natural;
    if (target == columnWidth(fill_column_)) {
        return;
    }
    recalculating_ = true;
    setColumnWidth(fill_column_, target);
    recalculating_ = false;
}

void FillColumnTable::freeze_leading_columns(int count) {
    if (frozen_ != nullptr || count <= 0) {
        return;  // once
    }
    frozen_count_ = count;
    auto* view = new FrozenColumnsView(*this);
    frozen_ = view;
    view->setObjectName(QStringLiteral("frozenColumns"));  // VML Modern draws it without the table's border
    view->horizontalHeader()->hide();                       // frozen_header_ is its heading
    // Opaque, as the viewport under it is: Qt then moves it by moving its
    // pixels too (scrollContentsBy).
    view->setAutoFillBackground(true);
    // The table's rows, selection and cell painting.
    view->setModel(model());
    QItemSelectionModel* own_selection = view->selectionModel();
    view->setSelectionModel(selectionModel());
    delete own_selection;
    view->setItemDelegate(itemDelegate());
    for (int column = 0; column < columnCount(); ++column) {
        view->setItemDelegateForColumn(column, itemDelegateForColumn(column));  // a remove mark's, say
    }
    view->setSelectionBehavior(selectionBehavior());
    view->setSelectionMode(selectionMode());
    view->setEditTriggers(NoEditTriggers);  // the table edits, if anything
    view->setWordWrap(wordWrap());
    view->setTextElideMode(textElideMode());
    view->setAlternatingRowColors(alternatingRowColors());
    view->setShowGrid(showGrid());
    view->setGridStyle(gridStyle());
    view->setVerticalScrollMode(verticalScrollMode());
    view->setAutoScroll(false);  // only the table scrolls; frozen_ follows it
    view->setFrameShape(QFrame::NoFrame);
    view->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    view->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    view->verticalHeader()->hide();
    // Keys go to the table; the current cell's focus frame is drawn while it
    // has the focus.
    view->setFocusPolicy(Qt::NoFocus);
    view->setFocusProxy(this);
    // Hovering reaches frozen_'s viewport first (FrozenColumnsView); drags
    // pass through it to the table.
    view->viewport()->setAttribute(Qt::WA_Hover, viewport()->testAttribute(Qt::WA_Hover));
    view->viewport()->setMouseTracking(viewport()->hasMouseTracking());

    QHeaderView* header = horizontalHeader();
    auto* frozen_header = new FrozenHeader(*this, this);
    frozen_header_ = frozen_header;
    frozen_header->setObjectName(QStringLiteral("frozenHeader"));
    frozen_header->setModel(model());
    QItemSelectionModel* header_selection = frozen_header->selectionModel();
    frozen_header->setSelectionModel(selectionModel());  // for highlightSections
    delete header_selection;
    frozen_header->setSectionResizeMode(QHeaderView::Interactive);
    frozen_header->setStretchLastSection(false);
    frozen_header->setSectionsClickable(header->sectionsClickable());
    frozen_header->setHighlightSections(header->highlightSections());
    frozen_header->setDefaultAlignment(header->defaultAlignment());
    frozen_header->setMinimumSectionSize(header->minimumSectionSize());
    frozen_header->setContextMenuPolicy(header->contextMenuPolicy());
    // In frozen_ and its heading, the frozen columns in the table's order,
    // the others hidden.
    for (QHeaderView* columns : {view->horizontalHeader(), static_cast<QHeaderView*>(frozen_header)}) {
        for (int visual = 0; visual < count && visual < header->count(); ++visual) {
            columns->moveSection(columns->visualIndex(header->logicalIndex(visual)), visual);
        }
        for (int column = 0; column < columnCount(); ++column) {
            columns->setSectionHidden(column, !is_frozen(column) || isColumnHidden(column));
            if (is_frozen(column)) {
                columns->resizeSection(column, columnWidth(column));
            }
        }
    }

    // A frozen column resized on its heading is resized in the table
    // (on_section_resized brings frozen_ and the heading along).
    connect(frozen_header, &QHeaderView::sectionResized, this, [this](int column, int, int size) {
        if (columnWidth(column) != size) {
            setColumnWidth(column, size);
        }
    });
    // A click on a frozen heading sorts, and a right-click opens the
    // header's menu, as on the table's own header. A quick second click
    // comes as a double-click (MainWindow's sorting takes it as a click):
    // passed on too.
    connect(frozen_header, &QHeaderView::sectionClicked, this,
            [this](int column) { emit horizontalHeader()->sectionClicked(column); });
    connect(frozen_header, &QHeaderView::sectionDoubleClicked, this,
            [this](int column) { emit horizontalHeader()->sectionDoubleClicked(column); });
    connect(frozen_header, &QWidget::customContextMenuRequested, this, [this, frozen_header](const QPoint& position) {
        QHeaderView* own = horizontalHeader();
        emit own->customContextMenuRequested(own->mapFromGlobal(frozen_header->mapToGlobal(position)));
    });
    // The rows scroll together: the table's scroll bar leads, frozen_'s
    // follows it, also when its range changes later than the table's.
    connect(verticalScrollBar(), &QAbstractSlider::valueChanged, view->verticalScrollBar(),
            &QAbstractSlider::setValue);
    connect(view->verticalScrollBar(), &QAbstractSlider::rangeChanged, this,
            [this] { frozen_->verticalScrollBar()->setValue(verticalScrollBar()->value()); });
    connect(verticalHeader(), &QHeaderView::sectionResized, this,
            [this](int row, int, int size) { frozen_->setRowHeight(row, size); });
    watch_sort_arrow(header);

    setHorizontalScrollMode(ScrollPerPixel);  // a column slides under frozen_, not jumps
    view->show();
    frozen_header->show();
    place_frozen_view();
}

bool FillColumnTable::is_frozen(int logical_column) const {
    const int visual = horizontalHeader()->visualIndex(logical_column);
    return visual >= 0 && visual < frozen_count_;
}

QRect FillColumnTable::frozen_strip() const {
    if (frozen_ == nullptr) {
        return {};
    }
    int width = 0;
    for (int visual = 0; visual < frozen_count_; ++visual) {
        const int column = horizontalHeader()->logicalIndex(visual);
        if (column >= 0 && !isColumnHidden(column)) {
            width += columnWidth(column);
        }
    }
    // At most three quarters of the table: a File name dragged wider than
    // the window still leaves the other columns room to scroll into view.
    const int port_width = viewport()->width();
    width = std::min(width, port_width * 3 / 4);
    return {isRightToLeft() ? port_width - width : 0, 0, width, viewport()->height()};
}

void FillColumnTable::place_frozen_view() {
    if (frozen_ == nullptr) {
        return;
    }
    const QRect strip = frozen_strip();
    QHeaderView* header = horizontalHeader();
    frozen_->setVisible(!strip.isEmpty());
    frozen_header_->setVisible(!strip.isEmpty() && !header->isHidden());
    if (strip.isEmpty()) {
        return;
    }
    // Only moves what is not in place (after a scroll, scrollContentsBy).
    frozen_->setGeometry(strip);
    const QRect heading(viewport()->x() + strip.x(), header->y(), strip.width(), header->height());
    frozen_header_->setGeometry(heading);
    // Rows as high as the table's, which the style and font set.
    QHeaderView* rows = verticalHeader();
    QHeaderView* frozen_rows = frozen_->verticalHeader();
    if (frozen_rows->minimumSectionSize() != rows->minimumSectionSize()) {
        frozen_rows->setMinimumSectionSize(rows->minimumSectionSize());
    }
    if (frozen_rows->defaultSectionSize() != rows->defaultSectionSize()) {
        frozen_rows->setDefaultSectionSize(rows->defaultSectionSize());
    }
}

QPoint FillColumnTable::frozen_offset() const {
    return frozen_->viewport()->mapTo(viewport(), QPoint());
}

QModelIndex FillColumnTable::indexAt(const QPoint& position) const {
    if (frozen_ != nullptr && !frozen_->isHidden() && frozen_strip().contains(position)) {
        return frozen_->indexAt(position - frozen_offset());
    }
    return QTableWidget::indexAt(position);
}

QRect FillColumnTable::visualRect(const QModelIndex& index) const {
    if (frozen_ != nullptr && !frozen_->isHidden() && index.isValid() && is_frozen(index.column())) {
        return frozen_->visualRect(index).translated(frozen_offset());
    }
    return QTableWidget::visualRect(index);
}

void FillColumnTable::updateGeometries() {
    QTableWidget::updateGeometries();
    place_frozen_view();
}

void FillColumnTable::scrollContentsBy(int dx, int dy) {
    // The viewport's scroll moves its children with it, frozen_ too: back to
    // the strip, once the scroll has returned (frozen_'s move event comes
    // while the viewport is still being scrolled).
    QTableWidget::scrollContentsBy(dx, dy);
    place_frozen_view();
}

void FillColumnTable::scrollTo(const QModelIndex& index, ScrollHint hint) {
    QScrollBar* bar = horizontalScrollBar();
    const int before = bar->value();
    QTableWidget::scrollTo(index, hint);
    if (frozen_ == nullptr || frozen_->isHidden() || !index.isValid()) {
        return;
    }
    if (is_frozen(index.column())) {
        bar->setValue(before);  // always in view: only the rows scroll
        return;
    }
    // A cell under frozen_ is brought out to its edge. Positions counted
    // from the leading edge, as the scroll bar's value is, either way round.
    const int position = horizontalHeader()->sectionPosition(index.column());
    const int strip_width = frozen_strip().width();
    if (position - bar->value() < strip_width) {
        bar->setValue(position - strip_width);
    }
}

void FillColumnTable::watch_sort_arrow(QHeaderView* header) {
    // The sort arrow, which frozen_header_ copies, is checked as it turns or
    // moves (sortIndicatorChanged), and as the table's header paints
    // (eventFilter), for its showing or hiding, which has no signal. The
    // paint alone missed a frozen column's arrow turning: that changes only
    // the header's section under frozen_header_, which is not painted, and
    // the frozen heading went on showing the order before.
    connect(header, &QHeaderView::sortIndicatorChanged, this, [this] { follow_sort_arrow(); });
    header->viewport()->installEventFilter(this);
}

void FillColumnTable::follow_sort_arrow() {
    const QHeaderView* header = horizontalHeader();
    const std::tuple sort{header->isSortIndicatorShown(), header->sortIndicatorSection(),
                          header->sortIndicatorOrder()};
    if (sort != frozen_sort_) {
        frozen_sort_ = sort;
        frozen_header_->viewport()->update();
    }
}

bool FillColumnTable::eventFilter(QObject* watched, QEvent* event) {
    if (frozen_ != nullptr && event->type() == QEvent::Paint && watched == horizontalHeader()->viewport()) {
        follow_sort_arrow();
    }
    return QTableWidget::eventFilter(watched, event);
}

// ------------------------------------------------------------------ ElidedLabel

BandSlider::BandSlider(Qt::Orientation orientation, QWidget* parent) : QSlider(orientation, parent) {}

void BandSlider::set_band(std::optional<std::pair<int, int>> band) {
    if (band == band_) {
        return;
    }
    band_ = band;
    update();
}

void BandSlider::set_marks(std::vector<int> marks) {
    if (marks == marks_) {
        return;
    }
    marks_ = std::move(marks);
    update();
}

int BandSlider::x_of(int value) const {
    // The handle's centre at a value, as the style places it.
    QStyleOptionSlider option;
    initStyleOption(&option);
    const QRect groove = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderGroove, this);
    const QRect handle = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, this);
    const int span = groove.width() - handle.width();
    return groove.left() + handle.width() / 2 +
           QStyle::sliderPositionFromValue(minimum(), maximum(), std::clamp(value, minimum(), maximum()), span,
                                           option.upsideDown);
}

QRect BandSlider::band_rect() const {
    if (!band_ || maximum() <= minimum() || orientation() != Qt::Horizontal) {
        return {};
    }
    QStyleOptionSlider option;
    initStyleOption(&option);
    const QRect groove = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderGroove, this);
    const QRect handle = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, this);
    int left = x_of(std::min(band_->first, band_->second));
    int right = x_of(std::max(band_->first, band_->second));
    if (right - left < min_band_px) {
        const int middle = (left + right) / 2;
        left = middle - min_band_px / 2;
        right = left + min_band_px;
    }
    const int height = std::max(handle.height(), groove.height());
    return {left, rect().center().y() - height / 2, right - left, height};
}

void BandSlider::paintEvent(QPaintEvent* event) {
    const bool marked = !marks_.empty() && maximum() > minimum() && orientation() == Qt::Horizontal;
    if (!band_ && !marked) {
        QSlider::paintEvent(event);
        return;
    }
    // The groove, the marks and the band over it, then the handle over all,
    // pressed or hovered as QSlider draws it.
    QPainter painter(this);
    QStyleOptionSlider option;
    initStyleOption(&option);
    option.subControls = QStyle::SC_SliderGroove;
    style()->drawComplexControl(QStyle::CC_Slider, &option, &painter, this);
    const QRect groove = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderGroove, this);
    const QRect handle = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, this);
    if (marked) {
        // A tick across the groove at each, in the theme's colour for what is
        // wrong: as tall as the handle, so a mark stands out beside it. One
        // per pixel column: a long video's thousands of segments share them.
        const int height = std::max(handle.height() - 4, 6);
        const int top = rect().center().y() - height / 2;
        const int span = groove.width() - handle.width();
        QColor tick = theme::color("failed");
        tick.setAlphaF(isEnabled() ? 0.85F : 0.35F);
        painter.save();
        painter.setPen(QPen(tick, 2.0));
        std::optional<int> drawn;
        for (const int mark : marks_) {
            const int x = groove.left() + handle.width() / 2 +
                          QStyle::sliderPositionFromValue(minimum(), maximum(), std::clamp(mark, minimum(), maximum()),
                                                          span, option.upsideDown);
            if (x != drawn) {
                painter.drawLine(x, top, x, top + height);
                drawn = x;
            }
        }
        painter.restore();
    }
    if (band_) {
        const QColor accent = palette().color(QPalette::Accent);
        QColor fill = accent;
        fill.setAlphaF(isEnabled() ? 0.28F : 0.12F);
        QColor edge = accent;
        edge.setAlphaF(isEnabled() ? 0.6F : 0.25F);
        painter.save();
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setPen(QPen(edge, 1.0));
        painter.setBrush(fill);
        painter.drawRoundedRect(QRectF(band_rect()).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3);
        painter.restore();
    }
    initStyleOption(&option);
    option.subControls = QStyle::SC_SliderHandle;
    if (isSliderDown()) {
        option.activeSubControls = QStyle::SC_SliderHandle;
        option.state |= QStyle::State_Sunken;
    } else if (underMouse() && handle.contains(mapFromGlobal(QCursor::pos()))) {
        option.activeSubControls = QStyle::SC_SliderHandle;
    }
    style()->drawComplexControl(QStyle::CC_Slider, &option, &painter, this);
}

WrappingLabel::WrappingLabel(QWidget* parent) : QLabel(parent) {
    setTextFormat(Qt::PlainText);
    setWordWrap(true);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    fit_height(true);
}

void WrappingLabel::set_text(const QString& text, const QString& tooltip) {
    if (text != QLabel::text()) {
        QLabel::setText(text);
        fit_height(false);
    }
    setToolTip(tooltip);
}

namespace {
constexpr char16_t no_break_space = 0x00A0;
constexpr char16_t word_joiner = 0x2060;  // invisible; no line break on either side
}  // namespace

QString WrappingLabel::unbroken(QString text) {
    return unhyphenated(text.replace(QLatin1Char(' '), QChar(no_break_space)));
}

QString WrappingLabel::unhyphenated(QString text) {
    return text.replace(QLatin1Char('-'), QString(QLatin1Char('-')) + QChar(word_joiner));
}

QString WrappingLabel::full_text() const {
    QString text = QLabel::text();
    if (textFormat() == Qt::RichText) {  // its words, without the markup
        QTextDocument document;
        document.setHtml(text);
        text = document.toPlainText();
    }
    return text.replace(QChar(no_break_space), QLatin1Char(' ')).remove(QChar(word_joiner));
}

void WrappingLabel::clear_text() {
    QLabel::clear();
    setToolTip(QString());
    fit_height(true);
}

void WrappingLabel::resizeEvent(QResizeEvent* event) {
    QLabel::resizeEvent(event);
    if (width() != fitted_width_) {  // not for the height it set itself
        fit_height(true);
    }
}

void WrappingLabel::showEvent(QShowEvent* event) {
    QLabel::showEvent(event);
    fit_height(true);
}

void WrappingLabel::changeEvent(QEvent* event) {
    QLabel::changeEvent(event);
    if (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange) {
        fit_height(true);
    }
}

void WrappingLabel::fit_height(bool may_shrink) {
    // Measured as QLabel draws it: a word-wrapped plain text as
    // QStyle::drawItemText with Qt::TextWordWrap does, rich text as a text
    // document at the label's width (its markup takes no room). Before it is
    // laid out the width is a placeholder: one line, until a real width comes.
    fitted_width_ = width();
    const int frame = height() - contentsRect().height();
    const int room = contentsRect().width();
    const int one_line = fontMetrics().height();
    const auto measured = [&] {
        if (textFormat() == Qt::RichText) {
            QTextDocument document;
            document.setDefaultFont(font());
            document.setDocumentMargin(0);
            document.setHtml(text());
            document.setTextWidth(room);
            return static_cast<int>(std::ceil(document.size().height()));
        }
        return fontMetrics().boundingRect(QRect(0, 0, room, 1 << 20), int(alignment()) | Qt::TextWordWrap, text()).height();
    };
    const int text_height = isVisible() && room > 0 && !text().isEmpty() ? measured() : one_line;
    const int wanted = std::max(one_line, text_height) + frame;
    if (wanted > height() || (may_shrink && wanted != height())) {
        setFixedHeight(wanted);
    }
}

ElidedLabel::ElidedLabel(QWidget* parent) : QLabel(parent) {
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
}

void ElidedLabel::set_text(const QString& text, const QString& tooltip) {
    full_ = text;
    shorter_.clear();
    tooltip_ = tooltip;
    fit();
}

void ElidedLabel::set_text_or_shorter(const QString& text, const QString& shorter) {
    full_ = text;
    shorter_ = shorter == text ? QString() : shorter;
    tooltip_.clear();
    fit();
}

void ElidedLabel::clear_text() {
    full_.clear();
    shorter_.clear();
    tooltip_.clear();
    QLabel::clear();
    setToolTip(QString());
}

QSize ElidedLabel::minimumSizeHint() const { return {0, QLabel::minimumSizeHint().height()}; }

void ElidedLabel::set_elide_mode(Qt::TextElideMode mode) {
    mode_ = mode;
    fit();
}

void ElidedLabel::resizeEvent(QResizeEvent* event) {
    QLabel::resizeEvent(event);
    fit();
}

void ElidedLabel::showEvent(QShowEvent* event) {
    QLabel::showEvent(event);
    fit();
}

void ElidedLabel::fit() {
    const int width = contentsRect().width();
    // Not cut until shown and laid out: before that the width is a
    // placeholder, not the room the line will have.
    // The whole text where it fits, else the shorter one, cut if need be.
    QString shown = full_;
    if (isVisible() && width > 0 && fontMetrics().horizontalAdvance(full_) > width) {
        shown = fontMetrics().elidedText(shorter_.isEmpty() ? full_ : shorter_, mode_, width);
    }
    QLabel::setText(shown);
    const bool cut = shown != full_;
    setToolTip(cut ? full_ + (tooltip_.isEmpty() ? QString() : "\n\n" + tooltip_) : tooltip_);
}

// ----------------------------------------------------------------- WarningNote

WarningGlyph::WarningGlyph(QWidget* parent) : QWidget(parent) {
    const int side = fontMetrics().height();
    setFixedSize(side, side);
    setAttribute(Qt::WA_TransparentForMouseEvents);  // its note's tooltip shows over it too
}

void WarningGlyph::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.drawPixmap(0, 0, message_icon(MessageKind::warning, width(), devicePixelRatioF()));
}

WarningNote::WarningNote(QWidget* parent) : QWidget(parent) {
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);
    glyph_ = new WarningGlyph(this);
    text_ = new ElidedLabel(this);
    text_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // cut, never widening the window
    // By its name: a label's sheet without a selector is its tooltip's too
    // (Qt gives a tooltip its widget's sheet), which came out amber and bold.
    text_->setObjectName("warningNoteText");
    theme::style(text_, "#warningNoteText { color: {stale}; font-weight: 600; } "
                        "#warningNoteText[plain=\"true\"] { color: {muted}; font-weight: 400; }");
    row->addWidget(glyph_, 0, Qt::AlignVCenter);
    row->addWidget(text_, 1, Qt::AlignVCenter);
    // Empty, it stays in its line, an empty space there: hidden, it left the
    // line's buttons (Calculate metrics, Pause, Cancel) to stretch across.
    glyph_->setVisible(false);
}

void WarningNote::set_text(const QString& text, const QString& tooltip, bool warning) {
    if (text.isEmpty()) {
        clear();
        return;
    }
    if (text_->property("plain").toBool() == warning) {
        text_->setProperty("plain", !warning);
        text_->style()->unpolish(text_);  // the sheet's [plain] rule, again
        text_->style()->polish(text_);
    }
    text_->set_text(text, tooltip);
    glyph_->setToolTip(text_->toolTip());
    glyph_->setVisible(warning);
}

void WarningNote::clear() {
    text_->clear_text();
    glyph_->setVisible(false);
}

// ---------------------------------------------------------------- ReadoutLabel

namespace {

// The colour set_readout_text chose.
ReadoutText& chosen_readout_text() {
    static ReadoutText chosen;
    return chosen;
}

// A text's line count and its longest line's length in characters.
std::pair<int, qsizetype> text_extent(const QString& text) {
    int lines = 1;
    qsizetype longest = 0;
    qsizetype start = 0;
    for (qsizetype at = 0; at <= text.size(); ++at) {
        if (at == text.size() || text[at] == QLatin1Char('\n')) {
            longest = std::max(longest, at - start);
            start = at + 1;
            lines += at < text.size() ? 1 : 0;
        }
    }
    return {lines, longest};
}

}  // namespace

ReadoutText readout_text_of(const std::string& choice, const std::string& custom) {
    if (choice == "accent") {
        return {.kind = ReadoutText::Kind::accent};
    }
    // As a typed accent is checked (theme::accent_of): "#rrggbb" alone.
    const QString hex = QString::fromStdString(custom);
    if (choice == "custom" && hex.size() == 7 && QColor::isValidColorName(hex) && hex.startsWith(QLatin1Char('#'))) {
        return {.kind = ReadoutText::Kind::custom, .custom = QColor(hex)};
    }
    return {};
}

void set_readout_text(const ReadoutText& text) {
    if (text == chosen_readout_text()) {
        return;
    }
    chosen_readout_text() = text;
    for (QWidget* widget : QApplication::allWidgets()) {
        if (auto* label = qobject_cast<ReadoutLabel*>(widget); label != nullptr && label->isVisible()) {
            label->update();
        }
    }
}

QColor readout_text_colour(const QPalette& palette) {
    // The accent read at each paint: a new accent, or the system's or the
    // look's changing, is followed as the rest of the window follows it.
    const ReadoutText& chosen = chosen_readout_text();
    if (chosen.kind == ReadoutText::Kind::standard || theme::in_contrast_theme()) {
        return palette.color(QPalette::WindowText);
    }
    return chosen.kind == ReadoutText::Kind::accent ? theme::accent_shown() : chosen.custom;
}

ReadoutLabel::ReadoutLabel(const QString& text, QWidget* parent) : QWidget(parent), text_(text) {
    // The tab's colour, which the pane it sits on is drawn in, and a label's
    // text colour.
    setBackgroundRole(QPalette::Base);
    setForegroundRole(QPalette::WindowText);
    setAutoFillBackground(true);
    right_to_left_ = text_.isRightToLeft();
}

void ReadoutLabel::set_text(const QString& text) {
    if (text == text_ && !hint_) {
        return;
    }
    hint_ = false;
    text_ = text;
    right_to_left_ = text_.isRightToLeft();
    text_size_.reset();
    // The text is not measured here: as QLabel measures it, a readout takes
    // 0.13 ms, and painting it measures it again. It is laid out again only
    // when it has more lines, or a longer one, than the text it was last
    // sized for (sizeHint): a readout's lines keep their lengths as the
    // values in them change.
    const auto [lines, longest] = text_extent(text_);
    if (lines > sized_for_.first || longest > sized_for_.second) {
        updateGeometry();
    }
    update(contentsRect());  // the text's room; its indent moves to the right for right-to-left text
}

void ReadoutLabel::set_hint(const QString& text) {
    const bool was_reading = !hint_;
    set_text(text);
    hint_ = true;  // drawn in the window's text colour (paintEvent)
    if (was_reading) {
        update(contentsRect());  // its colour changes even where its text does not
    }
}

void ReadoutLabel::set_indent(int indent, int trailing) {
    indent_ = indent;
    trailing_ = trailing;
    remeasure();
}

void ReadoutLabel::reserve_lines(int lines) {
    if (lines != reserved_lines_) {
        reserved_lines_ = lines;
        updateGeometry();
    }
}

QSize ReadoutLabel::sizeHint() const {
    // As QLabel sizes plain text that does not wrap (QLabelPrivate::
    // sizeForWidth): the text, the indent and the room after the text, the
    // margins. Measured only here, when the layout asks.
    if (!text_size_) {
        text_size_ = measure(text_);
        sized_for_ = text_extent(text_);
    }
    int height = text_size_->height();
    if (reserved_lines_ > 0) {
        QStringList lines;
        for (int line = 0; line < reserved_lines_; ++line) {
            lines.append(QStringLiteral("x"));
        }
        height = std::max(height, measure(lines.join('\n')).height());
    }
    const QMargins margins = contentsMargins();
    return QSize(text_size_->width() + indent_ + trailing_ + margins.left() + margins.right(),
                 height + indent_ + margins.top() + margins.bottom())
        .expandedTo(minimumSize());
}

QSize ReadoutLabel::minimumSizeHint() const {
    // As tall as the text, but no wider than its indent and margins: a long
    // line (a long file name in it) is cut at the edge, not made the least
    // width of the page. As QLabel's, it was the text's whole width, so a
    // readout over a long-named video widened the Metric Graphs tab past
    // the window: the tab scrolled sideways, and Worst frames' divider could
    // not be dragged, the chart's side being at its least width already.
    const QMargins margins = contentsMargins();
    return QSize(indent_ + trailing_ + margins.left() + margins.right(), sizeHint().height());
}

void ReadoutLabel::paintEvent(QPaintEvent* /*event*/) {
    // As QLabel paints plain text; the background is filled already.
    QPainter painter(this);
    QStyleOption option;
    option.initFrom(this);
    // A reading in the readouts' colour (set_readout_text).
    if (isEnabled() && !hint_) {
        option.palette.setColor(option.palette.currentColorGroup(), QPalette::WindowText,
                                readout_text_colour(option.palette));
    }
    const int flags = alignment() | (right_to_left_ ? Qt::TextForceRightToLeft : Qt::TextForceLeftToRight);
    style()->drawItemText(&painter, text_rect(), flags, option.palette, isEnabled(), text_, foregroundRole());
}

void ReadoutLabel::changeEvent(QEvent* event) {
    if (event->type() == QEvent::FontChange) {
        remeasure();
    }
    QWidget::changeEvent(event);
}

QSize ReadoutLabel::measure(const QString& text) const {
    // As QLabel measures it: laid out within 2000 pixels, less the indent,
    // the room after the text and the margins.
    const QMargins margins = contentsMargins();
    const int width = 2000 - (indent_ + trailing_ + margins.left() + margins.right());
    return fontMetrics().boundingRect(0, 0, width, 2000, alignment(), text).size();
}

int ReadoutLabel::alignment() const {
    // At the left and top, or at the right for right-to-left text.
    return static_cast<int>(QStyle::visualAlignment(right_to_left_ ? Qt::RightToLeft : Qt::LeftToRight,
                                                    Qt::AlignLeft | Qt::AlignTop));
}

QRect ReadoutLabel::text_rect() const {
    // The room for the text: the contents, less the indent on the side the
    // text starts and at the top (QLabelPrivate::documentRect), and the room
    // kept on the side it ends.
    QRect rect = contentsRect();
    if (right_to_left_) {
        rect.setRight(rect.right() - indent_);
        rect.setLeft(rect.left() + trailing_);
    } else {
        rect.setLeft(rect.left() + indent_);
        rect.setRight(rect.right() - trailing_);
    }
    rect.setTop(rect.top() + indent_);
    return rect;
}

void ReadoutLabel::remeasure() {
    text_size_.reset();
    sized_for_ = {0, 0};
    updateGeometry();
    update();
}

// --------------------------------------------------------------- QuietTabWidget

namespace {

// pass_ctrl_tab_up's: Ctrl+Tab ignored before the tab widget sees it goes on
// to its parents, as a key it didn't take would. (Ctrl+PgDn and Ctrl+PgUp,
// which step a marked tab widget's tabs, are the window's own shortcuts:
// ctrl_page_tabs below.)
class CtrlTabUp : public QObject {
public:
    explicit CtrlTabUp(QTabWidget* tabs) : QObject(tabs) {}

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::KeyPress) {
            auto* key = static_cast<QKeyEvent*>(event);
            if ((key->key() == Qt::Key_Tab || key->key() == Qt::Key_Backtab) &&
                key->modifiers().testFlag(Qt::ControlModifier)) {
                key->ignore();
                return true;
            }
        }
        return QObject::eventFilter(watched, event);
    }
};

}  // namespace

// Marks the tab widgets Ctrl+PgDn and Ctrl+PgUp step (ctrl_page_tabs_in).
const char* const ctrl_page_tabs = "vmlCtrlPageTabs";

void pass_ctrl_tab_up(QTabWidget* tabs) {
    tabs->installEventFilter(new CtrlTabUp(tabs));
    tabs->setProperty(ctrl_page_tabs, true);
}

// On the widget a hidden bar is shown as: the bar (step_by_ctrl_page).
const char* const ctrl_page_bar = "vmlCtrlPageBar";

void step_by_ctrl_page(QTabBar* bar, QWidget* shown) {
    shown->setProperty(ctrl_page_bar, QVariant::fromValue<QObject*>(bar));
}

QTabBar* ctrl_page_tabs_in(QWidget* page) {
    if (page == nullptr) {
        return nullptr;
    }
    for (QTabWidget* tabs : page->findChildren<QTabWidget*>()) {
        if (tabs->property(ctrl_page_tabs).toBool() && tabs->isVisible()) {
            return tabs->tabBar();
        }
    }
    for (QWidget* shown : page->findChildren<QWidget*>()) {
        if (auto* bar = qobject_cast<QTabBar*>(shown->property(ctrl_page_bar).value<QObject*>());
            bar != nullptr && shown->isVisible()) {
            return bar;
        }
    }
    return nullptr;
}

void step_tab(QTabBar* tabs, int step) {
    const int count = tabs->count();
    if (count < 2) {
        return;
    }
    const int by = step > 0 ? 1 : count - 1;
    for (int index = (tabs->currentIndex() + by) % count; index != tabs->currentIndex(); index = (index + by) % count) {
        if (tabs->isTabEnabled(index) && tabs->isTabVisible(index)) {
            tabs->setCurrentIndex(index);
            return;
        }
    }
}

int WheelNotches::add(const QWheelEvent& event) {
    if (event.phase() == Qt::ScrollBegin) {
        rest_ = 0;  // a new gesture (its first event has no delta on the Mac)
    }
    const int delta = event.angleDelta().y();
    if (event.phase() == Qt::ScrollMomentum || delta == 0) {
        return 0;
    }
    const bool paused = event.timestamp() > last_ + pause_ms;
    last_ = event.timestamp();
    if (paused || event.modifiers() != modifiers_ || (rest_ != 0 && (delta > 0) != (rest_ > 0))) {
        rest_ = 0;
        modifiers_ = event.modifiers();
    }
    rest_ += delta;
    const int notches = rest_ / 120;
    rest_ -= notches * 120;
    return notches;
}

void keep_focus_on_tab_click(QTabWidget* tabs) {
    // Before the tab changes (tabBarClicked comes first): a focus in the page
    // shown now is cleared, so the page coming has none to take over.
    QObject::connect(tabs->tabBar(), &QTabBar::tabBarClicked, tabs, [tabs] {
        QWidget* focus = QApplication::focusWidget();
        if (focus != nullptr && tabs->currentWidget() != nullptr && tabs->currentWidget()->isAncestorOf(focus)) {
            focus->clearFocus();
        }
    });
}

QuietTabWidget::QuietTabWidget(QWidget* parent) : QTabWidget(parent) {
    setTabBar(new WatchedTabBar(this));  // for a TabPills in its place, where one is
    keep_focus_on_tab_click(this);
#ifdef Q_OS_MACOS
    // Control+Tab reaches the window, not the focused control, and only as
    // a ShortcutOverride (no KeyPress follows): seen before either takes it.
    qApp->installEventFilter(this);
#endif
}

bool QuietTabWidget::event(QEvent* event) {
    if (event->type() == QEvent::LayoutRequest) {
        const auto corner_size = [this](Qt::Corner corner) -> std::optional<QSize> {
            if (QWidget* widget = cornerWidget(corner)) {
                return widget->sizeHint();
            }
            return std::nullopt;
        };
        const Shape shape{tabBar()->sizeHint(), sizeHint(), minimumSizeHint(), corner_size(Qt::TopLeftCorner),
                          corner_size(Qt::TopRightCorner)};
        if (laid_out_for_ == shape) {
            return true;
        }
        laid_out_for_ = shape;
    }
    return QTabWidget::event(event);
}

void WatchedTabBar::tabInserted(int index) {
    QTabBar::tabInserted(index);
    emit tabs_changed();
}

void WatchedTabBar::tabRemoved(int index) {
    QTabBar::tabRemoved(index);
    emit tabs_changed();
}

namespace {

// Room between pills, across and between rows.
constexpr int pill_spacing = 4;

// A pill as wide as its name needs in bold, checked or not: the checked
// pill's name is bold (semibold in VML Modern), and a pill that widened when
// checked would move the pills after it, or onto another row.
class PillButton : public QToolButton {
public:
    using QToolButton::QToolButton;

    QSize sizeHint() const override {
        QSize hint = QToolButton::sizeHint();
        QFont bold = font();
        bold.setBold(true);
        const int bolder = QFontMetrics(bold).horizontalAdvance(text()) - fontMetrics().horizontalAdvance(text());
        hint.setWidth(hint.width() + std::max(0, bolder));
        return hint;
    }
};

}  // namespace

TabPills::TabPills(QTabBar* bar, QWidget* parent) : QWidget(parent), bar_(bar) {
    setFocusPolicy(Qt::TabFocus);
    set_accessible_role(this, QAccessible::PageTabList);  // its pills are its tabs
    QSizePolicy policy(QSizePolicy::Preferred, QSizePolicy::Preferred);
    policy.setHeightForWidth(true);
    setSizePolicy(policy);
    connect(bar_, &QTabBar::currentChanged, this, [this] { check_current(); });
    if (auto* watched = qobject_cast<WatchedTabBar*>(bar_)) {
        connect(watched, &WatchedTabBar::tabs_changed, this, [this] { schedule_rebuild(); });
    }
    rebuild();
}

void TabPills::schedule_rebuild() {
    // One rebuild for the many tabs a bar gets at once (a tab per metric).
    if (!rebuild_pending_) {
        rebuild_pending_ = true;
        QTimer::singleShot(0, this, [this] { rebuild(); });
    }
}

void TabPills::rebuild() {
    rebuild_pending_ = false;
    const auto count = static_cast<std::size_t>(std::max(0, bar_->count()));
    // Pills beyond the bar's tabs go later, not now: rebuild() can run from
    // a pill's own click (a metric chosen lays the tabs out again).
    for (std::size_t index = count; index < pills_.size(); ++index) {
        pills_[index]->hide();
        pills_[index]->deleteLater();
    }
    pills_.resize(std::min(pills_.size(), count));
    while (pills_.size() < count) {
        auto* pill = new PillButton(this);
        pill->setCheckable(true);
        pill->setFocusPolicy(Qt::NoFocus);
        pill->setProperty("vmlRole", "pill");
        connect(pill, &QToolButton::clicked, this, [this, pill] {
            const auto at = std::find(pills_.begin(), pills_.end(), pill);
            if (at == pills_.end()) {
                return;
            }
            const int index = static_cast<int>(at - pills_.begin());
            // The tab's own click, for what listens to it (keep_focus_on_tab_click).
            emit bar_->tabBarClicked(index);
            bar_->setCurrentIndex(index);
            check_current();  // a click on the checked pill unchecked it
        });
        pills_.push_back(pill);
    }
    for (std::size_t index = 0; index < count; ++index) {
        const int tab = static_cast<int>(index);
        QToolButton* pill = pills_[index];
        pill->setText(bar_->tabText(tab));
        pill->setToolTip(bar_->tabToolTip(tab));
        pill->setEnabled(bar_->isTabEnabled(tab));
        pill->setVisible(bar_->isTabVisible(tab));
    }
    check_current();
    updateGeometry();
    place(width(), true);
}

void TabPills::check_current() {
    const int current = bar_->currentIndex();
    for (std::size_t index = 0; index < pills_.size(); ++index) {
        pills_[index]->setChecked(static_cast<int>(index) == current);
    }
    update();  // the focus frame follows the current pill
}

int TabPills::place(int width, bool apply) const {
    int x = 0;
    int y = 0;
    int row_height = 0;
    for (QToolButton* pill : pills_) {
        if (pill->isHidden()) {
            continue;
        }
        const QSize size = pill->sizeHint();
        if (x > 0 && x + size.width() > width) {  // whole pills only: this one starts the next row
            x = 0;
            y += row_height + pill_spacing;
            row_height = 0;
        }
        if (apply) {
            pill->setGeometry(x, y, std::min(size.width(), std::max(width, 1)), size.height());
        }
        x += size.width() + pill_spacing;
        row_height = std::max(row_height, size.height());
    }
    return y + row_height;
}

int TabPills::heightForWidth(int width) const {
    return place(width, false);
}

QSize TabPills::sizeHint() const {
    // Every pill on one row; the layout gives the row what room it has.
    int width = 0;
    int height = 0;
    for (QToolButton* pill : pills_) {
        if (!pill->isHidden()) {
            const QSize size = pill->sizeHint();
            width += (width > 0 ? pill_spacing : 0) + size.width();
            height = std::max(height, size.height());
        }
    }
    return {width, height};
}

QSize TabPills::minimumSizeHint() const {
    // The widest pill: narrower, a name would be cut.
    QSize widest(0, 0);
    for (QToolButton* pill : pills_) {
        if (!pill->isHidden()) {
            widest = widest.expandedTo(pill->sizeHint());
        }
    }
    return widest;
}

bool TabPills::event(QEvent* event) {
    // A pill's size changed (a style sheet or font applied to it): its
    // updateGeometry() asks its parent, this, to lay out again.
    if (event->type() == QEvent::LayoutRequest) {
        updateGeometry();
        place(width(), true);
        return true;
    }
    return QWidget::event(event);
}

void TabPills::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    place(width(), true);
}

void TabPills::keyPressEvent(QKeyEvent* event) {
    const int count = bar_->count();
    const int current = bar_->currentIndex();
    int next = -1;
    switch (event->key()) {
    case Qt::Key_Left: next = std::max(0, current - 1); break;
    case Qt::Key_Right: next = std::min(count - 1, current + 1); break;
    case Qt::Key_Home: next = 0; break;
    case Qt::Key_End: next = count - 1; break;
    default: QWidget::keyPressEvent(event); return;
    }
    if (next >= 0 && next != current) {
        bar_->setCurrentIndex(next);
    }
    event->accept();
}

void TabPills::paintEvent(QPaintEvent* /*event*/) {
    // Reached with the keyboard: a focus frame around the current pill.
    const int current = bar_->currentIndex();
    if (!hasFocus() || current < 0 || current >= static_cast<int>(pills_.size())) {
        return;
    }
    QPainter painter(this);
    QStyleOptionFocusRect option;
    option.initFrom(this);
    option.rect = pills_[static_cast<std::size_t>(current)]->geometry().adjusted(-2, -2, 2, 2);
    style()->drawPrimitive(QStyle::PE_FrameFocusRect, &option, &painter, this);
}

#ifdef Q_OS_MACOS
namespace {

// Whether `tabs` has a tab to go to: another one enabled and shown.
bool has_another_tab(const QuietTabWidget& tabs) {
    for (int index = 0; index < tabs.count(); ++index) {
        if (index != tabs.currentIndex() && tabs.isTabEnabled(index) && tabs.isTabVisible(index)) {
            return true;
        }
    }
    return false;
}

// The tabs Control+Tab switches, as Ctrl+Tab's on Windows: the innermost
// with a tab to go to holding the focus, in its own window (not the window
// a dialog was opened from); with the focus elsewhere in the active window
// (a click on the Mac focuses no button), the window's outermost. None while
// a popup is open (a combo box's list), as with Qt's own.
QuietTabWidget* tabs_for_keys() {
    QWidget* const window = QApplication::activeWindow();
    if (window == nullptr || QApplication::activePopupWidget() != nullptr) {
        return nullptr;
    }
    for (QWidget* widget = QApplication::focusWidget(); widget != nullptr && !widget->isWindow();
         widget = widget->parentWidget()) {
        auto* tabs = qobject_cast<QuietTabWidget*>(widget);
        if (tabs != nullptr && has_another_tab(*tabs)) {
            return tabs;
        }
    }
    for (QuietTabWidget* tabs : window->findChildren<QuietTabWidget*>()) {
        QWidget* above = tabs->parentWidget();
        while (above != nullptr && above != window && qobject_cast<QuietTabWidget*>(above) == nullptr) {
            above = above->parentWidget();
        }
        if (above == window && tabs->window() == window && tabs->isVisible() && has_another_tab(*tabs)) {
            return tabs;
        }
    }
    return nullptr;
}

}  // namespace

bool QuietTabWidget::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() != QEvent::ShortcutOverride && event->type() != QEvent::KeyPress) {
        return QTabWidget::eventFilter(watched, event);
    }
    const auto* key = static_cast<QKeyEvent*>(event);
    const Qt::KeyboardModifiers held = key->modifiers();
    if ((key->key() != Qt::Key_Tab && key->key() != Qt::Key_Backtab) || !held.testFlag(Qt::MetaModifier) ||
        held.testAnyFlags(Qt::ControlModifier | Qt::AltModifier) || tabs_for_keys() != this) {
        return QTabWidget::eventFilter(watched, event);
    }
    // Switched at the override; a KeyPress after it (a test's) is only taken,
    // or it would move the focus as Tab.
    if (event->type() == QEvent::ShortcutOverride) {
        const bool back = key->key() == Qt::Key_Backtab || held.testFlag(Qt::ShiftModifier);
        const int tabs = count();
        for (int step = 1; step < tabs; ++step) {
            const int index = (currentIndex() + (back ? tabs - step : step)) % tabs;
            if (isTabEnabled(index) && isTabVisible(index)) {
                setCurrentIndex(index);
                break;
            }
        }
    }
    event->accept();
    return true;
}
#endif

// ---------------------------------------------------------------- ScrollingPage

ScrollingPage::ScrollingPage(QWidget* page) {
    setWidget(page);
    setWidgetResizable(true);
    setFrameShape(QFrame::NoFrame);
    // Not a stop of its own when Tab moves through the controls.
    setFocusPolicy(Qt::NoFocus);
    // Transparent, so the tab's own pane shows behind the page: setWidget
    // makes the page paint itself in the window colour.
    page->setAutoFillBackground(false);
    viewport()->setAutoFillBackground(false);
    connect(qApp, &QApplication::focusChanged, this, &ScrollingPage::show_focus);
}

void ScrollingPage::show_focus(QWidget* /*old*/, QWidget* now) {
    // Scrolls a control of the page that takes the focus into view. Qt does
    // this itself only when Tab moves between the page's own controls, not
    // when the focus comes in from the tab bar. The whole control is shown,
    // with no margin, so a click near an edge does not make the page jump.
    QWidget* page = widget();
    if (now != nullptr && page != nullptr && page->isAncestorOf(now)) {
        const QPoint centre = now->mapTo(page, now->rect().center());
        ensureVisible(centre.x(), centre.y(), now->width() / 2, now->height() / 2);
    }
}

FlowLayout::~FlowLayout() {
    while (QLayoutItem* item = takeAt(0)) {
        delete item;
    }
}

void FlowLayout::addLayout(QLayout* layout) {
    addChildLayout(layout);
    addItem(layout);
}

void FlowLayout::add_end(QLayout* layout) {
    addLayout(layout);
    end_ = items_.back();
}

void FlowLayout::add_separator(QWidget* separator) {
    addWidget(separator);
    separators_.append(items_.back());
}

void FlowLayout::addItem(QLayoutItem* item) {
    items_.append(item);
    invalidate();
}

QLayoutItem* FlowLayout::itemAt(int index) const {
    return index >= 0 && index < items_.size() ? items_.at(index) : nullptr;
}

QLayoutItem* FlowLayout::takeAt(int index) {
    if (index < 0 || index >= items_.size()) {
        return nullptr;
    }
    QLayoutItem* item = items_.takeAt(index);
    separators_.removeAll(item);
    if (item == end_) {
        end_ = nullptr;
    }
    invalidate();
    return item;
}

int FlowLayout::gap() const {
    // As a box layout's: its own, else its parent layout's or the style's.
    if (const int set = spacing(); set >= 0) {
        return set;
    }
    const QWidget* parent = parentWidget();
    return (parent != nullptr ? parent->style() : QApplication::style())
        ->pixelMetric(QStyle::PM_LayoutHorizontalSpacing, nullptr, parent);
}

int FlowLayout::line_gap() const {
    // A spacing set is the room between controls on a line, which may be
    // wider (groups set apart): the lines are then the style's vertical
    // spacing apart. Else the gap between controls.
    if (spacing() < 0) {
        return gap();
    }
    const QWidget* parent = parentWidget();
    return (parent != nullptr ? parent->style() : QApplication::style())
        ->pixelMetric(QStyle::PM_LayoutVerticalSpacing, nullptr, parent);
}

int FlowLayout::heightForWidth(int width) const { return lay_out(QRect(0, 0, width, 0), false); }

QSize FlowLayout::minimumSize() const {
    QSize least;
    for (const QLayoutItem* item : items_) {
        if (!item->isEmpty()) {
            least = least.expandedTo(item->minimumSize());
        }
    }
    const QMargins margins = contentsMargins();
    return least + QSize(margins.left() + margins.right(), margins.top() + margins.bottom());
}

QSize FlowLayout::sizeHint() const {
    // All of it on one line.
    int width = 0;
    int height = 0;
    for (const QLayoutItem* item : items_) {
        const bool is_separator = separators_.contains(item) && item->widget() != nullptr;  // hidden or not
        if (!item->isEmpty() || is_separator) {
            const QSize hint = is_separator ? item->widget()->sizeHint() : item->sizeHint();
            width += (width > 0 ? gap() : 0) + hint.width();
            height = std::max(height, hint.height());
        }
    }
    const QMargins margins = contentsMargins();
    return {width + margins.left() + margins.right(), height + margins.top() + margins.bottom()};
}

void FlowLayout::setGeometry(const QRect& rect) {
    QLayout::setGeometry(rect);
    lay_out(rect, true);
}

int FlowLayout::lay_out(const QRect& rect, bool place) const {
    const QMargins margins = contentsMargins();
    const QRect area = rect.marginsRemoved(margins);
    const int space = gap();
    const int between_lines = line_gap();
    const QWidget* parent = parentWidget();
    const Qt::LayoutDirection direction = parent != nullptr ? parent->layoutDirection() : QGuiApplication::layoutDirection();
    std::vector<std::pair<QLayoutItem*, int>> line;  // the items on the line, and their widths
    int y = area.y();
    int x = 0;  // the line's width so far
    int line_height = 0;
    QLayoutItem* end_here = nullptr;  // add_end's, on the line being ended, at its right end
    int end_width = 0;
    const auto end_line = [&] {
        if (place) {
            int left = area.x();
            for (const auto& [item, width] : line) {
                // Left to right, or right to left as the window's language is.
                item->setGeometry(QStyle::visualRect(direction, area, QRect(left, y, width, line_height)));
                left += width + space;
            }
            if (end_here != nullptr) {
                const QRect at(area.x() + area.width() - end_width, y, end_width, line_height);
                end_here->setGeometry(QStyle::visualRect(direction, area, at));
            }
        }
        end_here = nullptr;
        y += line_height + between_lines;
        line.clear();
        x = 0;
        line_height = 0;
    };
    // A separator waits for the control after it: it goes on that control's
    // line only when both fit there, and is hidden at a break (a line's
    // start or end), shown again where it is between two. (Hidden, not
    // given no room: the style sheet fixes its width.) A separator counts
    // whether hidden or not, as it was hidden here.
    QLayoutItem* separator = nullptr;
    int separator_width = 0;
    const auto drop = [place](QLayoutItem* item) {
        if (place && item != nullptr && item->widget() != nullptr && !item->widget()->isHidden()) {
            item->widget()->hide();
        }
    };
    for (QLayoutItem* item : items_) {
        const bool is_separator = separators_.contains(item);
        if ((item->isEmpty() && !is_separator) || item == end_) {
            continue;
        }
        const QSize hint = is_separator && item->widget() != nullptr ? item->widget()->sizeHint() : item->sizeHint();
        const int least = is_separator && item->widget() != nullptr ? item->widget()->minimumSizeHint().width()
                                                                    : item->minimumSize().width();
        const int width = std::max(least, std::min(hint.width(), area.width()));
        if (is_separator) {
            drop(separator);                            // two in a row: the first
            separator = line.empty() ? nullptr : item;  // none at a line's start
            separator_width = width;
            if (separator == nullptr) {
                drop(item);
            }
            continue;
        }
        const int with_separator = separator != nullptr ? separator_width + space : 0;
        if (!line.empty() && x + with_separator + space + width > area.width()) {
            drop(separator);
            separator = nullptr;
            end_line();
        }
        if (separator != nullptr) {
            if (place && separator->widget() != nullptr && separator->widget()->isHidden()) {
                separator->widget()->show();
            }
            x += space + separator_width;
            line.emplace_back(separator, separator_width);
            separator = nullptr;
        }
        x += (line.empty() ? 0 : space) + width;
        line.emplace_back(item, width);
        line_height = std::max(line_height, hint.height());
    }
    drop(separator);  // none at a line's end
    // add_end's at the last line's right end: at its own width where that
    // fits, else narrower down to its least (a SaveButton gives up its
    // words), else at the right of a line of its own.
    if (end_ != nullptr && !end_->isEmpty()) {
        const int hint = end_->sizeHint().width();
        const int least = end_->minimumSize().width();
        const int room = line.empty() ? area.width() : area.width() - x - space;
        if (room < least) {
            end_line();
        }
        const int line_room = line.empty() ? area.width() : area.width() - x - space;
        const bool fills = (end_->expandingDirections() & Qt::Horizontal) != 0;
        end_width = std::max(least, fills ? line_room : std::min(hint, line_room));
        end_here = end_;
        line_height = std::max(line_height, end_->sizeHint().height());
    }
    if (!line.empty() || end_here != nullptr) {
        end_line();
    }
    const int used = y > area.y() ? y - between_lines - area.y() : 0;
    return used + margins.top() + margins.bottom();
}

WrapRow::WrapRow(QWidget* parent) : QWidget(parent), flow_(new FlowLayout) {
    // The row's own sizes are the ones told: the layout doesn't set them.
    flow_->setSizeConstraint(QLayout::SetNoConstraint);
    setLayout(flow_);
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
}

int WrapRow::height_at(int width) const {
    return width > 0 ? flow_->heightForWidth(width) : flow_->sizeHint().height();
}

QSize WrapRow::sizeHint() const { return {flow_->sizeHint().width(), height_at(width())}; }

QSize WrapRow::minimumSizeHint() const { return {flow_->minimumSize().width(), height_at(width())}; }

void WrapRow::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    // Another width, maybe another number of lines: the parent asks again.
    if (const int height = height_at(width()); height != fitted_height_) {
        fitted_height_ = height;
        updateGeometry();
    }
}

void MarkedCellDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    // A colour or a brush, as the table was given it; a clear one is none.
    const QVariant background = index.data(Qt::BackgroundRole);
    const QBrush brush = background.value<QBrush>();
    const QColor mark = background.typeId() == QMetaType::QColor ? background.value<QColor>()
                        : brush.style() == Qt::NoBrush             ? QColor(0, 0, 0, 0)
                                                                   : brush.color();
    if (!(option.state & QStyle::State_Selected) || mark.alpha() == 0) {
        QStyledItemDelegate::paint(painter, option, index);
        return;
    }
    // The cell as unselected (its own background and text colours), its mark
    // untouched, then the selection's colour as a band along its top and
    // bottom edges, which runs on into the row's other selected cells. A tint
    // over the whole cell turned green grey and red purple.
    QStyleOptionViewItem unselected(option);
    unselected.state &= ~QStyle::State_Selected;
    QStyledItemDelegate::paint(painter, unselected, index);
    // The selection's colour as the row's other selected cells show it: a
    // blank selected item painted by the table's own style over its
    // background, as the view paints a cell (the row's panel, then the
    // item), a few pixels of it. VML Modern's style sheet lays a
    // translucent accent tint in each, which over the mark itself would
    // blend with the green or red. Not the cell's focus: the style draws its
    // focus frame over the whole item (the cell painted above has it), and in
    // the sample it tinted the band (Fusion on macOS: #3b92cb, not #308cc6).
    QStyleOptionViewItem blank(option);
    blank.state &= ~(QStyle::State_HasFocus | QStyle::State_KeyboardFocusChange);
    blank.text.clear();
    blank.icon = QIcon();
    blank.features = QStyleOptionViewItem::None;
    blank.backgroundBrush = QBrush();
    blank.rect = QRect(0, 0, 8, 8);
    QImage probe(8, 8, QImage::Format_ARGB32_Premultiplied);
    probe.fill(option.palette.color(QPalette::Active, QPalette::Base));
    {
        QPainter probe_painter(&probe);
        const QStyle* style = option.widget != nullptr ? option.widget->style() : QApplication::style();
        style->drawPrimitive(QStyle::PE_PanelItemViewRow, &blank, &probe_painter, option.widget);
        style->drawControl(QStyle::CE_ItemViewItem, &blank, &probe_painter, option.widget);
    }
    const QColor band = probe.pixelColor(4, 4);
    const int thick = std::max(2, option.rect.height() / 8);
    painter->fillRect(QRect(option.rect.left(), option.rect.top(), option.rect.width(), thick), band);
    painter->fillRect(QRect(option.rect.left(), option.rect.bottom() - thick + 1, option.rect.width(), thick), band);
}

void RemoveMarkDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option,
                               const QModelIndex& index) const {
    QStyleOptionViewItem plain = option;
    initStyleOption(&plain, index);
    plain.text.clear();
    plain.icon = QIcon();
    plain.state &= ~QStyle::State_HasFocus;  // the current cell's frame is the row's, not the mark's
    const QWidget* widget = option.widget;
    QStyle* style = widget != nullptr ? widget->style() : QApplication::style();
    style->drawControl(QStyle::CE_ItemViewItem, &plain, painter, widget);  // the row's background
    if (absent && absent(index)) {
        return;
    }
    const bool disabled = off && off(index);
    const bool hovered = !disabled && (option.state & QStyle::State_MouseOver) != 0;
    // The text's colour on a selected row too, as the row's own text is
    // drawn on the selection too (HighlightedText can be dark on a light
    // selection).
    // Dimmed: a third of it, as the palette's disabled text is close to the
    // text in some looks (VML Modern's).
    QColor colour = option.palette.color(QPalette::Active, QPalette::Text);
    if (disabled) {
        colour.setAlphaF(0.35F);
    }
    QPen pen(colour);
    // At the text's size (theme::text_scale), as the row's text is.
    const double scale = theme::text_scale();
    const int side = theme::scaled(mark);
    pen.setWidthF((hovered ? 2.2 : 1.2) * scale);
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    QColor tint = colour;
    tint.setAlphaF(0.16F);  // under the pointer, the shape filled faintly too
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing);
    painter->setPen(pen);
    painter->setBrush(hovered ? QBrush(tint) : Qt::NoBrush);
    const QRectF square(QPointF(0, 0), QSizeF(side - 1, side - 1));
    const QRectF placed = square.translated(QRectF(option.rect).center() - square.center());
    painter->drawEllipse(placed);
    const double arm = (side - 1) * 0.2;
    const QPointF centre = placed.center();
    painter->drawLine(centre + QPointF(-arm, -arm), centre + QPointF(arm, arm));
    painter->drawLine(centre + QPointF(-arm, arm), centre + QPointF(arm, -arm));
    painter->restore();
}

void RemoveMarkDelegate::track_hover(QAbstractItemView* view) {
    view->viewport()->setAttribute(Qt::WA_Hover);
    view->viewport()->setMouseTracking(true);
}

QSize RemoveMarkDelegate::sizeHint(const QStyleOptionViewItem& option, const QModelIndex&) const {
    // The cell's text, never drawn, is not measured either: Metric Graphs'
    // "✕" (Segoe UI has no such letter) sent Qt through the PC's fonts for
    // one, a quarter of a second the first time and some 20 MB. A line of
    // the cell's font is as tall as the text was.
    const int side = theme::scaled(mark);
    return {side + theme::scaled(12), std::max(side + theme::scaled(6), option.fontMetrics.height())};
}

bool RemoveMarkDelegate::helpEvent(QHelpEvent* event, QAbstractItemView* view, const QStyleOptionViewItem& option,
                                   const QModelIndex& index) {
    if (!tooltip || event->type() != QEvent::ToolTip || (absent && absent(index))) {
        return QStyledItemDelegate::helpEvent(event, view, option, index);
    }
    QToolTip::showText(event->globalPos(), tooltip(index), view->viewport(), option.rect);
    return true;
}

namespace {
// RemoveMarkDelegate::new_item's: its accessible text the delegate's tooltip.
// Selectable, as the empty cell it replaces was: a selected row's tint
// reaches the mark's cell too.
class MarkItem : public QTableWidgetItem {
public:
    explicit MarkItem(const RemoveMarkDelegate* marks) : marks_(marks) {
        setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    }

    QVariant data(int role) const override {
        if (role == Qt::AccessibleTextRole && !marks_.isNull() && marks_->tooltip && tableWidget() != nullptr) {
            return marks_->tooltip(tableWidget()->indexFromItem(this));
        }
        return QTableWidgetItem::data(role);
    }

private:
    QPointer<const RemoveMarkDelegate> marks_;
};
}  // namespace

QTableWidgetItem* RemoveMarkDelegate::new_item() const { return new MarkItem(this); }

namespace {
// set_accessible_role's widgets read as their role; Qt's own reading for
// every other.
QAccessibleInterface* role_factory(const QString& /*class_name*/, QObject* object) {
    auto* widget = qobject_cast<QWidget*>(object);
    const QVariant role = widget != nullptr ? widget->property("vmlAccessibleRole") : QVariant();
    return role.isValid() ? new QAccessibleWidget(widget, static_cast<QAccessible::Role>(role.toInt())) : nullptr;
}
}  // namespace

void set_accessible_role(QWidget* widget, QAccessible::Role role) {
    // Installed once, after the application's own factories: read first.
    static const bool installed = [] {
        QAccessible::installFactory(role_factory);
        return true;
    }();
    (void)installed;
    widget->setProperty("vmlAccessibleRole", static_cast<int>(role));
}

QFont symbol_font(const QFont& font) {
#ifdef _WIN32
    QFont symbols(QStringLiteral("Segoe UI Symbol"));
    if (font.pointSizeF() > 0) {
        symbols.setPointSizeF(font.pointSizeF());
    } else {
        symbols.setPixelSize(font.pixelSize());
    }
    symbols.setWeight(font.weight());
    return symbols;
#else
    return font;
#endif
}

namespace {

// The play triangle or the pause bars, `size` pixels square, in `colour`, at
// the screen's pixel ratio.
QPixmap media_symbol(bool pause, int size, qreal ratio, const QColor& colour) {
    QPixmap pixmap(QSize(size, size) * ratio);
    pixmap.setDevicePixelRatio(ratio);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(Qt::NoPen);
    painter.setBrush(colour);
    const qreal s = size;
    if (pause) {
        const qreal bar = s * 0.3;  // two bars, a bar's width apart, as the glyph is drawn
        painter.drawRoundedRect(QRectF(s * 0.12, 0, bar, s), s * 0.06, s * 0.06);
        painter.drawRoundedRect(QRectF(s * 0.88 - bar, 0, bar, s), s * 0.06, s * 0.06);
    } else {
        QPainterPath triangle;
        triangle.moveTo(s * 0.1, 0);
        triangle.lineTo(s * 0.98, s * 0.5);
        triangle.lineTo(s * 0.1, s);
        triangle.closeSubpath();
        painter.drawPath(triangle);
    }
    return pixmap;
}

}  // namespace

PlayPauseButton::PlayPauseButton(QWidget* parent) : QPushButton(parent) { refresh(); }

void PlayPauseButton::set_playing(bool playing) {
    playing_ = playing;
    refresh();
}

void PlayPauseButton::changeEvent(QEvent* event) {
    QPushButton::changeEvent(event);
    // The colours come from the palette, which the theme and a style sheet
    // (a role's text colour) set; and the font sets the size.
    if (event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange ||
        event->type() == QEvent::FontChange) {
        refresh();
    }
}

bool PlayPauseButton::event(QEvent* event) {
    // The symbol is drawn for one screen's scale: drawn again for a screen
    // of another (the window moved to it, or its scaling changed), else it
    // is blurred there.
    if (event->type() == QEvent::DevicePixelRatioChange) {
        refresh();
    }
    return QPushButton::event(event);
}

void PlayPauseButton::refresh() {
    setText(playing_ ? app::tr("Pause") : app::tr("Play"));
    // As tall as a capital letter of the text beside it, filled top to bottom.
    const int size = std::max(8, fontMetrics().capHeight() + 1);
    const qreal ratio = devicePixelRatioF();
    QIcon icon;
    icon.addPixmap(media_symbol(playing_, size, ratio, palette().color(QPalette::Active, QPalette::ButtonText)),
                   QIcon::Normal);
    icon.addPixmap(media_symbol(playing_, size, ratio, palette().color(QPalette::Disabled, QPalette::ButtonText)),
                   QIcon::Disabled);
    setIcon(icon);
    setIconSize(QSize(size, size));
}

namespace {

bool is_value_box(const QObject* object) {
    return qobject_cast<const QAbstractSpinBox*>(object) != nullptr || qobject_cast<const QComboBox*>(object) != nullptr;
}

}  // namespace

namespace {

// The wheel passing over a box does not give it the focus either
// (Qt::WheelFocus, theirs and their line edits' by default), where the arrow
// keys pressed next would change it. Qt gives that focus before any event
// filter sees the wheel event, so it is taken off beforehand.
void no_wheel_focus(QWidget* widget) {
    if (widget->focusPolicy() == Qt::WheelFocus &&
        (is_value_box(widget) || is_value_box(widget->parentWidget()))) {
        widget->setFocusPolicy(Qt::StrongFocus);
    }
}

}  // namespace

WheelPastValueBoxes::WheelPastValueBoxes(QWidget* page) : QObject(page), page_(page) {
    for (QWidget* widget : page->findChildren<QWidget*>()) {  // the boxes already made
        no_wheel_focus(widget);
    }
    QCoreApplication::instance()->installEventFilter(this);  // Qt takes it off when it is deleted
}

bool WheelPastValueBoxes::eventFilter(QObject* watched, QEvent* event) {
    // The page's ancestry is looked up only for boxes.
    if (event->type() == QEvent::Wheel && is_value_box(watched) &&
        page_->isAncestorOf(static_cast<QWidget*>(watched))) {
        event->ignore();
        return true;
    }
    if (event->type() == QEvent::Polish) {  // a box added later, before it is first shown
        auto* widget = static_cast<QWidget*>(watched);  // only widgets are polished
        if (page_->isAncestorOf(widget)) {
            no_wheel_focus(widget);
        }
    }
    return false;
}

// A plain line of a tooltip longer than this many characters is wrapped.
constexpr int tool_tip_line = 70;

QIcon info_icon(const QColor& colour, qreal ratio) {
    const int size = 16;
    QPixmap pixmap(QSize(size, size) * ratio);
    pixmap.setDevicePixelRatio(ratio);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    QPen pen(colour);
    pen.setWidthF(1.3);
    painter.setPen(pen);
    painter.drawEllipse(QRectF(1, 1, size - 2, size - 2));
    pen.setWidthF(1.6);
    pen.setCapStyle(Qt::RoundCap);
    painter.setPen(pen);
    painter.drawLine(QPointF(size / 2.0, 7.0), QPointF(size / 2.0, 11.5));
    painter.drawPoint(QPointF(size / 2.0, 4.6));
    painter.end();
    return QIcon(pixmap);
}

void fit_table_height(QTableWidget* table, int rows) {
    // The header's hint, not its height: before the table is first shown its
    // header has not been laid out yet.
    const QHeaderView* header = table->horizontalHeader();
    int height = (header->isHidden() ? 0 : header->sizeHint().height()) + 2 * table->frameWidth();
    for (int row = 0; row < std::min(rows, table->rowCount()); ++row) {
        height += table->rowHeight(row);
    }
    // Columns wider than the table: its horizontal bar under the rows, room
    // for it too (else it is drawn over the last row, or over the header
    // with none). Fitted again as the columns or the width change it.
    QScrollBar* bar = table->horizontalScrollBar();
    if (table->horizontalScrollBarPolicy() != Qt::ScrollBarAlwaysOff && bar->maximum() > bar->minimum()) {
        height += bar->sizeHint().height();
    }
    table->setFixedHeight(height);
    table->setProperty("fit_rows", rows);
    if (!table->property("fit_follows_bar").toBool()) {
        table->setProperty("fit_follows_bar", true);
        QObject::connect(bar, &QScrollBar::rangeChanged, table,
                         [table] { fit_table_height(table, table->property("fit_rows").toInt()); });
    }
}

QString wrapped_tool_tip(const QString& text) {
    if (text.size() <= tool_tip_line || Qt::mightBeRichText(text)) {
        return text;
    }
    return Qt::convertFromPlainText(text, Qt::WhiteSpaceNormal);
}

WrapLongToolTips::WrapLongToolTips(QObject* parent) : QObject(parent) {
    QCoreApplication::instance()->installEventFilter(this);  // Qt takes it off when it is deleted
}

bool WrapLongToolTips::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::ToolTipChange) {
        // A widget's tooltip, as it is set: set again wrapped (which comes
        // back here as rich text, and is left).
        if (auto* widget = qobject_cast<QWidget*>(watched)) {
            const QString tip = widget->toolTip();
            const QString wrapped = wrapped_tool_tip(tip);
            if (wrapped != tip) {
                widget->setToolTip(wrapped);
            }
        }
        return false;
    }
    if (event->type() == QEvent::ToolTip) {
        // An item's, as it is shown: the view's own showing of it, wrapped.
        auto* viewport = qobject_cast<QWidget*>(watched);
        auto* view = viewport == nullptr ? nullptr : qobject_cast<QAbstractItemView*>(viewport->parentWidget());
        if (view == nullptr || view->viewport() != viewport) {
            return false;
        }
        const auto* help = static_cast<QHelpEvent*>(event);
        const QModelIndex index = view->indexAt(help->pos());
        const QString tip = index.isValid() ? index.data(Qt::ToolTipRole).toString() : QString();
        const QString wrapped = wrapped_tool_tip(tip);
        if (wrapped == tip) {
            return false;  // the view shows it as it would
        }
        QToolTip::showText(help->globalPos(), wrapped, viewport, view->visualRect(index));
        return true;
    }
    return false;
}

// ------------------------------------------------- entries that would do nothing

namespace {

// A reason's font: a size smaller than the entry's, as #239's mockups draw
// it (12 px beside 13).
QFont note_font(QFont font) {
    if (font.pointSizeF() > 0) {
        font.setPointSizeF(font.pointSizeF() * 12.0 / 13.0);
    } else if (font.pixelSize() > 0) {
        font.setPixelSize(std::max(1, font.pixelSize() * 12 / 13));
    }
    return font;
}

// The room between an entry's text and its reason, at 100 % text size.
constexpr int note_gap = 12;
// A drop-down entry's room at each side: the style sheet's
// "QComboBox QAbstractItemView::item" padding (theme.cpp).
constexpr int list_item_padding = 6;
// A menu entry's room at the left and right: the sheet's QMenu::item
// padding, 5px 24px 5px 20px.
constexpr int menu_item_left = 20;
constexpr int menu_item_right = 24;
constexpr int menu_item_height_padding = 10;

QColor note_colour() { return theme::modern_colour("text_muted", theme::is_dark()); }

// A menu entry that cannot be chosen, drawn with its reason (add_refused_action).
class RefusedEntry : public QWidget {
public:
    RefusedEntry(const QString& text, const QString& note) : text_(text), note_(note) {
        setAccessibleName(text);
        setAccessibleDescription(note);
    }

    QSize sizeHint() const override {
        const QFontMetrics metrics(font());
        const QFontMetrics note_metrics(note_font(font()));
        return {theme::scaled(menu_item_left + note_gap + menu_item_right) + metrics.horizontalAdvance(text_) +
                    note_metrics.horizontalAdvance(note_),
                std::max(metrics.height(), note_metrics.height()) + theme::scaled(menu_item_height_padding)};
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        const bool right_to_left = layoutDirection() == Qt::RightToLeft;
        QRect room = rect();
        room.adjust(theme::scaled(right_to_left ? menu_item_right : menu_item_left), 0,
                    -theme::scaled(right_to_left ? menu_item_left : menu_item_right), 0);
        painter.setPen(theme::modern_colour("disabled", theme::is_dark()));
        painter.drawText(room, QStyle::visualAlignment(layoutDirection(), Qt::AlignLeft | Qt::AlignVCenter), text_);
        painter.setFont(note_font(font()));
        painter.setPen(note_colour());
        painter.drawText(room, QStyle::visualAlignment(layoutDirection(), Qt::AlignRight | Qt::AlignVCenter), note_);
    }

private:
    QString text_;
    QString note_;
};

}  // namespace

void ChoiceNoteDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    const QString note = index.data(choice_note_role).toString();
    if (note.isEmpty()) {
        QStyledItemDelegate::paint(painter, option, index);
        return;
    }
    QStyleOptionViewItem plain(option);
    plain.state &= ~(QStyle::State_MouseOver | QStyle::State_Selected | QStyle::State_HasFocus);
    QStyledItemDelegate::paint(painter, plain, index);
    painter->save();
    painter->setFont(note_font(option.font));
    painter->setPen(note_colour());
    const int inset = theme::scaled(list_item_padding);
    painter->drawText(option.rect.adjusted(inset, 0, -inset, 0),
                      QStyle::visualAlignment(option.direction, Qt::AlignRight | Qt::AlignVCenter), note);
    painter->restore();
}

QSize ChoiceNoteDelegate::sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QSize size = QStyledItemDelegate::sizeHint(option, index);
    const QString note = index.data(choice_note_role).toString();
    if (!note.isEmpty()) {
        size.rwidth() += theme::scaled(note_gap) + QFontMetrics(note_font(option.font)).horizontalAdvance(note);
    }
    return size;
}

void set_choice_refused(QComboBox* combo, int index, const QString& note) {
    auto* model = qobject_cast<QStandardItemModel*>(combo->model());
    QStandardItem* item = model != nullptr ? model->item(index, combo->modelColumn()) : nullptr;
    if (item == nullptr) {
        return;
    }
    if (dynamic_cast<ChoiceNoteDelegate*>(combo->itemDelegate()) == nullptr) {
        combo->setItemDelegate(new ChoiceNoteDelegate(combo));
    }
    item->setEnabled(note.isEmpty());
    item->setData(note.isEmpty() ? QVariant() : QVariant(note), choice_note_role);
    // What a screen reader says after the entry's name.
    item->setData(note.isEmpty() ? QVariant() : QVariant(note), Qt::AccessibleDescriptionRole);
}

QAction* add_refused_action(QMenu* menu, const QString& text, const QString& note) {
    auto* action = new QWidgetAction(menu);
    action->setText(text);
    action->setDefaultWidget(new RefusedEntry(text, note));
    action->setEnabled(false);
    menu->addAction(action);
    return action;
}

}  // namespace vml::app

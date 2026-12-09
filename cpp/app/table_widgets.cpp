#include "table_widgets.h"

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


}  // namespace vml::app

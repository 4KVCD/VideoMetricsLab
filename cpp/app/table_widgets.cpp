#include "table_widgets.h"

#include <QAbstractItemView>
#include <QHelpEvent>
#include <QPalette>
#include <QSize>
#include <QToolTip>
#include <QWheelEvent>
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
#include <QIcon>
#include <QImage>
#include <QItemSelectionModel>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QResizeEvent>
#include <QScrollBar>
#include <QSizePolicy>
#include <QStyle>
#include <QStyleOptionButton>
#include <QStyleOptionHeader>
#include <QTabBar>
#include <QTableView>
#include <QUrl>

#include <algorithm>
#include <numeric>
#include <utility>

#include "theme.h"

namespace vml::app {

namespace {

constexpr int indicator_margin = 4;
// Minimum width for the fill column in average characters; narrower viewports
// scroll horizontally rather than cramping file names.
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
        // Qt's size hint only measures the centered text, not our left-aligned
        // checkbox; add symmetric padding so the label never overlaps it.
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
    // Clicks outside the checkbox fall through to normal header behavior (resize
    // or sort) so near-misses do not accidentally toggle metrics.
    QHeaderView::mousePressEvent(event);
}

void CheckableHeaderView::mouseDoubleClickEvent(QMouseEvent* event) {
    // Windows sends a rapid second click as a double-click without a press;
    // toggle the checkbox again rather than letting it trigger a header sort.
    if (toggle_at(event->position().toPoint())) {
        return;
    }
    QHeaderView::mouseDoubleClickEvent(event);
}

// ------------------------------------------------------------- FrozenColumnsView

// Overlay QTableView for freeze_leading_columns(), covering only the frozen
// leading strip (`frozen_strip`). Parented to the table's viewport rather than
// as a sibling: Qt only uses fast pixel-blit scrolling when no opaque sibling
// overlaps the viewport, and an opaque sibling covering the viewport suppresses
// repaints and leaves cells stale. Its heading is a separate FrozenHeader.
//
// Display-only: mouse, wheel, context-menu, and tooltip events are forwarded to
// the main table's viewport in its coordinates so one view owns selection
// anchors, presses, and drags. Drag-and-drop is intentionally disabled here so
// Qt routes drags directly to the table; forwarding drag events caused infinite
// recursion and stack overflow because Qt routes subsequent drag moves back to
// whichever widget accepted dragEnter.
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
                moved.setTimestamp(mouse->timestamp());  // preserved for double-click detection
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
    // Converts a point from this viewport to the main table's viewport.
    QPointF to_table(QPointF position) const { return position + viewport()->mapTo(table_.viewport(), QPoint()); }
    QPoint to_table(QPoint position) const { return position + viewport()->mapTo(table_.viewport(), QPoint()); }

    // Forwards the translated event to the main table's viewport and mirrors its accepted state.
    bool pass_on(QEvent* event, QEvent& moved) {
        QCoreApplication::sendEvent(table_.viewport(), &moved);
        event->setAccepted(moved.isAccepted());
        return true;
    }

    FillColumnTable& table_;
};

namespace {

// Overlay header drawn over the table's horizontal header for frozen columns,
// mirroring the main header's sort indicator. Parented to the table (not the
// header viewport, which scrolls outside scrollContentsBy).
class FrozenHeader : public QHeaderView {
public:
    FrozenHeader(const QTableView& table, QWidget* parent) : QHeaderView(Qt::Horizontal, parent), table_(table) {}

protected:
    // Some styles (e.g. Windows 11) paint translucent header sections; fill with
    // the table's base brush first so scrolled header text underneath does not bleed through.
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
            // Match QHeaderView's sort-arrow orientation.
            option->sortIndicator = header->sortIndicatorOrder() == Qt::AscendingOrder ? QStyleOptionHeader::SortDown
                                                                                         : QStyleOptionHeader::SortUp;
        }
    }

private:
    const QTableView& table_;
};

}  // namespace

// --------------------------------------------------------------- FillColumnTable

FillColumnTable::FillColumnTable(QAbstractItemModel& source, int fill_column, std::vector<int> other_columns,
                                 QWidget* parent)
    : QTableView(parent), fill_column_(fill_column), other_columns_(std::move(other_columns)) {
    setModel(&source);
    connect(horizontalHeader(), &QHeaderView::sectionResized, this, &FillColumnTable::on_section_resized);
    // Let Tab move focus to the next widget instead of stepping between cells.
    setTabKeyNavigation(false);
}

std::set<int> FillColumnTable::selected_rows() const {
    std::set<int> rows;
    // A partial row counts too. Avoid materializing an index for every selected cell.
    for (const auto& range : selectionModel()->selection()) {
        for (int row = range.top(); row <= range.bottom(); ++row) rows.insert(row);
    }
    return rows;
}

void FillColumnTable::select_row_if_none_is(int row) {
    if (row < 0 || row >= verticalHeader()->count() || selectionModel()->hasSelection()) {
        return;
    }
    // Place the current cell in the first visible column for keyboard navigation.
    int column = 0;
    while (column < horizontalHeader()->count() - 1 && isColumnHidden(column)) {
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
    return QTableView::selectionCommand(index, event);
}

void FillColumnTable::keep_a_row_selected() {
    keeps_a_row_ = true;
    const auto remember_selection = [this] {
        const auto current = currentIndex();
        if (current.isValid() && selectionModel()->isRowSelected(current.row(), {})) {
            last_selected_row_ = current.row();
        } else if (const auto rows = selectionModel()->selectedRows(); !rows.isEmpty()) {
            last_selected_row_ = rows.front().row();
        }
    };
    connect(selectionModel(), &QItemSelectionModel::selectionChanged, this, [this, remember_selection] {
        if (selectionModel()->hasSelection()) {
            remember_selection();
            return;
        }
        // Defer re-selection to the event loop: owners remove rows one by one
        // while mutating their backing list, so selecting synchronously would
        // read half-updated state.
        if (!reselect_pending_) {
            reselect_pending_ = true;
            QMetaObject::invokeMethod(this, [this] {
                reselect_pending_ = false;
                if (model() && verticalHeader()->count() > 0) {
                    select_row_if_none_is(std::clamp(last_selected_row_, 0, verticalHeader()->count() - 1));
                }
            }, Qt::QueuedConnection);
        }
    });
    // Existing selections can move without selectionChanged. Update the fallback
    // position without creating a selection just because the user sorted.
    connect(model(), &QAbstractItemModel::layoutChanged, this, remember_selection);
    connect(model(), &QAbstractItemModel::rowsRemoved, this, remember_selection);
}

void FillColumnTable::mousePressEvent(QMouseEvent* event) {
    // Ignore clicks on empty viewport space so Qt does not clear the selection
    // or start a rubber-band drag from outside any row.
    if (keeps_a_row_ && verticalHeader()->count() > 0 && !indexAt(event->position().toPoint()).isValid()) {
        event->accept();
        return;
    }
    QTableView::mousePressEvent(event);
}

void FillColumnTable::setHorizontalHeader(QHeaderView* header) {
    // Reconnect sectionResized on the replacement header so the fill column
    // continues tracking column resizes.
    QTableView::setHorizontalHeader(header);
    connect(header, &QHeaderView::sectionResized, this, &FillColumnTable::on_section_resized);
    if (frozen_ != nullptr) {
        watch_sort_arrow(header);
        frozen_header_->raise();  // keep above the replacement header
        place_frozen_view();
    }
}

void FillColumnTable::resizeEvent(QResizeEvent* event) {
    QTableView::resizeEvent(event);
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

FillColumnTable::Drop FillColumnTable::drop_contents(const QDropEvent* event) const {
    if (!drops_allowed) return {};
    if (event->source() == this) return {selectionModel()->selectedRows(), {}};
    return {{}, dropped_files(event->mimeData())};
}

int FillColumnTable::insertion_row(QDropEvent* event) const {
    const int y = event->position().toPoint().y();
    const int row = rowAt(y);
    if (row < 0) {
        return y > 0 ? verticalHeader()->count() : 0;
    }
    const int middle = rowViewportPosition(row) + rowHeight(row) / 2;
    return y < middle ? row : row + 1;
}

void FillColumnTable::set_drop_line(std::optional<int> row) {
    if (row != drop_line_) {
        drop_line_ = row;
        viewport()->update();
        if (frozen_ != nullptr) {
            frozen_->viewport()->update();  // drop line spans the frozen columns too
        }
    }
}

void FillColumnTable::dragEnterEvent(QDragEnterEvent* event) {
    const auto drop = drop_contents(event);
    drag_action_ = Qt::IgnoreAction;
    if (!drop.rows.isEmpty()) drag_action_ = Qt::MoveAction;
    if (!drop.files.isEmpty()) drag_action_ = Qt::CopyAction;
    if (drag_action_ == Qt::IgnoreAction) {
        event->ignore();
        return;
    }
    event->setDropAction(drag_action_);
    event->accept();
}

void FillColumnTable::dragMoveEvent(QDragMoveEvent* event) {
    if (!drops_allowed || drag_action_ == Qt::IgnoreAction) {
        set_drop_line(std::nullopt);
        event->ignore();
        return;
    }
    set_drop_line(drag_action_ == Qt::MoveAction ? std::optional(insertion_row(event)) : std::nullopt);
    event->setDropAction(drag_action_);
    event->accept();
}

void FillColumnTable::dragLeaveEvent(QDragLeaveEvent* event) {
    drag_action_ = Qt::IgnoreAction;
    set_drop_line(std::nullopt);
    QTableView::dragLeaveEvent(event);
}

void FillColumnTable::dropEvent(QDropEvent* event) {
    set_drop_line(std::nullopt);
    drag_action_ = Qt::IgnoreAction;
    auto drop = drop_contents(event);
    if (drop.rows.isEmpty() && drop.files.isEmpty()) {
        event->ignore();
        return;
    }
    // Report CopyAction even for a reorder so Qt does not delete the moved rows itself.
    event->setDropAction(Qt::CopyAction);
    if (!drop.rows.isEmpty()) {
        if (event->dropAction() != Qt::CopyAction) {
            event->ignore();
            return;
        }
        QList<int> rows;
        for (const auto& index : std::as_const(drop.rows)) rows.append(index.row());
        std::sort(rows.begin(), rows.end());
        event->accept();
        emit rowsMoved(rows, insertion_row(event));
        return;
    }
    event->accept();
    // Emit queued after dropEvent returns: handlers may show a dialog (e.g.
    // "Already added"), which mispositions at the window corner if opened while
    // the OS drag-and-drop loop is still active (issue #202).
    QMetaObject::invokeMethod(this, [this, files = std::move(drop.files)] { emit filesDropped(files); },
                              Qt::QueuedConnection);
}

void FillColumnTable::paintEvent(QPaintEvent* event) {
    QTableView::paintEvent(event);
    paint_drop_line(viewport());
}

void FillColumnTable::paint_drop_line(QWidget* port) const {
    if (!drop_line_) {
        return;
    }
    int y = 0;
    if (*drop_line_ < verticalHeader()->count()) {
        y = rowViewportPosition(*drop_line_);
    } else if (verticalHeader()->count() > 0) {
        const int last = verticalHeader()->count() - 1;
        y = rowViewportPosition(last) + rowHeight(last) - 1;
    }
    QPainter painter(port);
    painter.setPen(QPen(palette().highlight().color(), 2));
    painter.drawLine(0, y, port->width(), y);
}

// Repaint the frozen overlay so its focus frame tracks the table's focus state.
void FillColumnTable::focusInEvent(QFocusEvent* event) {
    QTableView::focusInEvent(event);
    if (frozen_ != nullptr) {
        frozen_->viewport()->update();
    }
}

void FillColumnTable::focusOutEvent(QFocusEvent* event) {
    QTableView::focusOutEvent(event);
    if (frozen_ != nullptr) {
        frozen_->viewport()->update();
    }
}

void FillColumnTable::on_section_resized(int logical_index, int /*old_size*/, int new_size) {
    // Sync resized frozen columns to the overlay view and header, then reposition.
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
        fill_column_user_width_ = new_size;  // record user-dragged width of the fill column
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
        return;  // initialize once
    }
    frozen_count_ = count;
    auto* view = new FrozenColumnsView(*this);
    frozen_ = view;
    view->setObjectName(QStringLiteral("frozenColumns"));  // omits table border in VML Modern stylesheet
    view->horizontalHeader()->hide();                       // replaced by frozen_header_
    // Keep opaque like the main viewport so Qt can blit-scroll it.
    view->setAutoFillBackground(true);
    // Share the main table's model, selection model, and delegates.
    view->setModel(model());
    QItemSelectionModel* own_selection = view->selectionModel();
    view->setSelectionModel(selectionModel());
    delete own_selection;
    view->setItemDelegate(itemDelegate());
    for (int column = 0; column < horizontalHeader()->count(); ++column) {
        view->setItemDelegateForColumn(column, itemDelegateForColumn(column));  // e.g. RemoveMarkDelegate
    }
    view->setSelectionBehavior(selectionBehavior());
    view->setSelectionMode(selectionMode());
    view->setEditTriggers(NoEditTriggers);  // editing happens in the main table
    view->setWordWrap(wordWrap());
    view->setTextElideMode(textElideMode());
    view->setAlternatingRowColors(alternatingRowColors());
    view->setShowGrid(showGrid());
    view->setGridStyle(gridStyle());
    view->setVerticalScrollMode(verticalScrollMode());
    view->setAutoScroll(false);  // main table drives scrolling; frozen_ follows
    view->setFrameShape(QFrame::NoFrame);
    view->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    view->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    view->verticalHeader()->hide();
    // Forward keyboard focus to the main table while still painting the focus frame.
    view->setFocusPolicy(Qt::NoFocus);
    view->setFocusProxy(this);
    // Match hover tracking so delegates highlight rows under the pointer.
    view->viewport()->setAttribute(Qt::WA_Hover, viewport()->testAttribute(Qt::WA_Hover));
    view->viewport()->setMouseTracking(viewport()->hasMouseTracking());

    QHeaderView* header = horizontalHeader();
    auto* frozen_header = new FrozenHeader(*this, this);
    frozen_header_ = frozen_header;
    frozen_header->setObjectName(QStringLiteral("frozenHeader"));
    frozen_header->setModel(model());
    QItemSelectionModel* header_selection = frozen_header->selectionModel();
    frozen_header->setSelectionModel(selectionModel());  // needed for highlightSections
    delete header_selection;
    frozen_header->setSectionResizeMode(QHeaderView::Interactive);
    frozen_header->setStretchLastSection(false);
    frozen_header->setSectionsClickable(header->sectionsClickable());
    frozen_header->setHighlightSections(header->highlightSections());
    frozen_header->setDefaultAlignment(header->defaultAlignment());
    frozen_header->setMinimumSectionSize(header->minimumSectionSize());
    frozen_header->setContextMenuPolicy(header->contextMenuPolicy());
    // Mirror the leading column order and hide all non-frozen columns.
    for (QHeaderView* columns : {view->horizontalHeader(), static_cast<QHeaderView*>(frozen_header)}) {
        for (int visual = 0; visual < count && visual < header->count(); ++visual) {
            columns->moveSection(columns->visualIndex(header->logicalIndex(visual)), visual);
        }
        for (int column = 0; column < horizontalHeader()->count(); ++column) {
            columns->setSectionHidden(column, !is_frozen(column) || isColumnHidden(column));
            if (is_frozen(column)) {
                columns->resizeSection(column, columnWidth(column));
            }
        }
    }

    // Propagate column resizes from the frozen header back to the main table.
    connect(frozen_header, &QHeaderView::sectionResized, this, [this](int column, int, int size) {
        if (columnWidth(column) != size) {
            setColumnWidth(column, size);
        }
    });
    // Forward sort clicks and context menus from the frozen header to the main header.
    quick_clicks_count(frozen_header);
    connect(frozen_header, &QHeaderView::sectionClicked, this,
            [this](int column) { emit horizontalHeader()->sectionClicked(column); });
    connect(frozen_header, &QWidget::customContextMenuRequested, this, [this, frozen_header](const QPoint& position) {
        QHeaderView* own = horizontalHeader();
        emit own->customContextMenuRequested(own->mapFromGlobal(frozen_header->mapToGlobal(position)));
    });
    // Keep vertical scrolling and row heights synchronized with the main table.
    connect(verticalScrollBar(), &QAbstractSlider::valueChanged, view->verticalScrollBar(),
            &QAbstractSlider::setValue);
    connect(view->verticalScrollBar(), &QAbstractSlider::rangeChanged, this,
            [this] { frozen_->verticalScrollBar()->setValue(verticalScrollBar()->value()); });
    connect(verticalHeader(), &QHeaderView::sectionResized, this,
            [this](int row, int, int size) { frozen_->setRowHeight(row, size); });
    watch_sort_arrow(header);

    setHorizontalScrollMode(ScrollPerPixel);  // smooth scrolling underneath the frozen strip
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
    // Cap frozen width at 75% of the viewport so dragging the filename column
    // wide still leaves room to scroll other columns into view.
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
    // Snap back to the leading edge (also restores position after scrollContentsBy).
    frozen_->setGeometry(strip);
    const QRect heading(viewport()->x() + strip.x(), header->y(), strip.width(), header->height());
    frozen_header_->setGeometry(heading);
    // Keep row heights aligned with the main table's style and font metrics.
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
    return QTableView::indexAt(position);
}

QRect FillColumnTable::visualRect(const QModelIndex& index) const {
    if (frozen_ != nullptr && !frozen_->isHidden() && index.isValid() && is_frozen(index.column())) {
        return frozen_->visualRect(index).translated(frozen_offset());
    }
    return QTableView::visualRect(index);
}

void FillColumnTable::updateGeometries() {
    QTableView::updateGeometries();
    place_frozen_view();
}

void FillColumnTable::scrollContentsBy(int dx, int dy) {
    // Scrolling the viewport shifts child widgets with it; reposition frozen_
    // back to the leading strip immediately afterward.
    QTableView::scrollContentsBy(dx, dy);
    place_frozen_view();
}

void FillColumnTable::scrollTo(const QModelIndex& index, ScrollHint hint) {
    QScrollBar* bar = horizontalScrollBar();
    const int before = bar->value();
    const bool pinned = frozen_ && !frozen_->isHidden() && index.isValid() && index.model() == model() &&
                        is_frozen(index.column());
    // Qt would scroll to the leading edge and back. For an ordinary reveal,
    // a fully exposed cell on the same row gives Qt the same vertical target.
    if (pinned && before != 0 && hint == EnsureVisible && !isColumnHidden(index.column())) {
        const int edge = frozen_strip().width();
        const int port = viewport()->width();
        const auto* header = horizontalHeader();
        const int first = header->visualIndexAt(isRightToLeft() ? port - 1 - edge : edge);
        for (int visual = first; visual >= 0 && visual < header->count(); ++visual) {
            const int column = header->logicalIndex(visual);
            if (isColumnHidden(column)) continue;
            const int start = header->sectionPosition(column) - header->offset();
            if (start < edge) continue;
            if (columnWidth(column) > port - start) break;
            QTableView::scrollTo(index.siblingAtColumn(column), hint);
            return;
        }
    }
    QTableView::scrollTo(index, hint);
    if (frozen_ == nullptr || frozen_->isHidden() || !index.isValid()) {
        return;
    }
    if (pinned) {
        bar->setValue(before);  // frozen columns are always visible; only scroll vertically
        return;
    }
    // Ensure a non-frozen target cell is not obscured behind the frozen strip.
    const int position = horizontalHeader()->sectionPosition(index.column());
    const int strip_width = frozen_strip().width();
    if (position - bar->value() < strip_width) {
        bar->setValue(position - strip_width);
    }
}

void FillColumnTable::watch_sort_arrow(QHeaderView* header) {
    // Track sort indicator changes via both sortIndicatorChanged (which catches
    // indicator flips on hidden sections under frozen_header_ that do not trigger
    // a main-header repaint) and main-header paint events (which catch show/hide
    // toggles that have no dedicated signal).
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
    return QTableView::eventFilter(watched, event);
}

void MarkedCellDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    // Only selection can obscure a highlight. In all other rows let Qt
    // request the background once, together with the other paint roles.
    if (!(option.state & QStyle::State_Selected)) {
        QStyledItemDelegate::paint(painter, option, index);
        return;
    }
    const QVariant background = index.data(Qt::BackgroundRole);
    const QBrush brush = background.value<QBrush>();
    if (brush.style() == Qt::NoBrush || brush.color().alpha() == 0) {
        QStyledItemDelegate::paint(painter, option, index);
        return;
    }
    // Paint the cell unselected to preserve its highlight color, then draw the
    // selection color as top and bottom bands (tinting the whole cell turns
    // green highlights gray and red highlights purple).
    QStyleOptionViewItem unselected(option);
    unselected.state &= ~QStyle::State_Selected;
    QStyledItemDelegate::paint(painter, unselected, index);
    // Probe the actual rendered selection color by painting a blank selected
    // item onto an 8x8 offscreen buffer (capturing translucent stylesheet tints
    // over the base color). Clear focus flags so the focus rect does not tint
    // the sampled pixel (e.g. macOS Fusion).
    QStyleOptionViewItem blank(option);
    blank.state &= ~(QStyle::State_HasFocus | QStyle::State_KeyboardFocusChange);
    blank.text.clear();
    blank.icon = QIcon();
    blank.features = QStyleOptionViewItem::None;
    blank.backgroundBrush = QBrush();
    QImage probe(8, 8, QImage::Format_ARGB32_Premultiplied);
    probe.fill(option.palette.color(QPalette::Active, QPalette::Base));
    {
        QPainter probe_painter(&probe);
        // Windows 11 paints small items with a different selection color.
        // Keep the actual cell geometry and clip the result to its center.
        probe_painter.translate(QPoint(4, 4) - blank.rect.center());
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
    plain.state &= ~QStyle::State_HasFocus;  // focus frame belongs to the row, not the icon cell
    const QWidget* widget = option.widget;
    QStyle* style = widget != nullptr ? widget->style() : QApplication::style();
    style->drawControl(QStyle::CE_ItemViewItem, &plain, painter, widget);  // paint row background
    if (absent && absent(index)) {
        return;
    }
    const bool disabled = off && off(index);
    const bool hovered = !disabled && (option.state & QStyle::State_MouseOver) != 0;
    // Always use active Text color (even on selected rows, where HighlightedText
    // can clash with translucent selection tints), dimmed by alpha when disabled
    // because some themes' disabled text is too close to active text.
    QColor colour = option.palette.color(QPalette::Active, QPalette::Text);
    if (disabled) {
        colour.setAlphaF(0.35F);
    }
    QPen pen(colour);
    // Scale icon dimensions with the active text scale.
    const double scale = theme::text_scale();
    const int side = theme::scaled(mark);
    pen.setWidthF((hovered ? 2.2 : 1.2) * scale);
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    QColor tint = colour;
    tint.setAlphaF(0.16F);  // subtle circle fill on hover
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
    // Avoid measuring cell text (never drawn): measuring fallback glyphs like
    // "✕" (missing from Segoe UI) triggered a ~250 ms, ~20 MB system font scan.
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

void quick_clicks_count(QHeaderView* header) {
    QObject::connect(header, &QHeaderView::sectionDoubleClicked, header, [header](int column) {
        // Match QHeaderView's click behavior: flip order on the active column, else ascending.
        const bool reverse =
            header->sortIndicatorSection() == column && header->sortIndicatorOrder() == Qt::AscendingOrder;
        header->setSortIndicator(column, reverse ? Qt::DescendingOrder : Qt::AscendingOrder);
        emit header->sectionClicked(column);
    });
}

void make_read_only(QTableView* table) {
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->verticalHeader()->hide();
}

void fit_table_height(QTableWidget* table, int rows) {
    // Use sizeHint() rather than height() because the header may not be laid out yet.
    const QHeaderView* header = table->horizontalHeader();
    int height = (header->isHidden() ? 0 : header->sizeHint().height()) + 2 * table->frameWidth();
    for (int row = 0; row < std::min(rows, table->rowCount()); ++row) {
        height += table->rowHeight(row);
    }
    // Include the horizontal scrollbar height when active so it does not cover
    // the last row, and re-fit whenever the scrollbar range changes.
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

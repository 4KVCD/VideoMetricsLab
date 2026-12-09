#include "layout_widgets.h"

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


}  // namespace vml::app

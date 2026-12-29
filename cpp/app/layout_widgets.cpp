#include "layout_widgets.h"

#include <QSize>
#include <QTextDocument>
#include <QApplication>
#include <QFormLayout>
#include <QFrame>
#include <QLabel>
#include <QResizeEvent>
#include <QSizePolicy>
#include <QStyle>

#include <algorithm>
#include <utility>

#include "theme.h"

namespace vml::app {

void add_labelled_field(QFormLayout* form, const QString& title, QWidget* field) {
    auto* label = new QLabel(title);
    label->setBuddy(field);
    label->setToolTip(field->toolTip());
    form->addRow(label, field);
}

// ---------------------------------------------------------------- ScrollingPage

ScrollingPage::ScrollingPage(QWidget* page) {
    setWidget(page);
    setWidgetResizable(true);
    setFrameShape(QFrame::NoFrame);
    // Skip ScrollingPage itself in the Tab chain.
    setFocusPolicy(Qt::NoFocus);
    // Keep background transparent so the tab pane shows through.
    page->setAutoFillBackground(false);
    viewport()->setAutoFillBackground(false);
    connect(qApp, &QApplication::focusChanged, this, &ScrollingPage::show_focus);
}

ScrollingPage::~ScrollingPage() {
    // Destroying a focused child can emit focusChanged after this derived class has gone.
    disconnect(qApp, &QApplication::focusChanged, this, &ScrollingPage::show_focus);
}

void ScrollingPage::show_focus(QWidget* /*old*/, QWidget* now) {
    // Scroll newly focused child widgets into view (including focus arriving from the tab bar).
    // Uses zero extra margin so clicks near viewport edges do not cause jumps.
    QWidget* page = widget();
    if (now != nullptr && page != nullptr && page->isAncestorOf(now)) {
        const QPoint centre = now->mapTo(page, now->rect().center());
        ensureVisible(centre.x(), centre.y(), now->width() / 2, now->height() / 2);
    }
}

namespace {

// A separator's size, shown or hidden (a hidden widget's layout item says it is empty). It is one pixel wide within
// its style sheet's margins, and only its least size, not its hint, counts those.
QSize separator_size(const QLayoutItem* item) {
    const QWidget* line = item->widget();
    return line->sizeHint().expandedTo(line->minimumSizeHint()).boundedTo(line->maximumSize()).expandedTo(line->minimumSize());
}

}  // namespace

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

void FlowLayout::keep_with_next() { kept_with_next_.append(items_.back()); }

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
    kept_with_next_.removeAll(item);
    if (item == end_) {
        end_ = nullptr;
    }
    invalidate();
    return item;
}

int control_spacing(const QWidget* parent, Qt::Orientation axis) {
    const QStyle* style = parent ? parent->style() : QApplication::style();
    const auto metric = axis == Qt::Horizontal ? QStyle::PM_LayoutHorizontalSpacing : QStyle::PM_LayoutVerticalSpacing;
    if (const int pixels = style->pixelMetric(metric, nullptr, parent); pixels >= 0) {
        return pixels;
    }
    // A negative metric asks for control-specific spacing on macOS. Use one
    // representative pair for mixed groups so measurement and placement agree.
    const int gap = style->layoutSpacing(QSizePolicy::PushButton, QSizePolicy::PushButton, axis, nullptr, parent);
    return gap >= 0 ? gap : 6;
}

int FlowLayout::gap() const {
    const int set = spacing();
    return set >= 0 ? set : control_spacing(parentWidget(), Qt::Horizontal);
}

int FlowLayout::line_gap() const {
    return control_spacing(parentWidget(), Qt::Vertical);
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
    // Single-line preferred size.
    const int space = gap();
    int width = 0;
    int height = 0;
    for (const QLayoutItem* item : items_) {
        const bool is_separator = separators_.contains(item);  // Count even if hidden.
        if (!item->isEmpty() || is_separator) {
            const QSize hint = is_separator ? separator_size(item) : item->sizeHint();
            width += (width > 0 ? space : 0) + hint.width();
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
    std::vector<std::pair<QLayoutItem*, int>> line;
    int y = area.y();
    int x = 0;
    int line_height = 0;
    QLayoutItem* end_here = nullptr;
    int end_width = 0;
    const auto end_line = [&] {
        if (place) {
            int left = area.x();
            for (const auto& [item, width] : line) {
                // Respect LTR/RTL layout direction.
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
    // Defer placing each separator until the following item fits on the same line;
    // hide separators that would land at the start or end of a wrapped line.
    QLayoutItem* separator = nullptr;
    int separator_width = 0;
    const auto drop = [place](QLayoutItem* item) {
        if (place && item != nullptr && item->widget() != nullptr && !item->widget()->isHidden()) {
            item->widget()->hide();
        }
    };
    const auto width_of = [&area](const QLayoutItem* item) {
        return std::max(item->minimumSize().width(), std::min(item->sizeHint().width(), area.width()));
    };
    for (qsizetype index = 0; index < items_.size(); ++index) {
        QLayoutItem* item = items_.at(index);
        const bool is_separator = separators_.contains(item);
        if ((item->isEmpty() && !is_separator) || item == end_) {
            continue;
        }
        if (is_separator) {
            drop(separator);                            // Collapse consecutive separators.
            separator = line.empty() ? nullptr : item;  // Never start a line with a separator.
            separator_width = separator_size(item).width();
            if (separator == nullptr) {
                drop(item);
            }
            continue;
        }
        const int width = width_of(item);
        const int with_separator = separator != nullptr ? separator_width + space : 0;
        const int with_next = kept_with_next_.contains(item) && index + 1 < items_.size()
                                  ? space + width_of(items_.at(index + 1))
                                  : 0;
        if (!line.empty() && x + with_separator + space + width + with_next > area.width()) {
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
        line_height = std::max(line_height, item->sizeHint().height());
    }
    drop(separator);  // Never end a line with a separator.
    // Place the trailing `end_` group at the right edge of the last line (shrinking
    // down to its minimum width before wrapping to a new line).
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
    // WrapRow supplies its own size hints rather than delegating constraints to FlowLayout.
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
    // Notify parent layout if wrapping changed the row's required height.
    if (const int height = height_at(width()); height != fitted_height_) {
        fitted_height_ = height;
        updateGeometry();
    }
}


}  // namespace vml::app

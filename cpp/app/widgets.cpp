#include "widgets.h"

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QFont>
#include <QFontMetrics>
#include <QHelpEvent>
#include <QPalette>
#include <QSize>
#include <QToolTip>
#include <QWidgetAction>
#include <QTextDocument>
#include <QApplication>
#include <QComboBox>
#include <QCursor>
#include <QCoreApplication>
#include <QIcon>
#include <QImage>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPointer>
#include <QAccessibleWidget>
#include <QPainterPath>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QStyleOptionSlider>
#include <QScrollBar>
#include <QSizePolicy>
#include <QStyle>
#include <QStandardItemModel>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>

#include <algorithm>
#include <utility>

#include "app_dialog.h"
#include "i18n.h"
#include "theme.h"

namespace vml::app {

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

// ------------------------------------------------------------------ BandSlider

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
    // Compute the handle center X position matching the active QStyle.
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
    // Paint groove, tick marks, loop band, and handle in back-to-front order.
    QPainter painter(this);
    QStyleOptionSlider option;
    initStyleOption(&option);
    option.subControls = QStyle::SC_SliderGroove;
    style()->drawComplexControl(QStyle::CC_Slider, &option, &painter, this);
    const QRect groove = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderGroove, this);
    const QRect handle = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, this);
    if (marked) {
        // Draw at most one tick per pixel column to avoid overdraw on dense mark sets.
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

namespace {
// QAccessible factory honoring `vmlAccessibleRole` on custom-painted widgets.
QAccessibleInterface* role_factory(const QString& /*class_name*/, QObject* object) {
    auto* widget = qobject_cast<QWidget*>(object);
    const QVariant role = widget != nullptr ? widget->property("vmlAccessibleRole") : QVariant();
    return role.isValid() ? new QAccessibleWidget(widget, static_cast<QAccessible::Role>(role.toInt())) : nullptr;
}
}  // namespace

void set_accessible_role(QWidget* widget, QAccessible::Role role) {
    // Register once; Qt queries factories in reverse installation order.
    static const bool installed = [] {
        QAccessible::installFactory(role_factory);
        return true;
    }();
    (void)installed;
    widget->setProperty("vmlAccessibleRole", static_cast<int>(role));
}

namespace {

// Renders a play triangle or pause bars as a `size`x`size` pixmap at `ratio`.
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
        const qreal bar = s * 0.3;  // two vertical bars separated by one bar width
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
    // Repaint icon when palette, style, or font metrics change.
    if (event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange ||
        event->type() == QEvent::FontChange) {
        refresh();
    }
}

bool PlayPauseButton::event(QEvent* event) {
    // Re-render icon pixmaps when moving to a monitor with a different DPR.
    if (event->type() == QEvent::DevicePixelRatioChange) {
        refresh();
    }
    return QPushButton::event(event);
}

void PlayPauseButton::refresh() {
    setText(playing_ ? app::tr("Pause") : app::tr("Play"));
    // Match icon height to the font's capital letter height.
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

// Downgrades Qt::WheelFocus to Qt::StrongFocus so wheel-scrolling over a box
// does not focus it (Qt grants wheel focus before event filters run).
void no_wheel_focus(QWidget* widget) {
    if (widget->focusPolicy() == Qt::WheelFocus &&
        (is_value_box(widget) || is_value_box(widget->parentWidget()))) {
        widget->setFocusPolicy(Qt::StrongFocus);
    }
}

// The window `pressed` is in; for a combo box's open list, a window of its own, the combo box's.
const QWidget* window_of(const QWidget* pressed) {
    const QWidget* window = pressed->window();
    const auto* combo = qobject_cast<const QComboBox*>(window->parentWidget());
    return combo != nullptr ? combo->window() : window;
}

// Takes the focus off the window's value box when the mouse is pressed on `pressed` at `at` (global), away from the box.
void leave_value_box(const QWidget& pressed, const QPoint& at) {
    const auto holds = [&at](const QWidget* widget) { return widget->rect().contains(widget->mapFromGlobal(at)); };
    const QWidget* window = window_of(&pressed);
    QWidget* box = window->focusWidget();
    const bool in_its_list = window != pressed.window() && holds(pressed.window());
    if (!is_value_box(box) || holds(box) || in_its_list) {
        return;
    }
    // Once this press has been handled: a click that closes the box's list goes to the list alone (always on a Mac),
    // which then gives the focus back to the box, and what was clicked may take the focus itself.
    QTimer::singleShot(0, box, [box] {
        if (box->window()->focusWidget() == box) {
            box->clearFocus();
        }
    });
}

}  // namespace

ValueBoxGuard::ValueBoxGuard(QObject* parent) : QObject(parent) { QCoreApplication::instance()->installEventFilter(this); }

bool ValueBoxGuard::eventFilter(QObject* watched, QEvent* event) {
    // Every event in the app passes here: the type, the cheapest test, first.
    switch (event->type()) {
    case QEvent::Wheel:
        if (is_value_box(watched)) {
            event->ignore();  // Passed on to the page around it.
            return true;
        }
        break;
    case QEvent::Polish:  // Before a widget is first shown.
        if (watched->isWidgetType()) {
            no_wheel_focus(static_cast<QWidget*>(watched));
        }
        break;
    case QEvent::MouseButtonPress:
        if (watched->isWidgetType()) {
            leave_value_box(*static_cast<QWidget*>(watched),
                            static_cast<QMouseEvent*>(event)->globalPosition().toPoint());
        }
        break;
    default:
        break;
    }
    return false;
}

// Plain-text tooltips longer than this character count are wrapped as rich text.
constexpr int tool_tip_line = 70;

QIcon info_icon(const QColor& colour, qreal ratio) {
    const int size = theme::scaled(16);
    const qreal scale = size / 16.0;
    QPixmap pixmap(QSize(size, size) * ratio);
    pixmap.setDevicePixelRatio(ratio);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    QPen pen(colour);
    pen.setWidthF(1.3 * scale);
    painter.setPen(pen);
    painter.drawEllipse(QRectF(scale, scale, size - 2.0 * scale, size - 2.0 * scale));
    pen.setWidthF(1.6 * scale);
    pen.setCapStyle(Qt::RoundCap);
    painter.setPen(pen);
    painter.drawLine(QPointF(size / 2.0, 7.0 * scale), QPointF(size / 2.0, 11.5 * scale));
    painter.drawPoint(QPointF(size / 2.0, 4.6 * scale));
    painter.end();
    return QIcon(pixmap);
}

QString wrapped_tool_tip(const QString& text) {
    if (text.size() <= tool_tip_line || Qt::mightBeRichText(text)) {
        return text;
    }
    return Qt::convertFromPlainText(text, Qt::WhiteSpaceNormal);
}

WrapLongToolTips::WrapLongToolTips(QObject* parent) : QObject(parent) {
    QCoreApplication::instance()->installEventFilter(this);
}

bool WrapLongToolTips::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::ToolTipChange) {
        // Rewrite long plain widget tooltips as rich text (skipped once already rich).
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
        // Intercept item-view tooltips to wrap long plain-text ToolTipRole entries.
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
            return false;  // let the view show it normally
        }
        QToolTip::showText(help->globalPos(), wrapped, viewport, view->visualRect(index));
        return true;
    }
    return false;
}

// ------------------------------------------------------------ Refused entries

namespace {

// Slightly smaller font (12/13) for refusal notes beside disabled entries (#239).
QFont note_font(QFont font) {
    if (font.pointSizeF() > 0) {
        font.setPointSizeF(font.pointSizeF() * 12.0 / 13.0);
    } else if (font.pixelSize() > 0) {
        font.setPixelSize(std::max(1, font.pixelSize() * 12 / 13));
    }
    return font;
}

// Spacing and padding constants matching style_sheet.cpp (at 100% text scale).
constexpr int note_gap = 12;
constexpr int list_item_padding = 6;     // QComboBox QAbstractItemView::item
constexpr int menu_item_left = 20;       // QMenu::item padding: 5px 24px 5px 20px
constexpr int menu_item_right = 24;
constexpr int menu_item_height_padding = 10;

QColor note_colour() { return theme::modern_colour("text_muted", theme::is_dark()); }

// Custom widget for disabled QMenu entries with a right-aligned refusal note.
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
    // Expose the refusal reason to screen readers alongside the item label.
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

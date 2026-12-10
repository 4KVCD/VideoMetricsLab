#include "widgets.h"

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QFont>
#include <QFontMetrics>
#include <QHelpEvent>
#include <QPalette>
#include <QSize>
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

// ------------------------------------------------------------------ -BandSlider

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

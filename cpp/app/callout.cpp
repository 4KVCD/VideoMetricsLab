#include "callout.h"

#include "theme.h"
#include "widgets.h"

#include <QAbstractButton>
#include <QAccessible>
#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QScreen>
#include <QStringList>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>

namespace vml::app {

namespace {

QPointer<Callout>& open_callout() {
    static QPointer<Callout> callout;
    return callout;
}

// Layout metrics in logical pixels at 100% scale (scaled via theme::scaled).
constexpr int shadow = 8;    // Margin around the card for drop shadow
constexpr int arrow = 7;     // Pointer triangle height
constexpr int radius = 6;    // Card corner radius
constexpr int pad_x = 14;    // Horizontal card padding
constexpr int pad_y = 12;    // Vertical card padding
constexpr int icon = 16;     // Sign diameter
constexpr int icon_gap = 8;  // Gap between icon and text

QColor modern(const char* name) { return theme::modern_colour(name, theme::is_dark()); }

// Inserts zero-width spaces into words wider than `width` (e.g. long filenames) so QLabel can wrap them.
QString breakable(const QString& text, const QFontMetrics& metrics, int width) {
    QString out;
    const QStringList words = text.split(QLatin1Char(' '));
    for (qsizetype i = 0; i < words.size(); ++i) {
        const QString& word = words[i];
        if (i > 0) {
            out += QLatin1Char(' ');
        }
        if (metrics.horizontalAdvance(word) <= width) {
            out += word;
            continue;
        }
        for (qsizetype c = 0; c < word.size(); ++c) {
            if (c > 0 && c % 8 == 0) {
                out += QChar(0x200B);
            }
            out += word[c];
        }
    }
    return out;
}

// Click-through overlay drawing an accent-coloured focus ring around a widget (or sub-rect)
// while a Callout is open; tracks moves, resizes, and visibility via event filters.
class OutlineMark : public QWidget {
public:
    // `outside`: pixels to expand past the target rect (0 draws flush inside).
    OutlineMark(QWidget* target, std::function<QRect()> area, int outside)
        : QWidget(target->window()), target_(target), area_(std::move(area)), outside_(outside) {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setAttribute(Qt::WA_NoSystemBackground);
        setFocusPolicy(Qt::NoFocus);
        target->installEventFilter(this);
        target->window()->installEventFilter(this);
        follow();
    }

protected:
    bool eventFilter(QObject* /*watched*/, QEvent* event) override {
        switch (event->type()) {
        case QEvent::Move:
        case QEvent::Resize:
        case QEvent::Show:
        case QEvent::Hide:
        case QEvent::LayoutRequest:
            follow();
            break;
        default:
            break;
        }
        return false;
    }

    void paintEvent(QPaintEvent* /*event*/) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(theme::accent_shown(), 2));
        painter.setBrush(Qt::NoBrush);
        painter.drawRoundedRect(QRectF(rect()).adjusted(1, 1, -1, -1), 4, 4);
    }

private:
    void follow() {
        if (target_ == nullptr || !target_->isVisible()) {
            hide();
            return;
        }
        QRect area = area_ ? area_().intersected(target_->rect()) : target_->rect();
        if (area.isEmpty()) {
            hide();
            return;
        }
        area.moveTopLeft(target_->mapTo(window(), area.topLeft()));
        setGeometry(area.adjusted(-outside_, -outside_, outside_, outside_));
        raise();
        show();
    }

    QPointer<QWidget> target_;
    std::function<QRect()> area_;
    int outside_;
};

}  // namespace

Callout::Callout(QWidget* anchor, const QString& title, const QString& text, std::optional<Action> action, Sign sign)
    : PopupPanel(anchor->window()), anchor_(anchor), sign_(sign) {
    setAttribute(Qt::WA_DeleteOnClose);
    setAttribute(Qt::WA_TranslucentBackground);  // Allows arrow and custom shadow outside card bounds
    setWindowFlag(Qt::FramelessWindowHint);
    setWindowFlag(Qt::NoDropShadowWindowHint);  // Suppress native rectangular shadow; we paint our own
    setFrameShape(QFrame::NoFrame);
    // Announce as an alert message to screen readers.
    set_accessible_role(this, QAccessible::AlertMessage);
    setAccessibleName(title);
    setAccessibleDescription(text);

    const int text_width = fontMetrics().averageCharWidth() * 52;
    title_ = new QLabel;
    title_->setObjectName("calloutTitle");
    title_->setWordWrap(true);
    title_->setFixedWidth(text_width);
    QFont bold = title_->font();
    bold.setWeight(QFont::DemiBold);
    title_->setText(breakable(title, QFontMetrics(bold), text_width));
    title_->setAccessibleName(title);
    text_ = new QLabel(breakable(text, fontMetrics(), text_width));
    text_->setObjectName("calloutText");
    text_->setWordWrap(true);
    text_->setFixedWidth(text_width);
    text_->setAccessibleName(text);
    auto* lines = new QVBoxLayout;
    lines->setSpacing(theme::scaled(4));
    lines->addWidget(title_);
    lines->addWidget(text_);
    if (action) {
        button_ = new QPushButton(action->label);
        button_->setObjectName("calloutAction");
        run_ = std::move(action->run);
        connect(button_, &QPushButton::clicked, this, [this] {
            // Close the popup before running the action so any dialog/panel it opens isn't underneath.
            QWidget* context = anchor_ != nullptr ? anchor_->window() : nullptr;
            std::function<void()> run = run_;
            close();
            if (run && context != nullptr) {
                QTimer::singleShot(0, context, run);
            }
        });
        auto* buttons = new QHBoxLayout;
        buttons->setContentsMargins(0, theme::scaled(4), 0, 0);
        buttons->addStretch(1);
        buttons->addWidget(button_);
        lines->addLayout(buttons);
    }
    auto* layout = new QVBoxLayout(this);
    layout->setSizeConstraint(QLayout::SetFixedSize);
    layout->addLayout(lines);
    apply_colours();
}

Callout* Callout::open(QWidget* anchor, const QString& title, const QString& text, std::optional<Action> action,
                       std::vector<Outlined> outlined, Sign sign) {
    if (Callout* last = open_callout()) {
        last->close();
    }
    auto* callout = new Callout(anchor, title, text, std::move(action), sign);
    open_callout() = callout;
    // Outline the anchor slightly outside its border, and related controls outside (or inside sub-rects).
    callout->outlines_.emplace_back(new OutlineMark(anchor, {}, theme::scaled(1)));
    for (Outlined& mark : outlined) {
        if (mark.widget != nullptr) {
            const int outside = mark.area ? 0 : theme::scaled(3);
            callout->outlines_.emplace_back(new OutlineMark(mark.widget, std::move(mark.area), outside));
        }
    }
    // The keys go to the popup as it opens: to its button, or to it.
    if (callout->button_ != nullptr) {
        callout->button_->setFocus();
    } else {
        callout->setFocusPolicy(Qt::StrongFocus);
        callout->setFocus();
    }
    callout->place();
    callout->show();
    callout->raise();
    QAccessibleAnnouncementEvent announcement(callout, title + QStringLiteral(". ") + text);
    QAccessible::updateAccessibility(&announcement);
    return callout;
}

Callout* Callout::current() { return open_callout(); }

QString Callout::title() const { return accessibleName(); }

QString Callout::text() const { return accessibleDescription(); }

std::vector<QWidget*> Callout::outlines() const {
    std::vector<QWidget*> marks;
    for (const QPointer<QWidget>& mark : outlines_) {
        if (mark != nullptr) {
            marks.push_back(mark);
        }
    }
    return marks;
}

void Callout::apply_colours() {
    title_->setStyleSheet(QStringLiteral("color: %1; font-weight: 600;").arg(modern("text").name()));
    text_->setStyleSheet(QStringLiteral("color: %1;").arg(modern("text_soft").name()));
}

void Callout::place() {
    const int margin = theme::scaled(shadow);
    const int tip = theme::scaled(arrow);
    const int left = margin + theme::scaled(pad_x) + theme::scaled(icon) + theme::scaled(icon_gap);
    const auto set_margins = [&] {
        layout()->setContentsMargins(left, margin + theme::scaled(pad_y) + (below_ ? tip : 0),
                                     margin + theme::scaled(pad_x), margin + theme::scaled(pad_y) + (below_ ? 0 : tip));
        layout()->activate();
        adjustSize();
    };
    below_ = false;
    set_margins();
    if (anchor_ == nullptr) {
        return;
    }
    const QPoint anchor_at = anchor_->mapToGlobal(QPoint(0, 0));
    const QRect room = anchor_->screen() != nullptr ? anchor_->screen()->availableGeometry() : QRect();
    const int gap = theme::scaled(2);
    // Place above the anchor, flipping below if there isn't room on screen.
    QPoint at(anchor_at.x() - margin, anchor_at.y() - gap - (height() - margin));
    if (room.isValid() && at.y() + margin < room.top()) {
        below_ = true;
        set_margins();
        at.setY(anchor_at.y() + anchor_->height() + gap - margin);
    }
    if (room.isValid()) {
        // Inside the window's right edge too, shadow and all, for an anchor near it.
        const QWidget* window = anchor_->window();
        const int window_right = window->mapToGlobal(window->rect().bottomRight()).x();
        const int leftmost = room.left() - margin;
        const int rightmost = std::min(room.right() + margin, window_right) + 1 - width();
        at.setX(std::clamp(at.x(), leftmost, std::max(leftmost, rightmost)));
    }
    // Aim the arrow near the anchor's leading edge, clamped to the card's straight edge.
    const int point = anchor_at.x() + std::min(anchor_->width() / 2, theme::scaled(36)) - at.x();
    const int inset = margin + theme::scaled(radius) + tip;
    arrow_x_ = std::clamp(point, inset, std::max(inset, width() - inset));
    move(at);
}

QPainterPath Callout::shape() const {
    const int margin = theme::scaled(shadow);
    const int tip = theme::scaled(arrow);
    const QRectF card =
        QRectF(rect()).adjusted(margin, margin + (below_ ? tip : 0), -margin, -margin - (below_ ? 0 : tip));
    QPainterPath path;
    path.addRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), theme::scaled(radius), theme::scaled(radius));
    QPainterPath pointer;
    const qreal x = arrow_x_ + 0.5;
    if (below_) {
        const qreal base = card.top() + 1;
        pointer.moveTo(x - tip, base);
        pointer.lineTo(x, base - tip);
        pointer.lineTo(x + tip, base);
    } else {
        const qreal base = card.bottom() - 1;
        pointer.moveTo(x - tip, base);
        pointer.lineTo(x, base + tip);
        pointer.lineTo(x + tip, base);
    }
    pointer.closeSubpath();
    return path.united(pointer).simplified();
}

void Callout::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    const QPainterPath card = shape();
    // Soft multi-pass drop shadow slightly below the card.
    const int margin = theme::scaled(shadow);
    const qreal depth = theme::is_dark() ? 0.10 : 0.05;
    for (int i = margin; i >= 1; --i) {
        QColor ink(0, 0, 0);
        ink.setAlphaF(static_cast<float>(depth * (1.0 - static_cast<double>(i) / (margin + 1))));
        painter.setPen(QPen(ink, i * 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(card.translated(0, theme::scaled(3)));
    }
    painter.setPen(QPen(modern("border_strong"), 1));
    painter.setBrush(modern("raised"));
    painter.drawPath(card);
    paint_sign(painter);
}

// Accent-coloured "!" or "i" in a circle beside the first title line.
void Callout::paint_sign(QPainter& painter) const {
    const QColor accent = theme::accent_shown();
    const qreal size = theme::scaled(icon);
    const qreal line_height = title_->fontMetrics().height();
    const QRectF ring(theme::scaled(shadow) + theme::scaled(pad_x),
                      title_->geometry().top() + (line_height - size) / 2, size, size);
    const qreal stroke = std::max(1.5, size / 10.5);
    painter.setPen(QPen(accent, stroke, Qt::SolidLine, Qt::RoundCap));
    painter.setBrush(Qt::NoBrush);
    painter.drawEllipse(ring.adjusted(stroke / 2 + 0.5, stroke / 2 + 0.5, -stroke / 2 - 0.5, -stroke / 2 - 0.5));
    const qreal cx = ring.center().x();
    // The "i" is the "!" upside down.
    const auto at_height = [&](double share) {
        return QPointF(cx, ring.top() + size * (sign_ == Sign::information ? 1.0 - share : share));
    };
    painter.drawLine(at_height(0.28), at_height(0.56));
    painter.drawPoint(at_height(0.71));
}

void Callout::changeEvent(QEvent* event) {
    PopupPanel::changeEvent(event);
    if (event->type() == QEvent::StyleChange || event->type() == QEvent::PaletteChange) {
        if (title_ != nullptr) {
            apply_colours();
        }
        update();
    }
}

void Callout::hideEvent(QHideEvent* event) {
    PopupPanel::hideEvent(event);
    for (const QPointer<QWidget>& mark : outlines_) {
        if (mark != nullptr) {
            mark->deleteLater();
        }
    }
    outlines_.clear();
}

void Callout::keyPressEvent(QKeyEvent* event) {
    if (button_ != nullptr && (event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter)) {
        button_->click();
        return;
    }
    PopupPanel::keyPressEvent(event);
}

void Callout::mousePressEvent(QMouseEvent* event) {
    const bool on_anchor = takes_press_on(anchor_, *event);
    PopupPanel::mousePressEvent(event);  // Closes on a press outside.
    if (auto* button = qobject_cast<QAbstractButton*>(anchor_.data()); on_anchor && button != nullptr) {
        QTimer::singleShot(0, button, &QAbstractButton::click);  // Once closed: it may open a panel of its own.
    }
}

}  // namespace vml::app

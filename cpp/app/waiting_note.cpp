#include "waiting_note.h"

#include "theme.h"
#include "widgets.h"

#include <QAccessible>
#include <QEvent>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QTimer>

#include <algorithm>

namespace vml::app {

namespace {

constexpr int ring = 14;  // the ring's size, at 100 % text size (theme::scaled)

}  // namespace

WaitingNote::WaitingNote(QWidget* parent) : QWidget(parent), label_(new QLabel), turn_(new QTimer(this)) {
    setObjectName("waitingNote");
    // A status line, said as it changes (show_text).
    set_accessible_role(this, QAccessible::StatusBar);
    label_->setTextFormat(Qt::PlainText);
    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(theme::scaled(10) + theme::scaled(ring) + theme::scaled(8), theme::scaled(4),
                               theme::scaled(10), theme::scaled(4));
    layout->addWidget(label_);
    turn_->setInterval(80);
    connect(turn_, &QTimer::timeout, this, [this] {
        angle_ = (angle_ + 30) % 360;
        update(QRect(0, 0, theme::scaled(10) + theme::scaled(ring) + 2, height()));
    });
    apply_colours();
    hide();
}

void WaitingNote::show_text(const QString& text) {
    const bool appearing = isHidden();
    if (!appearing && text == label_->text()) {
        return;
    }
    label_->setText(text);
    setAccessibleName(text);
    show();
    QAccessibleAnnouncementEvent announcement(this, text);
    QAccessible::updateAccessibility(&announcement);
}

QString WaitingNote::text() const { return label_->text(); }

void WaitingNote::apply_colours() {
    label_->setStyleSheet(
        QStringLiteral("color: %1;").arg(theme::modern_colour("text", theme::is_dark()).name()));
}

void WaitingNote::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if (event->type() == QEvent::StyleChange || event->type() == QEvent::PaletteChange) {
        apply_colours();
        update();
    }
}

void WaitingNote::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    turn_->start();
}

void WaitingNote::hideEvent(QHideEvent* event) {
    QWidget::hideEvent(event);
    turn_->stop();
}

void WaitingNote::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    // The strip: the accent, faint, over what is behind it (the mockup's tint).
    QColor tint = theme::accent_shown();
    tint.setAlphaF(theme::is_dark() ? 0.14f : 0.12f);
    painter.setPen(Qt::NoPen);
    painter.setBrush(tint);
    painter.drawRoundedRect(QRectF(rect()), theme::scaled(4), theme::scaled(4));
    // The ring: its track in the border colour, a quarter of it in the accent, turning.
    const qreal size = theme::scaled(ring);
    const qreal line = std::max(2.0, size / 7.0);
    const QRectF box(theme::scaled(10) + line / 2, (height() - size) / 2 + line / 2, size - line, size - line);
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(theme::modern_colour("border_strong", theme::is_dark()), line));
    painter.drawEllipse(box);
    painter.setPen(QPen(theme::accent_shown(), line, Qt::SolidLine, Qt::RoundCap));
    painter.drawArc(box, (90 - angle_) * 16, -90 * 16);
}

}  // namespace vml::app

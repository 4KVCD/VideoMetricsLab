#include "progress_panel.h"

#include "theme.h"
#include "widgets.h"

#include <QAbstractTextDocumentLayout>
#include <QApplication>
#include <QFocusEvent>
#include <QKeyEvent>
#include <QPainter>
#include <QPalette>
#include <QScreen>
#include <QTextDocument>
#include <QTextDocumentFragment>
#include <QTimer>

#include <algorithm>
#include <cmath>

namespace vml::app {

ProgressPanel::ProgressPanel(QWidget* anchor)
    : QFrame(anchor, Qt::ToolTip | Qt::FramelessWindowHint), anchor_(anchor), document_(new QTextDocument(this)),
      closing_(new QTimer(this)) {
    // As Add/remove metrics' panel (MetricsPanel): a card of the theme.
    setFrameShape(QFrame::StyledPanel);
    setFrameShadow(QFrame::Raised);
    setAutoFillBackground(true);
    theme::set_role(this, "card");
    setAttribute(Qt::WA_ShowWithoutActivating);
    set_accessible_role(this, QAccessible::ToolTip);
    document_->setDocumentMargin(0);
    closing_->setSingleShot(true);
    closing_->setInterval(close_delay_ms);
    connect(closing_, &QTimer::timeout, this, [this] { close_unless_wanted(); });
    anchor->installEventFilter(this);
}

void ProgressPanel::set_text(const QString& html) {
    if (html == html_) {
        return;
    }
    html_ = html;
    laid_out_ = false;
    const QString plain = QTextDocumentFragment::fromHtml(html).toPlainText();
    setAccessibleDescription(plain);
    if (anchor_ != nullptr) {
        anchor_->setAccessibleDescription(plain);  // what the tooltip gave a screen reader
    }
    if (isVisible()) {
        lay_out();
        update();
    }
}

void ProgressPanel::open() {
    closing_->stop();
    if (anchor_ == nullptr || !anchor_->isVisible()) {
        return;
    }
    if (opening) {
        opening();
    }
    lay_out();
    show();
    raise();
}

int ProgressPanel::padding() const { return frameWidth() + theme::scaled(10); }

void ProgressPanel::lay_out() {
    ensurePolished();  // the card's border and the text size, before measuring
    if (!laid_out_) {
        document_->setDefaultFont(font());
        document_->setHtml(html_);
        laid_out_ = true;
    }
    const QScreen* screen = anchor_ != nullptr ? anchor_->screen() : this->screen();
    const QRect room = screen != nullptr ? screen->availableGeometry() : QRect(0, 0, 1920, 1080);
    const int pad = padding();
    // Lines kept whole (white-space:pre: the queue's line, names, progress)
    // as wide as they are; a paragraph that wraps (a failure's reason) at
    // about 80 characters, as Qt's tooltip wrapped it. Never wider than the
    // screen.
    const int widest = std::max(1, room.width() - 2 * pad);
    document_->setTextWidth(std::min(widest, fontMetrics().averageCharWidth() * 80));
    const int width = std::min(widest, static_cast<int>(std::ceil(document_->idealWidth())));
    document_->setTextWidth(width);
    const int height = static_cast<int>(std::ceil(document_->size().height()));
    resize(width + 2 * pad, height + 2 * pad);
    // Its right edge under the button's, as the Export panel opens under
    // its button; on screen, and above the button where there is no room
    // below.
    if (anchor_ == nullptr) {
        return;
    }
    QPoint at = anchor_->mapToGlobal(QPoint(anchor_->width() - this->width(), anchor_->height() + 2));
    at.setX(std::clamp(at.x(), room.left(), std::max(room.left(), room.right() + 1 - this->width())));
    if (at.y() + this->height() > room.bottom() + 1) {
        at.setY(anchor_->mapToGlobal(QPoint(0, 0)).y() - this->height() - 2);
    }
    move(at);
}

void ProgressPanel::paintEvent(QPaintEvent* event) {
    QFrame::paintEvent(event);
    QPainter painter(this);
    const int pad = padding();
    painter.translate(pad, pad);
    QAbstractTextDocumentLayout::PaintContext context;
    context.palette = palette();
    context.palette.setColor(QPalette::Text, palette().color(QPalette::WindowText));
    context.clip = QRectF(0, 0, width() - 2 * pad, height() - 2 * pad);
    document_->documentLayout()->draw(&painter, context);
}

void ProgressPanel::close_unless_wanted() {
    const bool focused = by_focus_ && anchor_ != nullptr && anchor_->hasFocus();
    if ((anchor_ != nullptr && anchor_->underMouse()) || underMouse() || focused) {
        return;
    }
    hide();
}

bool ProgressPanel::event(QEvent* event) {
    switch (event->type()) {
    case QEvent::Enter:
        closing_->stop();
        break;
    case QEvent::Leave:
        closing_->start();
        break;
    case QEvent::FontChange:
    case QEvent::StyleChange:
        laid_out_ = false;  // a new text size or theme: measured again
        if (isVisible()) {
            lay_out();
        }
        break;
    default:
        break;
    }
    return QFrame::event(event);
}

bool ProgressPanel::eventFilter(QObject* watched, QEvent* event) {
    if (watched == anchor_) {
        switch (event->type()) {
        case QEvent::ToolTip:
            open();
            return true;  // never Qt's tooltip
        case QEvent::Enter:
            closing_->stop();
            break;
        case QEvent::Leave:
            if (isVisible()) {
                closing_->start();
            }
            break;
        case QEvent::FocusIn: {
            const Qt::FocusReason reason = static_cast<QFocusEvent*>(event)->reason();
            if (reason == Qt::TabFocusReason || reason == Qt::BacktabFocusReason) {
                by_focus_ = true;
                open();
            }
            break;
        }
        case QEvent::FocusOut:
            if (by_focus_ && isVisible()) {
                by_focus_ = false;
                close_unless_wanted();
            }
            break;
        case QEvent::Hide:
            hide();
            break;
        default:
            break;
        }
        return false;
    }
    // While open (installed on the application): Esc, a press elsewhere, the
    // window minimized or hidden.
    switch (event->type()) {
    case QEvent::ShortcutOverride:
    case QEvent::KeyPress:
        if (static_cast<QKeyEvent*>(event)->key() == Qt::Key_Escape) {
            if (event->type() == QEvent::ShortcutOverride) {
                event->accept();  // the key is the panel's, not a shortcut's
            } else {
                hide();
            }
            return true;
        }
        break;
    case QEvent::MouseButtonPress:
    case QEvent::MouseButtonDblClick:
    case QEvent::NonClientAreaMouseButtonPress: {
        auto* widget = qobject_cast<QWidget*>(watched);
        const bool ours = widget == this || isAncestorOf(widget) ||
                          (anchor_ != nullptr && (widget == anchor_ || anchor_->isAncestorOf(widget)));
        if (widget != nullptr && !ours) {
            hide();
        }
        break;
    }
    case QEvent::WindowStateChange:
    case QEvent::Hide:
        if (anchor_ != nullptr && watched == anchor_->window() &&
            (event->type() == QEvent::Hide || anchor_->window()->isMinimized())) {
            hide();
        }
        break;
    default:
        break;
    }
    return false;
}

void ProgressPanel::showEvent(QShowEvent* event) {
    QFrame::showEvent(event);
    qApp->installEventFilter(this);
}

void ProgressPanel::hideEvent(QHideEvent* event) {
    QFrame::hideEvent(event);
    qApp->removeEventFilter(this);
    closing_->stop();
    by_focus_ = false;
}

}  // namespace vml::app

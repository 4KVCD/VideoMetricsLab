#include "progress_panel.h"

#include "theme.h"
#include "widgets.h"

#include <QAbstractTextDocumentLayout>
#include <QApplication>
#include <QFocusEvent>
#include <QKeyEvent>
#include <QPainter>
#include <QPaintEvent>
#include <QPalette>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QTextDocument>
#include <QTextDocumentFragment>
#include <QTimer>

#include <algorithm>
#include <cmath>

namespace vml::app {

namespace {

// Keep the card's palette and the exact text measurements used to size it.
// The scroll area moves this widget and clips painting to the visible lines.
class ProgressText final : public QWidget {
public:
    explicit ProgressText(QTextDocument& document) : document_(document) {}

protected:
    void paintEvent(QPaintEvent* event) override {
        QPainter painter(this);
        QAbstractTextDocumentLayout::PaintContext context;
        context.palette = palette();
        context.palette.setColor(QPalette::Text, palette().color(QPalette::WindowText));
        context.clip = event->rect();
        document_.documentLayout()->draw(&painter, context);
    }

private:
    QTextDocument& document_;
};

}  // namespace

ProgressPanel::ProgressPanel(QWidget* anchor)
    : QFrame(anchor, Qt::ToolTip | Qt::FramelessWindowHint), anchor_(anchor), scroll_(new QScrollArea(this)),
      document_(new QTextDocument(this)), closing_(new QTimer(this)) {
    // Style as a themed card matching MetricsPanel.
    setFrameShape(QFrame::StyledPanel);
    setFrameShadow(QFrame::Raised);
    setAutoFillBackground(true);
    theme::set_role(this, "card");
    setAttribute(Qt::WA_ShowWithoutActivating);
    set_accessible_role(this, QAccessible::ToolTip);
    document_->setDocumentMargin(0);
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setFocusPolicy(Qt::NoFocus);
    scroll_->verticalScrollBar()->setFocusPolicy(Qt::NoFocus);
    scroll_->horizontalScrollBar()->setFocusPolicy(Qt::NoFocus);
    scroll_->setWidget(new ProgressText(*document_));
    scroll_->widget()->setAutoFillBackground(false);
    scroll_->viewport()->setAutoFillBackground(false);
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
        anchor_->setAccessibleDescription(plain);  // Mirror tooltip text for screen readers.
    }
    if (isVisible()) {
        lay_out();
        scroll_->widget()->update();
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
    if (!isVisible()) {
        scroll_->verticalScrollBar()->setValue(0);
        scroll_->horizontalScrollBar()->setValue(0);
    }
    show();
    raise();
}

void ProgressPanel::lay_out() {
    ensurePolished();  // Apply stylesheet border and font before measuring.
    if (!laid_out_) {
        document_->setDefaultFont(font());
        document_->setHtml(html_);
        laid_out_ = true;
    }
    if (!anchor_) return;
    const QScreen* screen = anchor_->screen();
    const QRect room = screen != nullptr ? screen->availableGeometry() : QRect(0, 0, 1920, 1080);
    const int pad = frameWidth() + theme::scaled(10);
    // Wrap flowing paragraphs at ~80 chars while letting preformatted lines expand up to screen width.
    const int widest = std::max(1, room.width() - 2 * pad);
    document_->setTextWidth(std::min(widest, fontMetrics().averageCharWidth() * 80));
    const int width = std::min(widest, static_cast<int>(std::ceil(document_->idealWidth())));
    document_->setTextWidth(width);
    // Preformatted names can exceed the wrapping width.
    const QSizeF size = document_->size();
    const QSize text(qCeil(size.width()), qCeil(size.height()));
    const QRect button(anchor_->mapToGlobal(QPoint()), anchor_->size());
    const int below = room.bottom() - button.bottom() - 2;
    const int above = button.top() - room.top() - 2;
    QSize wanted = text + QSize(2 * pad, 2 * pad);
    if (wanted.width() > room.width()) wanted.rheight() += scroll_->horizontalScrollBar()->sizeHint().height();
    const bool flip = wanted.height() > below && above > below;
    const int height = std::clamp(flip ? above : below, 1, room.height());
    if (wanted.height() > height) wanted.rwidth() += scroll_->verticalScrollBar()->sizeHint().width();

    resize(wanted.boundedTo(QSize(room.width(), height)));
    scroll_->setGeometry(rect().adjusted(pad, pad, -pad, -pad));
    scroll_->widget()->resize(text);
    const int x = button.right() + 1 - this->width();
    const int y = flip ? button.top() - this->height() - 2 : button.bottom() + 3;
    move(std::clamp(x, room.left(), room.right() + 1 - this->width()),
         std::clamp(y, room.top(), room.bottom() + 1 - this->height()));
}

bool ProgressPanel::scroll_key(QEvent* event) {
    if (!isVisible() || !anchor_ || !anchor_->hasFocus()) return false;
    const auto* key = static_cast<QKeyEvent*>(event);
    if (key->modifiers() != Qt::NoModifier) return false;
    const bool vertical = key->key() == Qt::Key_PageUp || key->key() == Qt::Key_PageDown;
    if (!vertical && key->key() != Qt::Key_Left && key->key() != Qt::Key_Right) return false;

    auto* bar = vertical ? scroll_->verticalScrollBar() : scroll_->horizontalScrollBar();
    if (bar->maximum() == 0) return false;
    event->accept();
    if (event->type() == QEvent::KeyPress) {
        const bool forward = vertical ? key->key() == Qt::Key_PageDown
                                      : (key->key() == Qt::Key_Right) != bar->isRightToLeft();
        bar->triggerAction(forward ? QAbstractSlider::SliderPageStepAdd : QAbstractSlider::SliderPageStepSub);
    }
    return true;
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
        laid_out_ = false;  // Re-measure on font or theme change.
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
        case QEvent::ShortcutOverride:
        case QEvent::KeyPress:
            return scroll_key(event);
        case QEvent::ToolTip:
            open();
            return true;  // Suppress Qt's built-in tooltip.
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
            // While open, both the application and the button filter see this event.
            if (!by_focus_ && (reason == Qt::TabFocusReason || reason == Qt::BacktabFocusReason)) {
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
    // Application-wide filter while open: close on Esc, outside press, or host window hide/minimize.
    switch (event->type()) {
    case QEvent::ShortcutOverride:
    case QEvent::KeyPress:
        if (static_cast<QKeyEvent*>(event)->key() == Qt::Key_Escape) {
            if (event->type() == QEvent::ShortcutOverride) {
                event->accept();  // Claim Esc before window shortcuts.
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

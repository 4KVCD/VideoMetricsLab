#include "popup_panel.h"

#include <QAbstractButton>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QScreen>

#include <algorithm>

namespace vml::app {

namespace {

// Dynamic property storing the timestamp of an anchor press that closed the popup.
constexpr char closing_press[] = "vmlClosingPress";

// Swallows replayed mouse presses on the anchor button that match `closing_press`.
class ClosingPressFilter : public QObject {
public:
    using QObject::QObject;

    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseButtonDblClick) {
            return false;
        }
        const QVariant closing = watched->property(closing_press);
        if (!closing.isValid() || closing.toULongLong() != static_cast<QMouseEvent*>(event)->timestamp()) {
            return false;
        }
        watched->setProperty(closing_press, QVariant());
        return true;
    }
};

}  // namespace

PopupPanel::PopupPanel(QWidget* parent) : QFrame(parent, Qt::Popup) {}

PopupPanel::~PopupPanel() {
    // Release anchor's pressed state if destroyed while visible.
    if (isVisible()) {
        hold_anchor_down(false);
    }
}

void PopupPanel::set_anchor(QWidget* anchor) {
    // Avoid duplicate connections when re-opening a reused popup on the same anchor.
    if (anchor == anchor_) {
        return;
    }
    disconnect(anchor_released_);
    anchor_ = anchor;
    if (auto* button = qobject_cast<QAbstractButton*>(anchor)) {
        // Programmatic click() emits released() right after pressed(); keep button down while open.
        anchor_released_ = connect(button, &QAbstractButton::released, this, [this] {
            if (isVisible()) {
                hold_anchor_down(true);
            }
        });
    }
}

void PopupPanel::hold_anchor_down(bool down) {
    if (auto* button = qobject_cast<QAbstractButton*>(anchor_.data())) {
        button->setDown(down);
    }
}

void PopupPanel::open_on_press(QAbstractButton* button, std::function<void()> open) {
    button->installEventFilter(new ClosingPressFilter(button));
    QObject::connect(button, &QAbstractButton::pressed, button, [open = std::move(open)] { open(); });
}

void PopupPanel::open_under(QWidget* anchor, bool left_edges) {
    set_anchor(anchor);
    adjustSize();
    QPoint at = anchor->mapToGlobal(QPoint(left_edges ? 0 : anchor->width() - width(), anchor->height() + 2));
    if (const QScreen* screen = anchor->screen()) {
        const QRect room = screen->availableGeometry();
        at.setX(std::clamp(at.x(), room.left(), std::max(room.left(), room.right() - width())));
        if (at.y() + height() > room.bottom()) {
            at.setY(std::max(room.top(), anchor->mapToGlobal(QPoint(0, 0)).y() - height() - 2));  // Flip above anchor.
        }
    }
    move(at);
    show();
}

void PopupPanel::showEvent(QShowEvent* event) {
    QFrame::showEvent(event);
    hold_anchor_down(true);
}

void PopupPanel::hideEvent(QHideEvent* event) {
    QFrame::hideEvent(event);
    hold_anchor_down(false);
}

bool PopupPanel::takes_press_on(QWidget* control, const QMouseEvent& event) {
    if (control == nullptr || rect().contains(event.position().toPoint())) {
        return false;
    }
    const QPoint at = control->mapFromGlobal(event.globalPosition().toPoint());
    const bool on_control = control->isVisible() && control->rect().contains(at);
    // On Windows Qt 6.12, WA_NoMouseReplay can still replay after a prior Esc-close,
    // so also record the event timestamp for ClosingPressFilter to swallow.
    setAttribute(Qt::WA_NoMouseReplay, on_control);
    if (on_control) {
        control->setProperty(closing_press, QVariant::fromValue<qulonglong>(event.timestamp()));
    }
    return on_control;
}

void PopupPanel::mousePressEvent(QMouseEvent* event) {
    takes_press_on(anchor_, *event);  // A press on the anchor button only closes the popup.
    QFrame::mousePressEvent(event);
}

void PopupPanel::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_Escape) {
        close();
        return;
    }
    QFrame::keyPressEvent(event);
}

}  // namespace vml::app

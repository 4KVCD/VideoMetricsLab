#include "update_notice.h"

#include <QAccessible>
#include <QApplication>
#include <QCloseEvent>
#include <QEvent>
#include <QKeyEvent>
#include <QPoint>
#include <QRect>

#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"

namespace vml::app {

bool UpdateNotice::may_open(const QWidget* badge) {
    return QApplication::activePopupWidget() == nullptr && QApplication::activeModalWidget() == nullptr &&
           badge->isVisible() && !badge->window()->isMinimized();
}

UpdateNotice::UpdateNotice(QWidget* badge) : QFrame(badge->window()), badge_(badge) {
    setAttribute(Qt::WA_DeleteOnClose);
    theme::set_role(this, "card");  // opaque bordered surface over the tab contents
    set_accessible_role(this, QAccessible::AlertMessage);
    connect(qApp, &QApplication::focusChanged, this, [this](QWidget* old, QWidget* now) {
        if (old != nullptr && isAncestorOf(now) && !isAncestorOf(old)) {
            focus_before_ = old;
        }
    });
    // Watch all ancestors up to the window so place() tracks layout/resize changes.
    for (QWidget* widget = badge; widget != nullptr; widget = widget->parentWidget()) {
        widget->installEventFilter(this);
        if (widget->isWindow()) {
            break;
        }
    }
}

void UpdateNotice::open() {
    place();
    show();
    raise();
    QAccessibleAnnouncementEvent announcement(this, accessibleName() + QStringLiteral(". ") + accessibleDescription());
    QAccessible::updateAccessibility(&announcement);
}

void UpdateNotice::closeEvent(QCloseEvent* event) {
    // Avoid restoring focus to a hidden widget (e.g. on a switched-away tab).
    if (focus_before_ != nullptr && focus_before_->isVisible() && isAncestorOf(QApplication::focusWidget())) {
        focus_before_->setFocus();
    }
    QFrame::closeEvent(event);
}

void UpdateNotice::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_Escape) {
        close();
        return;
    }
    QFrame::keyPressEvent(event);
}

bool UpdateNotice::eventFilter(QObject* /*watched*/, QEvent* event) {
    if (event->type() == QEvent::Move || event->type() == QEvent::Resize) {
        place();
    }
    return false;
}

void UpdateNotice::place() {
    if (badge_ == nullptr) {
        return;
    }
    adjustSize();
    const QPoint corner = badge_->mapTo(window(), QPoint(badge_->width(), badge_->height() + 2));
    const int margin = theme::scaled(8);
    const QRect room = window()->rect().adjusted(margin, corner.y(), -margin, -margin);
    setGeometry(fit_inside(QRect(QPoint(corner.x() - width(), corner.y()), size()), room));
}

}  // namespace vml::app

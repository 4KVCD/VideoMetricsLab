// QMenu subclass that stays open when toggling checkable actions (e.g. column visibility menus).
#pragma once

#include <QAction>
#include <QMenu>
#include <QMouseEvent>

namespace vml::app {

class StayOpenMenu : public QMenu {
public:
    using QMenu::QMenu;

protected:
    void mouseReleaseEvent(QMouseEvent* event) override {
        QAction* action = actionAt(event->position().toPoint());
        if (action != nullptr && action->isCheckable() && action->isEnabled()) {
            action->trigger();
            return;
        }
        QMenu::mouseReleaseEvent(event);
    }
};

}  // namespace vml::app

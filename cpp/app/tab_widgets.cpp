#include "tab_widgets.h"

#include <QAbstractItemView>
#include <QFont>
#include <QFontMetrics>
#include <QSize>
#include <QWheelEvent>
#include <QTextDocument>
#include <QApplication>
#include <QCursor>
#include <QIcon>
#include <QImage>
#include <QKeyEvent>
#include <QPainter>
#include <QPointer>
#include <QPainterPath>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QResizeEvent>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QStyle>
#include <QStyleOptionFocusRect>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>

#include <algorithm>

#include "theme.h"
#include "widgets.h"  // set_accessible_role

namespace vml::app {

// --------------------------------------------------------------- QuietTabWidget

namespace {

// Forwards Ctrl+Tab and Ctrl+Backtab to parent widgets by ignoring them before
// the tab widget consumes them. (Ctrl+PgDn and Ctrl+PgUp are handled by the
// window's own shortcuts via ctrl_page_tabs below.)
class CtrlTabUp : public QObject {
public:
    explicit CtrlTabUp(QTabWidget* tabs) : QObject(tabs) {}

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::KeyPress) {
            auto* key = static_cast<QKeyEvent*>(event);
            if ((key->key() == Qt::Key_Tab || key->key() == Qt::Key_Backtab) &&
                key->modifiers().testFlag(Qt::ControlModifier)) {
                key->ignore();
                return true;
            }
        }
        return QObject::eventFilter(watched, event);
    }
};

}  // namespace

// Property marking tab widgets stepped by Ctrl+PgDn / Ctrl+PgUp (ctrl_page_tabs_in).
const char* const ctrl_page_tabs = "vmlCtrlPageTabs";

void pass_ctrl_tab_up(QTabWidget* tabs) {
    tabs->installEventFilter(new CtrlTabUp(tabs));
    tabs->setProperty(ctrl_page_tabs, true);
}

// Property linking a visible proxy widget (e.g. TabPills) to its hidden QTabBar.
const char* const ctrl_page_bar = "vmlCtrlPageBar";

void step_by_ctrl_page(QTabBar* bar, QWidget* shown) {
    shown->setProperty(ctrl_page_bar, QVariant::fromValue<QObject*>(bar));
}

QTabBar* ctrl_page_tabs_in(QWidget* page) {
    if (page == nullptr) {
        return nullptr;
    }
    for (QTabWidget* tabs : page->findChildren<QTabWidget*>()) {
        if (tabs->property(ctrl_page_tabs).toBool() && tabs->isVisible()) {
            return tabs->tabBar();
        }
    }
    for (QWidget* shown : page->findChildren<QWidget*>()) {
        if (auto* bar = qobject_cast<QTabBar*>(shown->property(ctrl_page_bar).value<QObject*>());
            bar != nullptr && shown->isVisible()) {
            return bar;
        }
    }
    return nullptr;
}

void step_tab(QTabBar* tabs, int step) {
    const int count = tabs->count();
    if (count < 2) {
        return;
    }
    const int by = step > 0 ? 1 : count - 1;
    for (int index = (tabs->currentIndex() + by) % count; index != tabs->currentIndex(); index = (index + by) % count) {
        if (tabs->isTabEnabled(index) && tabs->isTabVisible(index)) {
            tabs->setCurrentIndex(index);
            return;
        }
    }
}

int WheelNotches::add(const QWheelEvent& event) {
    if (event.phase() == Qt::ScrollBegin) {
        rest_ = 0;  // new gesture (its first event has zero delta on macOS)
    }
    const int delta = event.angleDelta().y();
    if (event.phase() == Qt::ScrollMomentum || delta == 0) {
        return 0;
    }
    const bool paused = event.timestamp() > last_ + pause_ms;
    last_ = event.timestamp();
    if (paused || event.modifiers() != modifiers_ || (rest_ != 0 && (delta > 0) != (rest_ > 0))) {
        rest_ = 0;
        modifiers_ = event.modifiers();
    }
    rest_ += delta;
    const int notches = rest_ / 120;
    rest_ -= notches * 120;
    return notches;
}

void keep_focus_on_tab_click(QTabWidget* tabs) {
    // tabBarClicked fires before the tab switches; clear focus in the current
    // page so the incoming page does not inherit it.
    QObject::connect(tabs->tabBar(), &QTabBar::tabBarClicked, tabs, [tabs] {
        QWidget* focus = QApplication::focusWidget();
        if (focus != nullptr && tabs->currentWidget() != nullptr && tabs->currentWidget()->isAncestorOf(focus)) {
            focus->clearFocus();
        }
    });
}

QuietTabWidget::QuietTabWidget(QWidget* parent) : QTabWidget(parent) {
    setTabBar(new WatchedTabBar(this));  // notifies TabPills when tabs change
    keep_focus_on_tab_click(this);
#ifdef Q_OS_MACOS
    // On macOS, Control+Tab reaches the window rather than the focused control
    // and arrives only as ShortcutOverride (no KeyPress follows). Intercept it
    // at the application level before either consumes it.
    qApp->installEventFilter(this);
#endif
}

bool QuietTabWidget::event(QEvent* event) {
    if (event->type() == QEvent::LayoutRequest) {
        const auto corner_size = [this](Qt::Corner corner) -> std::optional<QSize> {
            if (QWidget* widget = cornerWidget(corner)) {
                return widget->sizeHint();
            }
            return std::nullopt;
        };
        const Shape shape{tabBar()->sizeHint(), sizeHint(), minimumSizeHint(), corner_size(Qt::TopLeftCorner),
                          corner_size(Qt::TopRightCorner)};
        if (laid_out_for_ == shape) {
            return true;
        }
        laid_out_for_ = shape;
    }
    return QTabWidget::event(event);
}

void WatchedTabBar::tabInserted(int index) {
    QTabBar::tabInserted(index);
    emit tabs_changed();
}

void WatchedTabBar::tabRemoved(int index) {
    QTabBar::tabRemoved(index);
    emit tabs_changed();
}

namespace {

// Spacing between pills, horizontally and between wrapped rows.
constexpr int pill_spacing = 4;

// Reserves bold text width whether checked or not, because the checked pill
// uses bold/semibold text and growing on selection would shift or wrap neighbors.
class PillButton : public QToolButton {
public:
    using QToolButton::QToolButton;

    QSize sizeHint() const override {
        QSize hint = QToolButton::sizeHint();
        QFont bold = font();
        bold.setBold(true);
        const int bolder = QFontMetrics(bold).horizontalAdvance(text()) - fontMetrics().horizontalAdvance(text());
        hint.setWidth(hint.width() + std::max(0, bolder));
        return hint;
    }
};

}  // namespace

TabPills::TabPills(QTabBar* bar, QWidget* parent) : QWidget(parent), bar_(bar) {
    setFocusPolicy(Qt::TabFocus);
    set_accessible_role(this, QAccessible::PageTabList);  // exposes pills as tabs
    QSizePolicy policy(QSizePolicy::Preferred, QSizePolicy::Preferred);
    policy.setHeightForWidth(true);
    setSizePolicy(policy);
    connect(bar_, &QTabBar::currentChanged, this, [this] { check_current(); });
    if (auto* watched = qobject_cast<WatchedTabBar*>(bar_)) {
        connect(watched, &WatchedTabBar::tabs_changed, this, [this] { schedule_rebuild(); });
    }
    rebuild();
}

void TabPills::schedule_rebuild() {
    // Coalesce bursts of tab insertions/removals (e.g. adding one tab per metric).
    if (!rebuild_pending_) {
        rebuild_pending_ = true;
        QTimer::singleShot(0, this, [this] { rebuild(); });
    }
}

void TabPills::rebuild() {
    rebuild_pending_ = false;
    const auto count = static_cast<std::size_t>(std::max(0, bar_->count()));
    // Defer deletion of excess pills because rebuild() can run inside a pill's
    // own click handler (e.g. selecting a metric that rebuilds the tab bar).
    for (std::size_t index = count; index < pills_.size(); ++index) {
        pills_[index]->hide();
        pills_[index]->deleteLater();
    }
    pills_.resize(std::min(pills_.size(), count));
    while (pills_.size() < count) {
        auto* pill = new PillButton(this);
        pill->setCheckable(true);
        pill->setFocusPolicy(Qt::NoFocus);
        pill->setProperty("vmlRole", "pill");
        // Connect to toggled rather than clicked: screen readers activate pills
        // via their toggle action (VoiceOver AXPress, Narrator Toggle), which
        // does not emit clicked. Programmatic updates in check_current() block signals.
        connect(pill, &QToolButton::toggled, this, [this, pill] {
            const auto at = std::find(pills_.begin(), pills_.end(), pill);
            if (at == pills_.end()) {
                return;
            }
            const int index = static_cast<int>(at - pills_.begin());
            // Forward tabBarClicked so listeners like keep_focus_on_tab_click still run.
            emit bar_->tabBarClicked(index);
            bar_->setCurrentIndex(index);
            check_current();  // re-check if the user clicked the already-active pill
        });
        pills_.push_back(pill);
    }
    for (std::size_t index = 0; index < count; ++index) {
        const int tab = static_cast<int>(index);
        QToolButton* pill = pills_[index];
        pill->setText(bar_->tabText(tab));
        pill->setToolTip(bar_->tabToolTip(tab));
        pill->setEnabled(bar_->isTabEnabled(tab));
        pill->setVisible(bar_->isTabVisible(tab));
    }
    check_current();
    updateGeometry();
    place(width(), true);
}

void TabPills::check_current() {
    const int current = bar_->currentIndex();
    for (std::size_t index = 0; index < pills_.size(); ++index) {
        const QSignalBlocker quiet(pills_[index]);  // programmatic sync, not a user click
        pills_[index]->setChecked(static_cast<int>(index) == current);
    }
    update();  // move the keyboard focus frame to the newly active pill
}

int TabPills::place(int width, bool apply) const {
    int x = 0;
    int y = 0;
    int row_height = 0;
    for (QToolButton* pill : pills_) {
        if (pill->isHidden()) {
            continue;
        }
        const QSize size = pill->sizeHint();
        if (x > 0 && x + size.width() > width) {  // wrap whole pills onto the next row
            x = 0;
            y += row_height + pill_spacing;
            row_height = 0;
        }
        if (apply) {
            pill->setGeometry(x, y, std::min(size.width(), std::max(width, 1)), size.height());
        }
        x += size.width() + pill_spacing;
        row_height = std::max(row_height, size.height());
    }
    return y + row_height;
}

int TabPills::heightForWidth(int width) const {
    return place(width, false);
}

QSize TabPills::sizeHint() const {
    // Preferred size puts all pills on one row; heightForWidth wraps as needed.
    int width = 0;
    int height = 0;
    for (QToolButton* pill : pills_) {
        if (!pill->isHidden()) {
            const QSize size = pill->sizeHint();
            width += (width > 0 ? pill_spacing : 0) + size.width();
            height = std::max(height, size.height());
        }
    }
    return {width, height};
}

QSize TabPills::minimumSizeHint() const {
    // Never narrower than the widest pill so labels are not clipped.
    QSize widest(0, 0);
    for (QToolButton* pill : pills_) {
        if (!pill->isHidden()) {
            widest = widest.expandedTo(pill->sizeHint());
        }
    }
    return widest;
}

bool TabPills::event(QEvent* event) {
    // A pill's size changed (e.g. style sheet or font update); re-wrap pills.
    if (event->type() == QEvent::LayoutRequest) {
        updateGeometry();
        place(width(), true);
        return true;
    }
    return QWidget::event(event);
}

void TabPills::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    place(width(), true);
}

void TabPills::keyPressEvent(QKeyEvent* event) {
    const int count = bar_->count();
    const int current = bar_->currentIndex();
    int next = -1;
    switch (event->key()) {
    case Qt::Key_Left: next = std::max(0, current - 1); break;
    case Qt::Key_Right: next = std::min(count - 1, current + 1); break;
    case Qt::Key_Home: next = 0; break;
    case Qt::Key_End: next = count - 1; break;
    default: QWidget::keyPressEvent(event); return;
    }
    if (next >= 0 && next != current) {
        bar_->setCurrentIndex(next);
    }
    event->accept();
}

void TabPills::paintEvent(QPaintEvent* /*event*/) {
    // Draw a keyboard focus frame around the active pill when focused.
    const int current = bar_->currentIndex();
    if (!hasFocus() || current < 0 || current >= static_cast<int>(pills_.size())) {
        return;
    }
    QPainter painter(this);
    QStyleOptionFocusRect option;
    option.initFrom(this);
    option.rect = pills_[static_cast<std::size_t>(current)]->geometry().adjusted(-2, -2, 2, 2);
    style()->drawPrimitive(QStyle::PE_FrameFocusRect, &option, &painter, this);
}

#ifdef Q_OS_MACOS
namespace {

// Returns true if `tabs` has at least one other enabled, visible tab to switch to.
bool has_another_tab(const QuietTabWidget& tabs) {
    for (int index = 0; index < tabs.count(); ++index) {
        if (index != tabs.currentIndex() && tabs.isTabEnabled(index) && tabs.isTabVisible(index)) {
            return true;
        }
    }
    return false;
}

// Finds the QuietTabWidget that Control+Tab should switch on macOS, matching
// Windows Ctrl+Tab behavior: the innermost switchable tab widget containing the
// focus widget in the active window, or the active window's outermost switchable
// tab widget if focus is elsewhere (macOS button clicks do not move focus).
// Returns nullptr while a popup (such as a combo box list) is open.
QuietTabWidget* tabs_for_keys() {
    QWidget* const window = QApplication::activeWindow();
    if (window == nullptr || QApplication::activePopupWidget() != nullptr) {
        return nullptr;
    }
    for (QWidget* widget = QApplication::focusWidget(); widget != nullptr && !widget->isWindow();
         widget = widget->parentWidget()) {
        auto* tabs = qobject_cast<QuietTabWidget*>(widget);
        if (tabs != nullptr && has_another_tab(*tabs)) {
            return tabs;
        }
    }
    for (QuietTabWidget* tabs : window->findChildren<QuietTabWidget*>()) {
        QWidget* above = tabs->parentWidget();
        while (above != nullptr && above != window && qobject_cast<QuietTabWidget*>(above) == nullptr) {
            above = above->parentWidget();
        }
        if (above == window && tabs->window() == window && tabs->isVisible() && has_another_tab(*tabs)) {
            return tabs;
        }
    }
    return nullptr;
}

}  // namespace

bool QuietTabWidget::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() != QEvent::ShortcutOverride && event->type() != QEvent::KeyPress) {
        return QTabWidget::eventFilter(watched, event);
    }
    const auto* key = static_cast<QKeyEvent*>(event);
    const Qt::KeyboardModifiers held = key->modifiers();
    if ((key->key() != Qt::Key_Tab && key->key() != Qt::Key_Backtab) || !held.testFlag(Qt::MetaModifier) ||
        held.testAnyFlags(Qt::ControlModifier | Qt::AltModifier) || tabs_for_keys() != this) {
        return QTabWidget::eventFilter(watched, event);
    }
    // Switch tabs on ShortcutOverride; consume any following KeyPress (such as
    // from synthetic test events) so it does not move focus like plain Tab.
    if (event->type() == QEvent::ShortcutOverride) {
        const bool back = key->key() == Qt::Key_Backtab || held.testFlag(Qt::ShiftModifier);
        const int tabs = count();
        for (int step = 1; step < tabs; ++step) {
            const int index = (currentIndex() + (back ? tabs - step : step)) % tabs;
            if (isTabEnabled(index) && isTabVisible(index)) {
                setCurrentIndex(index);
                break;
            }
        }
    }
    event->accept();
    return true;
}
#endif


}  // namespace vml::app

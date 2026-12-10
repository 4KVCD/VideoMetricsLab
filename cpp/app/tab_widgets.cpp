#include "tab_widgets.h"

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QFont>
#include <QFontMetrics>
#include <QHelpEvent>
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
#include <QSignalBlocker>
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

#include "theme.h"
#include "widgets.h"  // set_accessible_role

namespace vml::app {

// --------------------------------------------------------------- QuietTabWidget

namespace {

// pass_ctrl_tab_up's: Ctrl+Tab ignored before the tab widget sees it goes on
// to its parents, as a key it didn't take would. (Ctrl+PgDn and Ctrl+PgUp,
// which step a marked tab widget's tabs, are the window's own shortcuts:
// ctrl_page_tabs below.)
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

// Marks the tab widgets Ctrl+PgDn and Ctrl+PgUp step (ctrl_page_tabs_in).
const char* const ctrl_page_tabs = "vmlCtrlPageTabs";

void pass_ctrl_tab_up(QTabWidget* tabs) {
    tabs->installEventFilter(new CtrlTabUp(tabs));
    tabs->setProperty(ctrl_page_tabs, true);
}

// On the widget a hidden bar is shown as: the bar (step_by_ctrl_page).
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
        rest_ = 0;  // a new gesture (its first event has no delta on the Mac)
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
    // Before the tab changes (tabBarClicked comes first): a focus in the page
    // shown now is cleared, so the page coming has none to take over.
    QObject::connect(tabs->tabBar(), &QTabBar::tabBarClicked, tabs, [tabs] {
        QWidget* focus = QApplication::focusWidget();
        if (focus != nullptr && tabs->currentWidget() != nullptr && tabs->currentWidget()->isAncestorOf(focus)) {
            focus->clearFocus();
        }
    });
}

QuietTabWidget::QuietTabWidget(QWidget* parent) : QTabWidget(parent) {
    setTabBar(new WatchedTabBar(this));  // for a TabPills in its place, where one is
    keep_focus_on_tab_click(this);
#ifdef Q_OS_MACOS
    // Control+Tab reaches the window, not the focused control, and only as
    // a ShortcutOverride (no KeyPress follows): seen before either takes it.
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

// Room between pills, across and between rows.
constexpr int pill_spacing = 4;

// A pill as wide as its name needs in bold, checked or not: the checked
// pill's name is bold (semibold in VML Modern), and a pill that widened when
// checked would move the pills after it, or onto another row.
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
    set_accessible_role(this, QAccessible::PageTabList);  // its pills are its tabs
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
    // One rebuild for the many tabs a bar gets at once (a tab per metric).
    if (!rebuild_pending_) {
        rebuild_pending_ = true;
        QTimer::singleShot(0, this, [this] { rebuild(); });
    }
}

void TabPills::rebuild() {
    rebuild_pending_ = false;
    const auto count = static_cast<std::size_t>(std::max(0, bar_->count()));
    // Pills beyond the bar's tabs go later, not now: rebuild() can run from
    // a pill's own click (a metric chosen lays the tabs out again).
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
        // Toggled, not clicked: a screen reader presses a pill through its
        // toggle action (VoiceOver's AXPress, Narrator's Toggle), which emits
        // no clicked. check_current's own ticks are made with it blocked.
        connect(pill, &QToolButton::toggled, this, [this, pill] {
            const auto at = std::find(pills_.begin(), pills_.end(), pill);
            if (at == pills_.end()) {
                return;
            }
            const int index = static_cast<int>(at - pills_.begin());
            // The tab's own click, for what listens to it (keep_focus_on_tab_click).
            emit bar_->tabBarClicked(index);
            bar_->setCurrentIndex(index);
            check_current();  // a click on the checked pill unchecked it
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
        const QSignalBlocker quiet(pills_[index]);  // not a choice: no tabBarClicked
        pills_[index]->setChecked(static_cast<int>(index) == current);
    }
    update();  // the focus frame follows the current pill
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
        if (x > 0 && x + size.width() > width) {  // whole pills only: this one starts the next row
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
    // Every pill on one row; the layout gives the row what room it has.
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
    // The widest pill: narrower, a name would be cut.
    QSize widest(0, 0);
    for (QToolButton* pill : pills_) {
        if (!pill->isHidden()) {
            widest = widest.expandedTo(pill->sizeHint());
        }
    }
    return widest;
}

bool TabPills::event(QEvent* event) {
    // A pill's size changed (a style sheet or font applied to it): its
    // updateGeometry() asks its parent, this, to lay out again.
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
    // Reached with the keyboard: a focus frame around the current pill.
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

// Whether `tabs` has a tab to go to: another one enabled and shown.
bool has_another_tab(const QuietTabWidget& tabs) {
    for (int index = 0; index < tabs.count(); ++index) {
        if (index != tabs.currentIndex() && tabs.isTabEnabled(index) && tabs.isTabVisible(index)) {
            return true;
        }
    }
    return false;
}

// The tabs Control+Tab switches, as Ctrl+Tab's on Windows: the innermost
// with a tab to go to holding the focus, in its own window (not the window
// a dialog was opened from); with the focus elsewhere in the active window
// (a click on the Mac focuses no button), the window's outermost. None while
// a popup is open (a combo box's list), as with Qt's own.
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
    // Switched at the override; a KeyPress after it (a test's) is only taken,
    // or it would move the focus as Tab.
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

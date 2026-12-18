// Tab widget helpers: focus preservation on tab clicks, Ctrl+Tab / Ctrl+Page navigation,
// precision-touchpad wheel accumulation, QuietTabWidget, WatchedTabBar, and wrapping TabPills.
#pragma once

#include <QTabBar>
#include <QTabWidget>
#include <QWidget>

#include <optional>
#include <tuple>
#include <vector>

class QToolButton;
class QWheelEvent;

namespace vml::app {

// Prevents clicking a tab in `tabs` from moving keyboard focus into the first control of
// the newly shown page (QStackedLayout's default), while preserving keyboard tab navigation.
void keep_focus_on_tab_click(QTabWidget* tabs);

// Routes Ctrl+Tab / Ctrl+Shift+Tab past nested `tabs` (e.g. Settings sections) to the main
// window tabs, while registering `tabs` for Ctrl+PgDn / Ctrl+PgUp navigation.
void pass_ctrl_tab_up(QTabWidget* tabs);
// Registers a hidden QTabBar (backed by visible `shown`, e.g. TabPills) for Ctrl+PgDn / Ctrl+PgUp.
void step_by_ctrl_page(QTabBar* bar, QWidget* shown);
// Finds the nested QTabBar controlled by Ctrl+PgDn / Ctrl+PgUp inside `page`, or nullptr.
QTabBar* ctrl_page_tabs_in(QWidget* page);
// Advances `tabs` by `step` (+1 or -1) to the next enabled visible tab, wrapping around.
void step_tab(QTabBar* tabs, int step);

// Accumulates precision-touchpad angleDelta values into discrete 120-unit wheel notches.
// Resets remainder on direction reversal, modifier change, ScrollBegin, or pause > pause_ms,
// and ignores macOS ScrollMomentum glide events.
class WheelNotches {
public:
    // Adds `event` and returns the number of completed notches (positive = up, negative = down).
    int add(const QWheelEvent& event);

    // Idle timeout after which a partial notch remainder is discarded.
    static constexpr unsigned long pause_ms = 500;

private:
    int rest_ = 0;
    Qt::KeyboardModifiers modifiers_;
    unsigned long last_ = 0;  // Timestamp of the last counted wheel event
};

// QTabWidget that suppresses redundant full-widget relayouts/repaints on LayoutRequest when
// tab geometry has not changed (avoiding repaints on every progress-label or timestamp tick).
// On macOS, also binds Control+Tab / Control+Shift+Tab to switch tabs (since Cmd+Tab is OS-reserved).
class QuietTabWidget : public QTabWidget {
    Q_OBJECT

public:
    explicit QuietTabWidget(QWidget* parent = nullptr);

protected:
    bool event(QEvent* event) override;
#ifdef Q_OS_MACOS
    bool eventFilter(QObject* watched, QEvent* event) override;
#endif

private:
    using Shape = std::tuple<QSize, QSize, QSize, std::optional<QSize>, std::optional<QSize>>;
    std::optional<Shape> laid_out_for_;
};

// QTabBar subclass that emits tabs_changed() on tabInserted/tabRemoved (used by TabPills).
class WatchedTabBar : public QTabBar {
    Q_OBJECT

public:
    using QTabBar::QTabBar;

signals:
    void tabs_changed();

protected:
    void tabInserted(int index) override;
    void tabRemoved(int index) override;
};

// Renders a hidden QTabBar's tabs as a flow-wrapping row of pill buttons so tab labels are
// never clipped behind QTabBar scroll arrows. Keeps the QTabBar as the model and supports
// Left/Right/Home/End keyboard navigation when focused.
class TabPills : public QWidget {
    Q_OBJECT

public:
    explicit TabPills(QTabBar* bar, QWidget* parent = nullptr);

    // Rebuilds pill buttons from `bar_`'s current tabs (call manually if bar signals were blocked).
    void rebuild();
    // Returns pill buttons in tab order (for tests).
    const std::vector<QToolButton*>& pills() const { return pills_; }

    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    bool event(QEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void paintEvent(QPaintEvent* event) override;

private:
    // Lays out pills into wrapped rows within `width` (moving widgets if `apply`) and returns total height.
    int place(int width, bool apply) const;
    void schedule_rebuild();
    void check_current();

    QTabBar* bar_;
    std::vector<QToolButton*> pills_;
    bool rebuild_pending_ = false;
};

}  // namespace vml::app

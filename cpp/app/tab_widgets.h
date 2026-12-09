// The app's tabs (widgets.h): Ctrl+Tab and Ctrl+Page between tabs, tab
// widgets that keep the focus where it was, and a row of pills for a few
// tabs.
#pragma once

#include <QAccessible>
#include <QColor>
#include <QFont>
#include <QFontMetrics>
#include <QIcon>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLayout>
#include <QList>
#include <QPalette>
#include <QPushButton>
#include <QMap>
#include <QScrollArea>
#include <QSlider>
#include <QSize>
#include <QStringList>
#include <QStyledItemDelegate>
#include <QTabBar>
#include <QTabWidget>
#include <QTableWidget>

#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

class QAction;
class QComboBox;
class QMenu;
class QMimeData;
class QWheelEvent;
class QToolButton;

namespace vml::app {

// A click on one of `tabs`' tabs leaves the focus where it was outside the
// pages, and nowhere in them: Qt moves the focus from the page it leaves to
// the first control of the one it shows (QStackedLayout), so once a box on a
// page had been clicked, every tab clicked then had its first box focused
// (Video Compare's Zoom, Videos' reference, BD-rate's Name). Switching tabs
// from the keyboard (Ctrl+Tab) still takes the focus along, as Qt has it.
void keep_focus_on_tab_click(QTabWidget* tabs);

// A tab widget inside one of the window's tabs (Settings' sections, Metric
// Graphs' metrics): Ctrl+Tab and Ctrl+Shift+Tab pass it by, to the window's
// tabs, wherever the focus is; Ctrl+PgDn and Ctrl+PgUp (the window's, which
// asks ctrl_page_tabs_in) step through its own.
void pass_ctrl_tab_up(QTabWidget* tabs);
// A hidden tab bar shown as `shown` (Worst Frames' and Video Compare's
// metric pills): Ctrl+PgDn and Ctrl+PgUp step through its tabs while `shown`
// is shown.
void step_by_ctrl_page(QTabBar* bar, QWidget* shown);
// The tabs Ctrl+PgDn and Ctrl+PgUp step in `page` (one of the window's tabs):
// the tab widget pass_ctrl_tab_up was given, or the bar step_by_ctrl_page
// was, where shown; or none.
QTabBar* ctrl_page_tabs_in(QWidget* page);
// `tabs` on to its next (`step` 1) or previous (-1) tab that is enabled and
// shown, round from the last to the first.
void step_tab(QTabBar* tabs, int step);

// A wheel's turns in whole notches, 120 of angleDelta each: a precision
// touchpad's many small deltas add up to one, and a turn the other way, with
// other keys held, a new gesture (Qt::ScrollBegin) or after a pause starts a
// notch afresh, so a part-notch left over steps nothing later. A Mac
// touchpad's glide once the fingers lift (Qt::ScrollMomentum) counts for
// nothing; a Windows one's comes as plain wheel events, with no phase to tell
// it from the fingers', and counts as they do.
class WheelNotches {
public:
    // The notches `event` completes: up positive, down negative.
    int add(const QWheelEvent& event);

    // A pause after which a part-notch is let go: longer than the gaps
    // within one gesture (a touchpad's events come every few ms), shorter
    // than a deliberate second touch.
    static constexpr unsigned long pause_ms = 500;

private:
    int rest_ = 0;
    Qt::KeyboardModifiers modifiers_;
    unsigned long last_ = 0;  // the timestamp of the last event counted
};

// A QTabWidget that lays itself out again, and repaints, only when that can
// change something. Qt's QTabWidget lays itself out again at every
// LayoutRequest, and repaints the whole of itself with it, so a label's text
// changing on one of its pages (a run line, a playback time) would repaint
// every control on the tab.
//
// On the Mac, Control+Tab and Control+Shift+Tab switch its tabs, as Ctrl+Tab
// does on Windows (Qt's own is Command+Tab there, the system's app switcher).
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

// A QTabBar that says when a tab is added or removed (QTabBar has no signal
// for it), for a TabPills showing its tabs. QuietTabWidget's bar is one.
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

// A tab bar's tabs as a row of pills that wraps onto more rows where they do
// not fit, every name whole. A QTabBar scrolls instead, with arrows that
// leave a tab cut at one end (Metric Graphs' metrics, Worst frames'), and a
// sliver of the tab before when scrolled back. The bar stays the model:
// hidden, it keeps the tabs, their order and the current one; a pill clicked
// makes its tab current, as a click on the tab would, and the bar's own
// signals (currentChanged, tabBarClicked) still come.
//
// The pills follow the bar's current tab and, through a WatchedTabBar, its
// tabs. Where the bar's signals are blocked while it changes, rebuild() after.
// The widget takes the keyboard focus (Tab): Left, Right, Home and End move
// the current tab, as on a tab bar.
class TabPills : public QWidget {
    Q_OBJECT

public:
    explicit TabPills(QTabBar* bar, QWidget* parent = nullptr);

    // The pills made again from the bar's tabs, its current one checked.
    void rebuild();
    // The pills, in the bar's order (for tests).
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
    // Places the pills in rows `width` wide (when `apply`) and returns the
    // height they take.
    int place(int width, bool apply) const;
    void schedule_rebuild();
    void check_current();

    QTabBar* bar_;
    std::vector<QToolButton*> pills_;
    bool rebuild_pending_ = false;
};

}  // namespace vml::app

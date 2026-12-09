// The app's layouts (widgets.h): a page that scrolls to the control in
// focus, and rows of controls that wrap to the width they have.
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

// A page in a scroll area, to be a tab of its own. While the window is large
// enough, the page fills the tab exactly as it would without the scroll
// area; when the window is smaller than the page needs, the tab scrolls.
class ScrollingPage : public QScrollArea {
    Q_OBJECT

public:
    explicit ScrollingPage(QWidget* page);

private:
    void show_focus(QWidget* old, QWidget* now);
};

// A row of controls that goes on to another line where it has less room
// than it needs, rather than make its window that wide: its least width is
// its widest control's. On one line it is laid out as a QHBoxLayout ending
// in a stretch lays it out: each control at its own width, from the left,
// and as high as the line (a control of a fixed height in its middle).
// A spacing set is the room between controls on a line, and its lines are
// then the style's vertical spacing apart.
class FlowLayout : public QLayout {
public:
    FlowLayout() = default;
    ~FlowLayout() override;
    FlowLayout(const FlowLayout&) = delete;
    FlowLayout& operator=(const FlowLayout&) = delete;

    // Controls in it that are to stay together on one line.
    void addLayout(QLayout* layout);
    // A gap between groups (theme::separator): drawn only between two
    // controls on one line, never at a line's start or end.
    void add_separator(QWidget* separator);
    // Controls kept at the right end of the last line (as a box layout's
    // after a stretch), added last: narrowed down to their least width
    // before they go to a line of their own. A group that stretches across
    // (one with a stretch, or a control that does) takes the whole room
    // left on its line, as a box layout gives it: a note before a check box
    // has that room, the box at the right end.
    void add_end(QLayout* layout);

    void addItem(QLayoutItem* item) override;
    int count() const override { return static_cast<int>(items_.size()); }
    QLayoutItem* itemAt(int index) const override;
    QLayoutItem* takeAt(int index) override;
    Qt::Orientations expandingDirections() const override { return {}; }
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize minimumSize() const override;
    QSize sizeHint() const override;
    void setGeometry(const QRect& rect) override;

private:
    int gap() const;
    int line_gap() const;
    // Lays the items out in `rect` (placing them when `place`); returns the
    // height they take.
    int lay_out(const QRect& rect, bool place) const;

    QList<QLayoutItem*> items_;
    QList<const QLayoutItem*> separators_;  // add_separator's, among items_
    QLayoutItem* end_ = nullptr;            // add_end's, the last of items_
};

// A row of controls in a FlowLayout (flow()) that tells its parent layout
// a plain height, the one its lines take at its width now, rather than a
// height for each width. A height-for-width row made its whole page ask
// its scroll area for the page's preferred height, not its least: at the
// window's least size the Bitrate Viewer's table grew to its full height
// and the footer went below the window.
class WrapRow : public QWidget {
    Q_OBJECT

public:
    explicit WrapRow(QWidget* parent = nullptr);

    FlowLayout* flow() const { return flow_; }

    bool hasHeightForWidth() const override { return false; }
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    // The lines' height at `width`, with the row's margins.
    int height_at(int width) const;

    FlowLayout* flow_ = nullptr;
    int fitted_height_ = -1;  // height_at(width()) as last told to the parent
};

}  // namespace vml::app

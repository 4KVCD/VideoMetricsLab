// Reusable Qt widgets that know nothing of the app's data or columns (the
// Python app's vmaf_app/ui/widgets.py). Each exists because Qt's own widget
// is slightly wrong for how the app uses it. Tables, labels, tabs and
// layouts are in files of their own (table_widgets.h, label_widgets.h,
// tab_widgets.h, layout_widgets.h), included here.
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

#include <optional>
#include <utility>
#include <vector>

// The widgets of the four files are provided by this header (for the include
// checker, clang-tidy's misc-include-cleaner, too).
// IWYU pragma: begin_exports
#include "label_widgets.h"
#include "layout_widgets.h"
#include "tab_widgets.h"
#include "table_widgets.h"
// IWYU pragma: end_exports

class QAction;
class QComboBox;
class QMenu;
class QMimeData;
class QWheelEvent;
class QToolButton;

namespace vml::app {

// A column heading on two lines where that makes it narrower: `text` split at
// the space that makes its wider line the narrowest, in `metrics` ("PSNR YUV
// (6:1:1)" -> "PSNR YUV\n(6:1:1)"); unchanged without a
// space. Qt's header measures and draws the two lines itself.
QString two_line_heading(const QString& text, const QFontMetrics& metrics);

// A slider that shades a band of its values, under its handle: Video
// Compare's timeline, the frames a loop repeats (issue #201). The band is
// drawn at least min_band_px wide, so that a short one still shows on a
// long range.
class BandSlider : public QSlider {
    Q_OBJECT

public:
    static constexpr int min_band_px = 6;
    explicit BandSlider(Qt::Orientation orientation, QWidget* parent = nullptr);
    // The values shaded, first and last included; none for no band.
    void set_band(std::optional<std::pair<int, int>> band);
    std::optional<std::pair<int, int>> band() const { return band_; }
    // Where the band is drawn, in the slider's pixels; empty for none.
    QRect band_rect() const;
    // Values marked with a tick across the groove (Video Compare's worst
    // frames), under the band and the handle; none for no marks.
    void set_marks(std::vector<int> marks);
    const std::vector<int>& marks() const { return marks_; }
    // Where a value's tick is drawn: the handle's centre at it, in the
    // slider's pixels.
    int x_of(int value) const;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::optional<std::pair<int, int>> band_;
    std::vector<int> marks_;
};

// `widget`'s role to a screen reader, for a widget the app draws itself that
// Qt would read as a plain pane (QAccessible::Client): a status line, a
// picture, a row of tabs. Its name is its accessibleName. Set before the
// widget is first read (as it is built).
void set_accessible_role(QWidget* widget, QAccessible::Role role);

// Video Compare's Play / Pause: "Play" or "Pause" in the button's own font,
// beside its symbol drawn (a triangle, two bars) in the button's text colour,
// and greyed as the text is when it is disabled. Text symbols ("▶ Play",
// "❚❚ Pause") needed Segoe UI Symbol, which has no bold: VML Modern's primary
// buttons are semibold, and drawn bold the triangle came out chipped; and the
// two bars were two letters, set apart as letters are.
class PlayPauseButton : public QPushButton {
public:
    explicit PlayPauseButton(QWidget* parent = nullptr);

    // Shows Pause while playing, Play otherwise.
    void set_playing(bool playing);
    bool playing() const { return playing_; }

protected:
    void changeEvent(QEvent* event) override;
    bool event(QEvent* event) override;

private:
    // The text and the symbol, in the colours the button has now.
    void refresh();

    bool playing_ = false;
};

// Turns the mouse wheel's value changes off in the spin boxes and combo boxes
// on `page` (the Settings tab): the wheel scrolls the page under them
// instead, so scrolling it never changes a setting the pointer happens to
// pass over, nor gives one the focus for the arrow keys to change. Their open
// lists still scroll; the keyboard and clicks change values as before. Boxes
// anywhere else keep the wheel. Made before the page is first shown, it
// installs itself on the application and goes with the page. (The filter
// sees a wheel event at each widget it goes up through; at a box of the
// page's it drops it unread, ignored, so Qt passes it on to the box's
// parent, the page's scroll area at last.)
class WheelPastValueBoxes : public QObject {
public:
    explicit WheelPastValueBoxes(QWidget* page);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    QWidget* page_;
};

// An ⓘ, a circled "i" in `colour` (U+24D8 is not in every font), 16 px at
// `ratio`: a button that opens what something shows (Worst Frames' graph
// legend, Saved Results' details).
QIcon info_icon(const QColor& colour, qreal ratio);

// `text` as a tooltip that wraps: Qt shows a plain-text tooltip as one line,
// however long (some ran the width of the screen), but wraps rich text. A
// plain text longer than a short line becomes rich text, its line breaks
// kept; a short one, and one already rich text, are left as they are.
QString wrapped_tool_tip(const QString& text);

// Every long tooltip of the app wrapped (wrapped_tool_tip), made once at the
// start and installed on the application: a widget's as it is set, and an
// item's (a table cell's, a list's or a dropdown's entry) as it is shown.
class WrapLongToolTips : public QObject {
public:
    explicit WrapLongToolTips(QObject* parent);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
};

// An entry of a drop-down or a menu that would do nothing (#239, "a choice
// that would add nothing says so in the list"): shown disabled, with the
// reason beside it on the right ("already added"), smaller, in the muted
// text's colour. The entry's own text is in the disabled colour. Both
// colours are the theme's when drawn, so they follow a change of theme.

// The reason an item holds (empty: none), which ChoiceNoteDelegate draws.
inline constexpr int choice_note_role = Qt::UserRole + 64;

// Draws a list's entries as QStyledItemDelegate does (and so as the style
// sheet's ::item rules say), and beside an entry with a reason
// (choice_note_role) that reason, right-aligned. An entry with a reason is
// not drawn pointed at.
class ChoiceNoteDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

// Entry `index` of `combo` offered (`note` empty), or disabled with `note`
// beside it in its open list. Gives the drop-down a ChoiceNoteDelegate the
// first time. Its model is the drop-down's own (a QStandardItemModel).
void set_choice_refused(QComboBox* combo, int index, const QString& note);

// A menu entry that cannot be chosen, with `note` beside it on the right:
// a widget action (a QMenu draws no text of its own there), disabled, so
// the keyboard passes over it. Its text lines up with the menu's other
// entries' (the style sheet's QMenu::item padding).
QAction* add_refused_action(QMenu* menu, const QString& text, const QString& note);

}  // namespace vml::app

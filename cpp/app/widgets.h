// General-purpose Qt widgets and helpers decoupled from app data/columns.
// Specialized table, label, tab, and layout widgets live in their own headers
// (table_widgets.h, label_widgets.h, tab_widgets.h, layout_widgets.h).
#pragma once

#include <QAccessible>
#include <QIcon>
#include <QPushButton>
#include <QSlider>
#include <QString>
#include <QStyledItemDelegate>

#include <optional>
#include <utility>
#include <vector>

class QAction;
class QColor;
class QComboBox;
class QFontMetrics;
class QMenu;

namespace vml::app {

// Splits `text` into two lines at whichever space minimizes the wider line's
// width under `metrics` (e.g. "PSNR YUV (6:1:1)" -> "PSNR YUV\n(6:1:1)").
// Returns `text` unchanged if it has no spaces or splitting doesn't narrow it.
QString two_line_heading(const QString& text, const QFontMetrics& metrics);

// QSlider that paints an accent range band (Video Compare loop range, #201)
// and optional tick marks (worst frames) behind the handle.
class BandSlider : public QSlider {
    Q_OBJECT

public:
    static constexpr int min_band_px = 6;
    explicit BandSlider(Qt::Orientation orientation, QWidget* parent = nullptr);
    // Sets the highlighted value range [first, second], or nullopt to clear.
    void set_band(std::optional<std::pair<int, int>> band);
    std::optional<std::pair<int, int>> band() const { return band_; }
    // Pixel rectangle of the highlighted band (empty if none).
    QRect band_rect() const;
    // Sets value positions drawn as red tick marks across the groove.
    void set_marks(std::vector<int> marks);
    const std::vector<int>& marks() const { return marks_; }
    // Horizontal pixel center of the slider handle at `value`.
    int x_of(int value) const;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::optional<std::pair<int, int>> band_;
    std::vector<int> marks_;
};

// Assigns a custom QAccessible::Role to a custom-painted widget (otherwise
// reported as QAccessible::Client). Call during widget construction.
void set_accessible_role(QWidget* widget, QAccessible::Role role);

// Play/Pause button with a custom-painted triangle or pause bars matching the
// button's text color and disabled state. Avoids Segoe UI Symbol glyphs, which
// lack bold weights and render chipped on VML Modern's semibold primary buttons.
class PlayPauseButton : public QPushButton {
public:
    explicit PlayPauseButton(QWidget* parent = nullptr);

    // Switches label and icon between Pause (`true`) and Play (`false`).
    void set_playing(bool playing);
    bool playing() const { return playing_; }

protected:
    void changeEvent(QEvent* event) override;
    bool event(QEvent* event) override;

private:
    // Rebuilds button text and DPR/palette-matched icon.
    void refresh();

    bool playing_ = false;
};

// Keeps combo boxes and spin boxes from being changed unnoticed, everywhere in
// the app (install once, before any widget exists):
// - the wheel or a two-finger scroll over one scrolls the page around it, never
//   its value, focused or not (an open drop-down list still scrolls);
// - a click anywhere else takes the keyboard focus off it, so that the arrow and
//   letter keys no longer change it. Qt alone leaves the focus there when what
//   was clicked takes none, as a page's empty area.
class ValueBoxGuard : public QObject {
public:
    explicit ValueBoxGuard(QObject* parent);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
};

// Draws a 16dp circled "i" icon in `colour` at `ratio` (avoids missing U+24D8 glyphs).
QIcon info_icon(const QColor& colour, qreal ratio);

// Converts long plain-text tooltips (> 70 chars) to rich text so Qt word-wraps
// them instead of rendering a single screen-wide line. Leaves short or already
// rich-text tooltips untouched.
QString wrapped_tool_tip(const QString& text);

// Application-level event filter that applies wrapped_tool_tip() to widget
// tooltips on ToolTipChange and item-view tooltips on ToolTip events.
class WrapLongToolTips : public QObject {
public:
    explicit WrapLongToolTips(QObject* parent);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
};

// Helpers for disabled combo-box and menu entries that display a muted,
// right-aligned explanation (e.g. "already added") instead of silently doing nothing (#239).

// Item data role storing the refusal note drawn by ChoiceNoteDelegate.
inline constexpr int choice_note_role = Qt::UserRole + 64;

// Delegate that paints standard combo-box items plus a smaller, muted,
// right-aligned note for items with `choice_note_role` set (suppressing hover).
class ChoiceNoteDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

// Enables (`note` empty) or disables `combo` item `index` with a right-aligned
// refusal `note`, installing ChoiceNoteDelegate on first use.
void set_choice_refused(QComboBox* combo, int index, const QString& note);

// Appends a disabled QWidgetAction to `menu` displaying `text` with a muted
// right-aligned `note` aligned to QMenu::item padding.
QAction* add_refused_action(QMenu* menu, const QString& text, const QString& note);

}  // namespace vml::app

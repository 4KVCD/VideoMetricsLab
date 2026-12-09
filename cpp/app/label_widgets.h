// The app's labels (widgets.h): text that wraps or is cut short to its
// room, a warning glyph and note, and the readout of a figure that keeps
// its place as it changes.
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

// One line of text cut to the width it is given, ending in "…", with the
// whole text in the tooltip when it is cut (or a shorter text is shown in
// its place). A plain QLabel asks for its text's full width, so one long
// line would set the window's minimum width; this one asks for no width at
// all.
// A line of text that goes on to more lines where it does not fit, never
// cut: Video Compare's frame line and the Videos tab's run lines, which list
// every metric. Its height is the lines its text needs at its width; it grows
// when a text needs more and stays while texts need fewer, so a line rewritten
// at each frame or progress tick does not move what is below it each time it
// changes. A new width, or clear_text(), fits it to its text again. It takes
// the width it is given (never widens the window).
class WrappingLabel : public QLabel {
    Q_OBJECT

public:
    explicit WrappingLabel(QWidget* parent = nullptr);

    // Sets the text, and a tooltip to show with it.
    void set_text(const QString& text, const QString& tooltip = QString());
    // `text` kept on one line where the label wraps: no-break spaces, and
    // a word joiner after each hyphen ("PSNR-HVS-M" is not broken at them).
    static QString unbroken(QString text);
    // `text` that may wrap at its spaces but not at its hyphens.
    static QString unhyphenated(QString text);
    // The text as given, without what unbroken() put in.
    QString full_text() const;
    // Clears the text and the tooltip, the height back to one line.
    void clear_text();

protected:
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    // The height for the text at this width: grown to it, or set to it
    // when `may_shrink`.
    void fit_height(bool may_shrink);

    int fitted_width_ = -1;
};

class ElidedLabel : public QLabel {
    Q_OBJECT

public:
    explicit ElidedLabel(QWidget* parent = nullptr);

    // Sets the text, and a tooltip to show with it.
    void set_text(const QString& text, const QString& tooltip = QString());
    // Sets the text, and a shorter one shown whole where it does not fit
    // and the shorter one does; cut where neither fits.
    void set_text_or_shorter(const QString& text, const QString& shorter);
    // The whole text, before cutting.
    QString full_text() const { return full_; }
    // Clears the text and the tooltip.
    void clear_text();
    // Where the text is cut: at its end (the default), or in its middle (a
    // file name, whose end tells encodes apart).
    void set_elide_mode(Qt::TextElideMode mode);

    QSize minimumSizeHint() const override;

protected:
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;

private:
    void fit();

    QString full_;
    QString shorter_;  // none: only full_
    QString tooltip_;
    Qt::TextElideMode mode_ = Qt::ElideRight;
};

// The app's own warning glyph (the dialogs', message_icon), square at the
// text's height, drawn at each paint in the theme's colours as they are
// then. Beside a warning's text (WarningNote, or a wrapped note of its own).
class WarningGlyph : public QWidget {
    Q_OBJECT

public:
    explicit WarningGlyph(QWidget* parent = nullptr);

protected:
    void paintEvent(QPaintEvent* event) override;
};

// A warning on a line of the window: the app's own warning glyph (the
// dialogs', message_icon) at the text's height, then the text, bold in the
// attention colour, cut to fit with the whole and `tooltip` in its tooltip.
// While there is none it is an empty space in its line, so that the line's
// other widgets keep their size. The glyph is drawn at each paint, so that
// it takes a theme's colours as soon as the theme changes.
class WarningNote : public QWidget {
    Q_OBJECT

public:
    explicit WarningNote(QWidget* parent = nullptr);

    // `warning` false: said plainly, with no sign and in the muted color (a
    // line that tells what went well, in a place warnings are said).
    void set_text(const QString& text, const QString& tooltip = QString(), bool warning = true);
    void clear();
    QString text() const { return text_->full_text(); }

private:
    QWidget* glyph_ = nullptr;
    ElidedLabel* text_ = nullptr;
};

// Every readout's text colour (Settings > Appearance > Readout): the
// window's text colour, the accent in use, or a colour of one's own. A
// contrast theme keeps its own colours whatever is chosen.
struct ReadoutText {
    enum class Kind { standard, accent, custom };
    Kind kind = Kind::standard;
    QColor custom{};  // Kind::custom's
    bool operator==(const ReadoutText&) const = default;
};
// From the settings (Settings::readout_text and readout_text_custom): an
// unknown choice, or "custom" without a valid colour, is the standard one.
ReadoutText readout_text_of(const std::string& choice, const std::string& custom);
// The colour every ReadoutLabel draws its text in from now, and each shown
// one painted again in it.
void set_readout_text(const ReadoutText& text);
// The colour a readout's text is drawn in now, on `palette`: its window text
// colour, unless set_readout_text chose another (outside a contrast theme).
QColor readout_text_colour(const QPalette& palette);

// Lines of plain text that change as the pointer moves over a chart (its
// readout), drawn as a QLabel draws them. A QLabel suits text that is set
// now and then: at every new text it lays its parent out again, and, being
// see-through, has every widget behind it painted again, which at each move
// of the pointer was most of what the move cost. This one is opaque, in the
// colour of the tab it sits on, a new text repaints the text alone, and
// nothing is laid out again unless the text has outgrown it.
//
// A reading is in the colour Settings > Appearance > Readout chooses for
// every readout (set_readout_text); a hint (the text it is made with, or
// set_hint's) is in the window's text colour, as other guidance is.
class ReadoutLabel : public QWidget {
    Q_OBJECT

public:
    explicit ReadoutLabel(const QString& text = QString(), QWidget* parent = nullptr);

    // A reading, in the readouts' colour.
    void set_text(const QString& text);
    // A hint (what to do for a reading), in the window's text colour.
    void set_hint(const QString& text);
    const QString& text() const { return text_; }
    // How far the text is set in, inside the margins, from the top and the
    // side it starts on (the right for right-to-left text), and the room
    // kept after it, on the side it ends on.
    void set_indent(int indent, int trailing = 0);
    // Never less tall than `lines` lines of text, so that a text of fewer
    // lines (a hint, before the pointer comes) does not resize what is
    // around it.
    void reserve_lines(int lines);

    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void paintEvent(QPaintEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    QSize measure(const QString& text) const;
    int alignment() const;
    QRect text_rect() const;
    void remeasure();

    QString text_;
    bool hint_ = true;  // text_ is a hint (set_hint), not a reading
    bool right_to_left_ = false;
    // The text's size as QLabel measures it, worked out when the layout
    // asks, and the line count and longest line of the text it was for.
    mutable std::optional<QSize> text_size_;
    mutable std::pair<int, qsizetype> sized_for_{0, 0};
    int indent_ = 0;
    int trailing_ = 0;
    int reserved_lines_ = 0;
};

}  // namespace vml::app

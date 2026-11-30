// The answer to a click that can't do what it asks yet, where the click was
// (issue #239's "Can't start yet", pattern 1): a small popup over the control
// clicked, with an arrow to it, saying why in a bold line and a line of
// text, and offering the fix as a button where there is one (Browse...,
// Check all). The controls that need attention are edged in the accent while
// it is open. It replaces a dialog: as visible, but nothing waits on it.
//
// A popup (PopupPanel, Qt::Popup), so it closes on a press anywhere else,
// which still lands where it was made, on Esc, and on its button, which
// then does its fix. The keys go to it while it is open, as to Add/remove
// metrics' panel: its button has the focus (Space or Enter presses it), and
// a screen reader is told its two lines as it opens. Once closed, the focus
// is where it was before. One at a time: a new one closes the last.
#pragma once

#include <QPointer>
#include <QString>

#include <functional>
#include <optional>
#include <vector>

#include "popup_panel.h"

class QLabel;
class QPushButton;

namespace vml::app {

class Callout : public PopupPanel {
    Q_OBJECT

public:
    // Its button: the text, and what it does, once the callout has closed.
    struct Action {
        QString label;
        std::function<void()> run;
    };

    // A control to edge in the accent while the callout is open: the whole
    // control, edged just outside it; or `area` of it (in its coordinates:
    // a table's row, a column of tick boxes), edged just inside that.
    struct Outlined {
        QWidget* widget = nullptr;
        std::function<QRect()> area = {};
    };

    // Opens a callout over `anchor` (under it where there is no room above),
    // its arrow pointing at it; the anchor is edged too, as the control the
    // answer is to. `outlined` are edged with it. Returns it: it deletes
    // itself once closed.
    static Callout* open(QWidget* anchor, const QString& title, const QString& text,
                         std::optional<Action> action = std::nullopt, std::vector<Outlined> outlined = {});

    // The one open, if any.
    static Callout* current();

    QString title() const;
    QString text() const;
    QPushButton* action_button() const { return button_; }
    // The widgets drawing the accent edges, one per control (the anchor's
    // first): for the tests.
    std::vector<QWidget*> outlines() const;

protected:
    void changeEvent(QEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void paintEvent(QPaintEvent* event) override;

private:
    Callout(QWidget* anchor, const QString& title, const QString& text, std::optional<Action> action);

    // Its labels' colours, from the theme in use (as it opens, and on a
    // change of theme while it is open).
    void apply_colours();
    // Placed over the anchor (or under it), on its screen.
    void place();
    // The card's outline with its arrow, in the callout's coordinates.
    QPainterPath shape() const;

    QPointer<QWidget> anchor_;
    QLabel* title_ = nullptr;
    QLabel* text_ = nullptr;
    QPushButton* button_ = nullptr;
    std::function<void()> run_;
    std::vector<QPointer<QWidget>> outlines_;
    bool below_ = false;  // under the anchor, its arrow pointing up
    int arrow_x_ = 0;     // where the arrow's tip is, from the callout's left
};

}  // namespace vml::app

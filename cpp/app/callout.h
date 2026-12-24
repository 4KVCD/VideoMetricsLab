// Non-blocking popup callout anchored to a control (see docs/ARCHITECTURE.md, "Asking and telling
// the user"). Displays a bold title, explanation, and optional one-click fix button, while
// outlining the anchor and any related controls in the theme accent colour.
//
// Built on PopupPanel (Qt::Popup): dismisses on outside click, Esc, or action click, restores
// focus on close, announces itself to screen readers, and allows at most one open callout at a time.
// A click on the button it points at closes it and clicks that button.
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
    // Optional button shown in the callout; `run`, if any, executes after the callout closes.
    struct Action {
        QString label;
        std::function<void()> run = {};
    };

    // Control (or sub-rect in widget coordinates via `area`) to outline in the accent colour.
    struct Outlined {
        QWidget* widget = nullptr;
        std::function<QRect()> area = {};
    };

    // Icon beside the title: "!" for what stops the user, "i" for a hint.
    enum class Sign { alert, information };

    // Opens a self-deleting callout above `anchor` (or below if insufficient room), outlining
    // `anchor` and `outlined`. Closes any previously open callout.
    static Callout* open(QWidget* anchor, const QString& title, const QString& text,
                         std::optional<Action> action = std::nullopt, std::vector<Outlined> outlined = {},
                         Sign sign = Sign::alert);

    static Callout* current();

    QString title() const;
    QString text() const;
    QPushButton* action_button() const { return button_; }
    // Active accent-outline overlay widgets (anchor's first); exposed for tests.
    std::vector<QWidget*> outlines() const;

protected:
    void changeEvent(QEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void paintEvent(QPaintEvent* event) override;

private:
    Callout(QWidget* anchor, const QString& title, const QString& text, std::optional<Action> action, Sign sign);

    void apply_colours();
    void place();
    // Rounded card path united with its pointer arrow, in local widget coordinates.
    QPainterPath shape() const;
    void paint_sign(QPainter& painter) const;

    QPointer<QWidget> anchor_;
    QLabel* title_ = nullptr;
    QLabel* text_ = nullptr;
    QPushButton* button_ = nullptr;
    std::function<void()> run_;
    Sign sign_;
    std::vector<QPointer<QWidget>> outlines_;
    bool below_ = false;  // True when placed below the anchor (arrow points up)
    int arrow_x_ = 0;     // Arrow tip X offset from the callout's left edge
};

}  // namespace vml::app

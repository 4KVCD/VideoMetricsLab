// Keyboard focus management and :focus-visible accent ring.
//
// 1. Draws a custom accent FocusRing around keyboard-focused controls (from
//    Tab/arrows/mnemonics until the next mouse click), replacing Qt's faint
//    focus indicators on custom-styled VML Modern controls.
// 2. While the focus ring is visible, Enter activates the focused button.
// 3. When a focused control is disabled, hidden, or deleted, redirects Qt's
//    forced focus jump to the nearest focusable sibling in the same card/section
//    instead of jumping to an unrelated card or losing focus entirely.
#pragma once

#include <QPointer>
#include <QWidget>

namespace vml::app::keyboard {

// Installs the application-wide focus filter once (idempotent).
void install();

// Returns true when focus was reached via keyboard (ring is visible and
// controls like buttons keep Space/Enter instead of tab-level shortcuts).
bool focus_visible();

// Explicitly toggles focus-ring visibility for the currently focused widget (used by tests and tab rebuilds).
void set_focus_visible(bool visible);

// Overlay widget that draws the accent focus ring over a top-level window
// (mouse-transparent). Exposed for unit tests.
class FocusRing : public QWidget {
    Q_OBJECT

public:
    explicit FocusRing(QWidget* window);
    // Positions the ring around `target` (in this ring's window), or hides if nullptr.
    void follow(QWidget* target);
    QWidget* target() const { return target_; }
    static constexpr int width = 2;
    static constexpr int gap = 1;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    QPointer<QWidget> target_;
    QRect drawn_;  // Last target rect in window coordinates.
};

// Returns the FocusRing owned by `window`, or nullptr if none (used by tests).
FocusRing* ring_in(QWidget* window);

}  // namespace vml::app::keyboard

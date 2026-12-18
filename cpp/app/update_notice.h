// Non-modal in-window alert card anchored below the update badge for
// recommended or important updates (auto-opened once per version/kind).
// Unlike PopupPanel, it does not grab focus or swallow the user's next click;
// if focus enters it, Escape closes it and restores the prior focus widget.
#pragma once

#include <QFrame>
#include <QPointer>

namespace vml::app {

class UpdateNotice : public QFrame {
public:
    // True if no popup or modal dialog is open and `badge` is visible in an unminimized window.
    static bool may_open(const QWidget* badge);

    // Creates a hidden, delete-on-close frame parented to `badge`'s window.
    explicit UpdateNotice(QWidget* badge);

    // Positions, shows, raises, and announces the notice to assistive tech.
    void open();

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    // Repositions the card when `badge` or any ancestor moves or resizes.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    // Anchors the top-right corner under `badge`, clamped inside the window.
    void place();

    QPointer<QWidget> badge_;
    QPointer<QWidget> focus_before_;  // widget focused before focus entered this card
};

}  // namespace vml::app

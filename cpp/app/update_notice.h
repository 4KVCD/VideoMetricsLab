// A recommended or important update's panel opened by itself, under its badge,
// once for each version offered (UpdateOffer::open_by_itself). Not a popup, as the
// panel a press on the badge opens is (PopupPanel): a popup takes the
// keyboard and the next press from whatever the user is doing. This is a
// frame of the window, over its other contents, which leaves the focus where
// it is and stays until it is closed. Once the focus is in it, Esc closes it,
// as it does a popup; closed, it gives the focus back.
#pragma once

#include <QFrame>
#include <QPointer>

namespace vml::app {

class UpdateNotice : public QFrame {
public:
    // Whether one may open under `badge` now: not while a dialog or a popup
    // is open, nor while the window is not to be seen.
    static bool may_open(const QWidget* badge);

    // A frame of `badge`'s window, still empty and hidden. Deleted once closed.
    explicit UpdateNotice(QWidget* badge);

    // Shown under the badge, and said to a screen reader (its accessible name
    // and description).
    void open();

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    // Placed again as the badge moves or the window is resized.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    // Its right edge on the badge's, inside the window.
    void place();

    QPointer<QWidget> badge_;
    QPointer<QWidget> focus_before_;  // where the focus was before it came in here
};

}  // namespace vml::app

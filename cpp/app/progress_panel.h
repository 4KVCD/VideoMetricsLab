// The progress button's panel: what the run is doing, under the title
// bar's progress button (title_buttons.h). It replaces a QToolTip, which Qt
// sized once per text with its last character cut off, hid by itself after
// about 10 s, and lost as the run ended.
//
// A window of the app's own, drawn as Add/remove metrics' panel is (a card
// of the theme), that takes neither the focus nor the mouse: the pointer and
// the keys stay with the window. It opens as a tooltip does, once the pointer
// rests on the button (Qt's QEvent::ToolTip, after the style's tooltip
// delay), and at once as the button takes the focus from the keyboard. It
// stays open while the pointer is on the button or on the panel, and closes
// close_delay_ms after the pointer has left both, on Esc, on a press anywhere
// else, or as a focus that opened it leaves the button. Nothing else closes
// it: no timeout, no switch of tab or window. Each set_text is drawn at once,
// the panel sized to that text, its right edge under the button's.
#pragma once

#include <QFrame>
#include <QPointer>
#include <QString>

#include <functional>

class QTextDocument;
class QTimer;

namespace vml::app {

class ProgressPanel : public QFrame {
public:
    // How long the panel stays once the pointer has left the button and it:
    // time to cross the gap between them, or to come back.
    static constexpr int close_delay_ms = 400;

    // The panel of `anchor` (the progress button), its parent too.
    explicit ProgressPanel(QWidget* anchor);

    // The panel's text (rich text): drawn and sized at once while it is open,
    // kept for its opening otherwise. Its plain text is the accessible
    // description, the panel's and the button's.
    void set_text(const QString& html);
    const QString& text() const { return html_; }

    // Asked for as the panel is about to open: set_text with the text now.
    std::function<void()> opening;

    // Opens it under the anchor (opening first), or keeps it open.
    void open();

protected:
    bool event(QEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    void paintEvent(QPaintEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;

private:
    // The text laid out for the panel's font and screen, the panel sized to
    // it and placed under the anchor.
    void lay_out();
    // Closed unless the pointer is on the button or the panel, or a
    // keyboard focus that opened it is still on the button.
    void close_unless_wanted();
    int padding() const;

    QPointer<QWidget> anchor_;
    QTextDocument* document_;
    QTimer* closing_;
    QString html_;
    bool laid_out_ = false;  // html_ in the document at the current font
    bool by_focus_ = false;  // opened by the button's keyboard focus
};

}  // namespace vml::app

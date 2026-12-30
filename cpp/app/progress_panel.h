// Floating rich-text progress panel anchored under the title bar's progress
// button (title_buttons.h). Replaces QToolTip (which clipped text, timed out
// after ~10 s, and disappeared on run end) with a non-activating themed card
// that resizes live, stays open while hovered or keyboard-focused, and closes
// after `close_delay_ms`, on Esc, or on an outside click.
#pragma once

#include <QFrame>
#include <QPointer>
#include <QString>

#include <functional>

class QScrollArea;
class QTextDocument;
class QTimer;

namespace vml::app {

class ProgressPanel : public QFrame {
public:
    // Grace period after pointer leaves both anchor and panel before hiding.
    static constexpr int close_delay_ms = 400;

    explicit ProgressPanel(QWidget* anchor);

    // Update HTML content (and accessible description on both panel and anchor);
    // re-lays out immediately if visible.
    void set_text(const QString& html);
    const QString& text() const { return html_; }

    // Callback invoked right before opening so the caller can refresh `set_text`.
    std::function<void()> opening;

    // Refresh via `opening` and show positioned under the anchor.
    void open();

protected:
    bool event(QEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;

private:
    void lay_out();
    void close_unless_wanted();
    bool scroll_key(QEvent* event);

    QPointer<QWidget> anchor_;
    QScrollArea* scroll_;
    QTextDocument* document_;
    QTimer* closing_;
    QString html_;
    bool laid_out_ = false;  // True when `document_` matches `html_` and current font.
    bool by_focus_ = false;  // True if opened via keyboard focus on the anchor.
};

}  // namespace vml::app

// Base class for button-anchored Qt::Popup panels (MetricsPanel, ExportPanel).
// Closes on outside press, Esc, or re-clicking its anchor button, and holds
// the anchor button visually pressed while open (see docs/ARCHITECTURE.md).
#pragma once

#include <QFrame>
#include <QPointer>

#include <functional>

class QAbstractButton;
class QHideEvent;
class QKeyEvent;
class QMouseEvent;
class QShowEvent;

namespace vml::app {

class PopupPanel : public QFrame {
    Q_OBJECT

public:
    explicit PopupPanel(QWidget* parent = nullptr);
    ~PopupPanel() override;

    // Associate an anchor widget: clicking it while open closes the panel
    // without re-opening, and button anchors stay visually pressed while open.
    void set_anchor(QWidget* anchor);

    // Trigger `open` on `button`'s press (matching QMenu feel without release
    // lag) and install a filter that swallows the closing click on the anchor.
    static void open_on_press(QAbstractButton* button, std::function<void()> open);

    // Position and show below `anchor` (right-aligned by default, or left-aligned
    // when `left_edges` is true), flipping above if out of screen room.
    void open_under(QWidget* anchor, bool left_edges = false);

protected:
    void hideEvent(QHideEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void showEvent(QShowEvent* event) override;

    // Whether `event`, a press outside this panel, is on `control`. If so, Qt is kept from passing it on to it.
    bool takes_press_on(QWidget* control, const QMouseEvent& event);

private:
    void hold_anchor_down(bool down);

    QPointer<QWidget> anchor_;
    QMetaObject::Connection anchor_released_;
};

}  // namespace vml::app

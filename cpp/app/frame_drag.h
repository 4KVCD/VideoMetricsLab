// Left-button drag-to-pan helper for zoomed frame views, managing hand cursors and deltas.
#pragma once

#include <QPointF>
#include <QWidget>

#include <functional>
#include <optional>

class QMouseEvent;

namespace vml::app {

class FrameDrag {
public:
    FrameDrag(QWidget& widget, std::function<bool()> can_drag, std::function<void(QPointF)> moved);

    // Sets open-hand cursor when pannable (no-op while actively dragging).
    void refresh_cursor();

    // Mouse event handlers; return true if the event was consumed.
    bool press(QMouseEvent* event);
    bool move(QMouseEvent* event);
    bool release(QMouseEvent* event);

private:
    QWidget& widget_;
    std::function<bool()> can_drag_;
    std::function<void(QPointF)> moved_;
    std::optional<QPointF> from_;
};

// Still and playback surfaces share click focus and left-button panning.
class PannableFrame : public QWidget {
public:
    void refresh_cursor() { drag_.refresh_cursor(); }

protected:
    PannableFrame(QWidget* parent, std::function<bool()> can_drag, std::function<void(QPointF)> moved);
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

private:
    FrameDrag drag_;
};

}  // namespace vml::app

// The pointer's moves over a graph, reported once a frame of the screen: a
// mouse reports far more, and each would draw the crosshair and the readout
// again.
#pragma once

#include <QElapsedTimer>
#include <QObject>
#include <QPoint>

#include <optional>

class QTimer;
class QWidget;

namespace vml::app {

class HoverPacer final : public QObject {
    Q_OBJECT

public:
    // For the pointer over `over`, whose child it is, at the pace of the
    // screen that is on.
    explicit HoverPacer(QWidget* over);

    // The pointer is at `pos`: reported now, or with this frame of the
    // screen where the last report's is not over, the newest place alone.
    void move(QPoint pos);
    // The pointer left, or drags: what was still to be reported is not.
    void forget();

signals:
    void report(QPoint pos);

private:
    bool waiting_for_frame() const;
    void ask_for_frame();
    void on_frame();

    QWidget* over_;
    // Up shortly before the next frame: the last move since is reported.
    QTimer* pace_ = nullptr;
    std::optional<QPoint> pending_;
    bool asked_ = false;
    QElapsedTimer asked_at_;
    unsigned request_ = 0;  // the frame asked for last, of those still to come
};

}  // namespace vml::app

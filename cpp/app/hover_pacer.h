// Paces chart hover updates to the display refresh rate so high-polling mice
// do not trigger redundant crosshair and readout repaints.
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
    // Tracks hover events over `over` (which also owns this object) at its screen's refresh rate.
    explicit HoverPacer(QWidget* over);

    // Records a pointer position: emits immediately if idle, otherwise coalesces
    // to the latest position for the next display frame.
    void move(QPoint pos);
    // Cancels any pending report (e.g. pointer left or drag started).
    void forget();

signals:
    void report(QPoint pos);

private:
    bool waiting_for_frame() const;
    void ask_for_frame();
    void on_frame();

    QWidget* over_;
    // Fires shortly before the next display frame to emit the latest coalesced position.
    QTimer* pace_ = nullptr;
    std::optional<QPoint> pending_;
    bool asked_ = false;
    QElapsedTimer asked_at_;
    unsigned request_ = 0;  // Generation counter to ignore stale frame callbacks.
};

}  // namespace vml::app

#include "hover_pacer.h"

#include <QTimer>
#include <QWidget>

#include <algorithm>

#include "screen_frame_clock.h"

namespace vml::app {

namespace {

// How long the pointer waits for a frame of the screen that was asked for, in frames, should none come.
constexpr int frames_without_a_frame = 3;
// How long before a frame of the screen the pointer is reported. Measured at
// 120 Hz on a busy PC: 97-100% of the frames got one report at 4 ms, against
// 95-99% at 3 ms and 75-99% at 2 ms; the report takes about 0.8 ms.
constexpr int lead_ms = 4;

}  // namespace

HoverPacer::HoverPacer(QWidget* over) : QObject(over), over_(over) {
    pace_ = new QTimer(this);
    pace_->setSingleShot(true);
    pace_->setTimerType(Qt::PreciseTimer);
    connect(pace_, &QTimer::timeout, this, [this] {
        if (pending_) {
            const QPoint pos = *pending_;
            pending_.reset();
            emit report(pos);
        }
    });
}

void HoverPacer::move(QPoint pos) {
    if (waiting_for_frame()) {
        pending_ = pos;  // reported at this frame's time
        return;
    }
    emit report(pos);
    ask_for_frame();
}

bool HoverPacer::waiting_for_frame() const {
    return asked_ && asked_at_.elapsed() < frames_without_a_frame * frame_ms(*over_);
}

void HoverPacer::ask_for_frame() {
    // A mouse reports far more moves than a screen shows: each would repaint
    // the readout, 500 times a second while the pointer sweeps the chart,
    // keeping a core busy. So the pointer is reported once a frame of the
    // screen. A timer cannot keep to that: it drifts against the frames, and a
    // whole frame's wait (8.8 ms against a 120 Hz screen's 8.33) left 6-9% of
    // them without a new position.
    ScreenFrameClock& clock = ScreenFrameClock::instance();
    const unsigned request = ++request_;
    asked_ = true;
    asked_at_.start();
    connect(
        &clock, &ScreenFrameClock::frame_started, this,
        [this, request] {
            if (request == request_) {  // not one asked for before the pointer left
                on_frame();
            }
        },
        Qt::SingleShotConnection);
    clock.request_frame(over_->window()->windowHandle());
}

void HoverPacer::on_frame() {
    asked_ = false;
    if (!pending_) {
        return;  // the pointer has stopped: its next move is reported at once
    }
    // The next frame is asked for now: asked for after the report, close to the
    // frame's end, it can come a frame late (61-96% of a 120 Hz screen's frames
    // got a report).
    ask_for_frame();
    // The report is made shortly before the next frame, so that the frame shows
    // the pointer's newest position: made now, it would be nearly a frame old.
    pace_->start(std::max(0, frame_ms(*over_) - lead_ms));
}

void HoverPacer::forget() {
    ++request_;
    asked_ = false;
    pace_->stop();
    pending_.reset();
}

}  // namespace vml::app

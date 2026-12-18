#include "hover_pacer.h"

#include <QTimer>
#include <QWidget>

#include <algorithm>

#include "screen_frame_clock.h"

namespace vml::app {

namespace {

// Maximum frames to wait for a ScreenFrameClock callback before timing out.
constexpr int frames_without_a_frame = 3;
// Lead time before the next display frame to emit the coalesced hover position.
// Tuned at 120 Hz under load (~0.8 ms report cost): 4 ms hit 97-100% of frames
// vs 95-99% at 3 ms and 75-99% at 2 ms.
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
        pending_ = pos;  // Coalesce until the next frame's report window.
        return;
    }
    emit report(pos);
    ask_for_frame();
}

bool HoverPacer::waiting_for_frame() const {
    return asked_ && asked_at_.elapsed() < frames_without_a_frame * frame_ms(*over_);
}

void HoverPacer::ask_for_frame() {
    // Sync hover reports to ScreenFrameClock rather than a free-running timer:
    // high-rate mice (~500 Hz) waste CPU repainting, while a fixed timer drifts
    // against display vblank (missing 6-9% of frames at 120 Hz).
    ScreenFrameClock& clock = ScreenFrameClock::instance();
    const unsigned request = ++request_;
    asked_ = true;
    asked_at_.start();
    connect(
        &clock, &ScreenFrameClock::frame_started, this,
        [this, request] {
            if (request == request_) {  // Ignore stale callback after forget().
                on_frame();
            }
        },
        Qt::SingleShotConnection);
    clock.request_frame(over_->window()->windowHandle());
}

void HoverPacer::on_frame() {
    asked_ = false;
    if (!pending_) {
        return;  // Pointer stopped; next move reports immediately.
    }
    // Request the following frame before scheduling the timer; requesting after
    // the report (near frame end) risks slipping a frame at 120 Hz.
    ask_for_frame();
    // Defer the report until shortly before the next frame so it uses the freshest position.
    pace_->start(std::max(0, frame_ms(*over_) - lead_ms));
}

void HoverPacer::forget() {
    ++request_;
    asked_ = false;
    pace_->stop();
    pending_.reset();
}

}  // namespace vml::app

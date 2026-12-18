#include "screen_frame_clock.h"

#include <QCoreApplication>
#include <QEvent>
#include <QPointer>
#include <QScreen>
#include <QWidget>
#include <QWindow>

#include <algorithm>

#ifdef Q_OS_WIN
#include <dwmapi.h>
#endif

namespace vml::app {

int frame_ms(const QWidget& widget) {
    const QScreen* screen = widget.screen();
    const double rate = screen != nullptr ? screen->refreshRate() : 60.0;
    return static_cast<int>(1000.0 / std::clamp(rate, 30.0, 500.0));
}

ScreenFrameClock& ScreenFrameClock::instance() {
    static QPointer<ScreenFrameClock> clock;
    if (clock == nullptr) {
        clock = new ScreenFrameClock(QCoreApplication::instance());
    }
    return *clock;
}

ScreenFrameClock::ScreenFrameClock(QObject* parent) : QObject(parent) {}

#ifdef Q_OS_WIN

// On Windows, QWindow::requestUpdate() on a widget window falls back to a 5 ms timer.
// Wait on DwmFlush() on a dedicated thread to sync with the DWM compositor instead.

ScreenFrameClock::~ScreenFrameClock() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_one();
    if (waiter_.joinable()) {
        waiter_.join();
    }
}

void ScreenFrameClock::request_frame(QWindow* /*window*/) {
    if (!waiter_.joinable()) {
        waiter_ = std::thread([this] { wait_for_frames(); });
    }
    {
        const std::lock_guard lock(mutex_);
        frame_wanted_ = true;
    }
    wake_.notify_one();
}

void ScreenFrameClock::wait_for_frames() {
    std::unique_lock lock(mutex_);
    while (true) {
        wake_.wait(lock, [this] { return frame_wanted_ || stopping_; });
        if (stopping_) {
            return;
        }
        frame_wanted_ = false;
        lock.unlock();
        DwmFlush();
        QMetaObject::invokeMethod(this, [this] { emit frame_started(); }, Qt::QueuedConnection);
        lock.lock();
    }
}

#else

// On macOS/Linux, QWindow::requestUpdate() hooks into the display link / compositor.
ScreenFrameClock::~ScreenFrameClock() = default;

void ScreenFrameClock::request_frame(QWindow* window) {
    if (window != nullptr) {
        window->installEventFilter(this);  // Idempotent; Qt avoids duplicate filters
        window->requestUpdate();
    }
}

bool ScreenFrameClock::eventFilter(QObject* /*watched*/, QEvent* event) {
    if (event->type() == QEvent::UpdateRequest) {
        emit frame_started();
    }
    return false;
}

#endif

}  // namespace vml::app

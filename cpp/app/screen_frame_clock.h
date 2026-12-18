// Display-refresh frame clock for animations that must step in sync with the monitor's
// vsync rather than drifting on integer-millisecond QTimers.
#pragma once

#include <QObject>

#ifdef Q_OS_WIN
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

class QWidget;
class QWindow;

namespace vml::app {

// Returns one display frame interval in whole milliseconds for the screen hosting `widget`.
int frame_ms(const QWidget& widget);

class ScreenFrameClock : public QObject {
    Q_OBJECT

public:
    // Process-wide singleton clock. Must be used on the UI thread only.
    static ScreenFrameClock& instance();
    ~ScreenFrameClock() override;

    // Requests a single frame_started() signal on the next vsync of `window`'s screen.
    // On-demand so idle windows do no work; no-op when `window` is null.
    void request_frame(QWindow* window);

signals:
    void frame_started();

private:
    explicit ScreenFrameClock(QObject* parent);

#ifdef Q_OS_WIN
    void wait_for_frames();

    std::thread waiter_;  // Started lazily on the first request_frame() call
    std::mutex mutex_;
    std::condition_variable wake_;
    bool frame_wanted_ = false;
    bool stopping_ = false;
#else
    bool eventFilter(QObject* watched, QEvent* event) override;
#endif
};

}  // namespace vml::app

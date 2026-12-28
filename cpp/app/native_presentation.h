// Paced GPU presenter for Video Compare's native playback: D3D11 swapchain via
// d3d11_tonemap.dll on Windows, CAMetalLayer on macOS (native_presentation_mac.mm).
//
// A dedicated presenter thread waits lock-free for the next swapchain/drawable
// slot and acquires the device lock only while drawing, preventing decoder stalls.
#pragma once

#include <QString>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "native_frame.h"

#ifdef _WIN32
struct HWND__;
#endif

namespace vml::app {

class NativeDevice;

// Native host handle: HWND on Windows, NSView* on macOS (from QWidget::winId()).
#ifdef _WIN32
using NativeWindowHandle = HWND__*;
#else
using NativeWindowHandle = void*;
#endif

// Abstract frame output interface implemented by NativePresentation (and test fakes).
class NativeOutput {
public:
    // Source crop rect (frame pixels) and destination rect (device pixels), as {x, y, w, h}.
    struct Placement {
        std::array<int, 4> source{};
        std::array<int, 4> target{};
        bool operator==(const Placement&) const = default;
    };

    virtual ~NativeOutput() = default;
    // Queue `frame` for the next display refresh with optional HDR/tonemap `shading`.
    virtual void present(NativeFramePtr frame, const Placement& placement,
                         const std::optional<std::array<float, 16>>& shading) = 0;
    // Non-empty if presentation stopped due to an error.
    virtual std::optional<QString> error() const = 0;
};

class NativePresentation : public NativeOutput {
public:
    // Returns an error message if the presenter is unavailable, or nullopt if usable.
    static std::optional<QString> unavailable();
    // Pre-compile presenter shaders once per process (~10 ms saved on first open).
    static void prepare();

    // Create a presenter over `window` on `device` (10-bit swapchain if `hdr_display`).
    // Throws std::runtime_error on failure.
    NativePresentation(std::shared_ptr<NativeDevice> device, NativeWindowHandle window, bool hdr_display);
    ~NativePresentation() override;
    NativePresentation(const NativePresentation&) = delete;
    NativePresentation& operator=(const NativePresentation&) = delete;

    void present(NativeFramePtr frame, const Placement& placement,
                 const std::optional<std::array<float, 16>>& shading) override;
    std::optional<QString> error() const override;
    // Presenter display name for the status line.
#ifdef _WIN32
    static QString name() { return QStringLiteral("Direct3D 11"); }
#else
    static QString name() { return QStringLiteral("Metal"); }
#endif

private:
    struct Due {
        NativeFramePtr frame;
        Placement placement;
        std::optional<std::array<float, 16>> shading;
        // PTS delta from the previous handed-over frame (dropped or drawn).
        std::int64_t step_ns;
        std::chrono::steady_clock::time_point handed;
    };
    void follow_window();
    void stop_and_join();
    bool wait_for_frame();
    void present_paced();
    void draw(const Due& due);

    std::shared_ptr<NativeDevice> device_;
    NativeWindowHandle window_ = nullptr;
    void* presenter_ = nullptr;
    mutable std::mutex mutex_;
    std::condition_variable due_ready_;
    std::deque<Due> due_;
    std::int64_t handed_ns_ = 0;  // PTS of last handed-over frame.
    bool stopping_ = false;
    std::optional<QString> error_;
#ifndef _WIN32
    // Active id<CAMetalDrawable> during draw() on the presenter thread.
    void* current_drawable_ = nullptr;
#endif
    std::thread thread_;
};

}  // namespace vml::app

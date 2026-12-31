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

#include "native_playback_parts.h"

class QWidget;

namespace vml::app {

class NativeDevice;
struct PresentationState;

class NativePresentation final : public NativeOutput {
public:
    // Returns an error message if the presenter is unavailable, or nullopt if usable.
    static std::optional<QString> unavailable();
    // Pre-compile presenter shaders once per process (~10 ms saved on first open).
    static void prepare();

    // Create a presenter over `host` on `device` (10-bit swapchain if `hdr_display`).
    // Throws std::runtime_error on failure.
    NativePresentation(std::shared_ptr<NativeDevice> device, QWidget& host, bool hdr_display);
    ~NativePresentation() override;
    NativePresentation(const NativePresentation&) = delete;
    NativePresentation& operator=(const NativePresentation&) = delete;

    void present(NativeFramePtr frame, const Placement& placement,
                 const std::optional<std::array<float, 16>>& shading) override;
    void discard_pending() override;
    std::optional<QString> error() const override;
    QString name() const override;
#ifdef __linux__
    void describe(playback::Native& status, bool source) const override;
#endif
    // Diagnostics available even if the presenter could not be constructed.
    static const char* backend();
    static const char* module();

private:
#ifdef __linux__
    // Owned by the host QWidget. NativePool destroys the host on the Qt
    // thread after its background audio and presentation teardown.
    PresentationState* state_;
#else
    struct Due {
        NativeFramePtr frame;
        Placement placement;
        std::optional<std::array<float, 16>> shading;
        // PTS delta from the previous handed-over frame (dropped or drawn).
        std::int64_t step_ns;
        std::chrono::steady_clock::time_point handed;
    };
    void follow_window();
    void attach(QWidget& host, bool hdr_display);
    bool wait_for_frame();
    void present_paced();
    void draw(const Due& due);

    std::shared_ptr<NativeDevice> device_;
    mutable std::mutex mutex_;
    std::condition_variable due_ready_;
    std::deque<Due> due_;
    std::optional<std::int64_t> handed_ns_;  // PTS of last handed-over frame.
    bool stopping_ = false;
    std::optional<QString> error_;
    // Release callbacks before destroying their queue and synchronization.
    // The platform owns its window handles and thread-specific teardown.
    struct Retire {
        void operator()(PresentationState* state) const;
    };
    std::unique_ptr<PresentationState, Retire> state_;
    std::thread thread_;
#endif
};

}  // namespace vml::app

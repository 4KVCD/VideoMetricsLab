#include "native_backend.h"

#include <QGuiApplication>
#include <QtConcurrent/QtConcurrentRun>

#include <atomic>
#include <mutex>

#include "native_codec.h"
#include "native_decoder.h"
#include "ffmpeg_runtime.h"
#include "native_device.h"
#include "native_presentation.h"
#include "native_soundtrack.h"
#include "vml/video_playback.h"

namespace vml::app::native_backend {

namespace {

std::atomic<bool>& native_loaded() {
    static std::atomic<bool> loaded{false};
    return loaded;
}

// Shared state for async load() until unload().
struct Loading {
    std::mutex mutex;
    std::optional<QFuture<void>> future;
};

Loading& native_loading() {
    static Loading loading;
    return loading;
}

}  // namespace

QFuture<void> load() {
    Loading& state = native_loading();
    const std::lock_guard lock(state.mutex);
    std::optional<QFuture<void>>& loading = state.future;
    if (!loading) {
        loading = QtConcurrent::run([] {
            if (!unavailable()) {
                try {
                    (void)NativeDevice::shared();
                    NativePresentation::prepare();
                } catch (const std::exception&) {
                    // Errors will be reported when playback actually starts.
                }
            }
            native_loaded() = true;
        });
    }
    return *loading;
}

bool unload() {
    {
        Loading& state = native_loading();
        const std::lock_guard lock(state.mutex);
        if (state.future && !state.future->isFinished()) {
            return false;
        }
        state.future.reset();
        native_loaded() = false;
    }
    NativeDevice::release_shared();
    return true;
}

bool loaded() {
    return native_loaded() || QGuiApplication::platformName() == QStringLiteral("offscreen");
}

std::optional<QString> unavailable() {
    if (QGuiApplication::platformName() == QStringLiteral("offscreen")) {
        // Disable native windows on the offscreen platform (also keeps headless
        // tests from initializing GPU drivers).
        return QStringLiteral("native video output is disabled by the offscreen Qt platform");
    }
    if (const std::optional<std::string> problem = load_ffmpeg_libraries()) {
        return QString::fromStdString(*problem);
    }
    return NativePresentation::unavailable();
}

NativePool::Parts default_parts(const PreviewColorSettings& colors) {
    const std::shared_ptr<NativeDevice> device = NativeDevice::shared();
    NativePool::Parts parts;
    parts.player = device->hardware() ? QString::fromLatin1(native_codec(*device->hardware()).player)
                                      : QStringLiteral("FFmpeg");
    parts.make_video = [device](const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& wanted,
                                int position_ms, QObject* owner) -> NativeVideo* {
        auto output = wanted;
#ifdef __linux__
        // Always prepare the SDR transform for the OpenGL fallback. The
        // separate Vulkan surface negotiates HDR for each output.
        output.display_hdr_enabled = false;
#endif
        return new FfmpegNativeVideo(device, comparison, side, output, position_ms, owner);
    };
#ifdef __linux__
    const bool hdr_display = colors.mode == PreviewColorMode::display_aware;
#else
    const bool hdr_display = colors.display_hdr_enabled == true;
#endif
    parts.make_presentation = [device, hdr_display](PairedFrameWidget& surface) -> std::unique_ptr<NativeOutput> {
        return std::make_unique<NativePresentation>(device, surface, hdr_display);
    };
    parts.make_soundtrack = [](const FrameComparison& source, int position_ms,
                               bool enabled) -> std::unique_ptr<Soundtrack> {
        return std::make_unique<FfmpegSoundtrack>(frame_input_path(source, FrameSide::source), position_ms, enabled);
    };
    return parts;
}

}  // namespace vml::app::native_backend

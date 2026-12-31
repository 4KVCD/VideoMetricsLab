// The playback controller pairs frames and follows the soundtrack without
// loading a decoder library or knowing which device presents the pictures.
#pragma once

#include <QString>
#include <QThread>

#include <array>
#include <optional>

#include "native_frame.h"
#include "playback_status.h"

namespace vml::app {

// What changed since the last poll: the way of decoding, an error, the video's end.
struct NativeUpdate {
    std::optional<playback::NativeDecoding> decoding;
    std::optional<QString> error;
    bool ended = false;
};

// Abstract decoder thread interface consumed by NativePool.
class NativeVideo : public QThread {
    Q_OBJECT

public:
    using QThread::QThread;
    // Queue a seek to `position_ms` (relative to first frame), replacing any pending seek.
    virtual void seek(int position_ms) = 0;
    // True while a queued seek has not yet been executed on the decoder thread.
    virtual bool seeking() const = 0;
    // Pull the next decoded frame, or nullptr if none is ready.
    virtual NativeFramePtr try_pull() = 0;
    virtual NativeUpdate poll() = 0;
    // File-timeline timestamp of the video's first frame, once known.
    virtual std::optional<int> first_frame_ms() const = 0;
    // Shader constants for tone mapping / colour conversion, if any.
    virtual const std::optional<std::array<float, 16>>& shading() const = 0;
    // Request cancellation; thread exits asynchronously.
    virtual void cancel() = 0;
};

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
    virtual QString name() const = 0;
    // Decoder metadata precedes output negotiation. Update the displayed
    // copy only, leaving both decoders ready for a change of surface.
    virtual void describe(playback::Native& status, bool) const { status.presenter = name(); }
    // Queue `frame` for the next display refresh with optional HDR/tonemap `shading`.
    virtual void present(NativeFramePtr frame, const Placement& placement,
                         const std::optional<std::array<float, 16>>& shading) = 0;
    // Drop frames still waiting for a display slot. The GPU may already be drawing one.
    virtual void discard_pending() = 0;
    // Non-empty if presentation stopped due to an error.
    virtual std::optional<QString> error() const = 0;
};

// Read the clock and its validity together. A device can fail or finish
// preroll between any two calls from the UI thread.
enum class SoundState { prerolling, ready, failed };

struct SoundSample {
    SoundState state = SoundState::prerolling;
    std::optional<double> position_ms;  // Interpolated time from the first picture.
    std::optional<double> reading_ms;   // Raw time for detecting decoder lag.
};

// Abstract soundtrack interface consumed by NativePool.
class Soundtrack {
public:
    virtual ~Soundtrack() = default;
    virtual SoundSample poll() = 0;
    // Reason audio is unavailable, if failed.
    virtual std::optional<playback::NoSound> failed() const = 0;
    virtual void set_failed(const playback::NoSound& why) = 0;
    // Clear a transient failure (e.g. preroll timeout) so the next seek/Play retries.
    virtual void clear_failed() = 0;
    virtual int offset_ms() const = 0;
    // Align audio clock to the source's first-frame file offset and re-seek to `position_ms`.
    virtual void set_offset(int first_ms, int position_ms) = 0;
    virtual void set_playing(bool playing) = 0;
    virtual void seek(int position_ms) = 0;
    // Mute/unmute output (clock keeps advancing when muted).
    virtual void set_enabled(bool enabled) = 0;
};

}  // namespace vml::app

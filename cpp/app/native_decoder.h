// Background video decoder thread for Video Compare's native playback.
// Demuxes with libavformat and decodes via hardware (D3D11VA on Windows,
// VideoToolbox on macOS) or software (FFmpeg, dav1d for AV1, splot for AV2),
// timing frames relative to the video's first frame. Decodes up to one frame
// ahead and coalesces seek requests on its worker thread.
#pragma once

#include <QThread>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "decoder_mailbox.h"
#include "native_frame.h"
#include "vml/frame_extract.h"
#include "vml/native_playback.h"

namespace vml::app {

class NativeDevice;

// Duplicate the last luma column/row into the even padding of an NV12/P010
// upload texture when a software-decoded picture has odd dimensions, avoiding
// uninitialized edge pixels during bilinear filtering.
void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample);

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

class FfmpegNativeVideo : public NativeVideo {
    Q_OBJECT

public:
    // Decode `side` of `comparison` starting at `position_ms` on `device`.
    FfmpegNativeVideo(std::shared_ptr<NativeDevice> device, FrameComparison comparison, FrameSide side,
                      const PreviewColorSettings& colors, int position_ms, QObject* parent = nullptr);
    ~FfmpegNativeVideo() override;

    void seek(int position_ms) override { mailbox_.seek(position_ms); }
    bool seeking() const override { return mailbox_.seeking(); }
    NativeFramePtr try_pull() override { return mailbox_.try_pull(); }
    NativeUpdate poll() override { return mailbox_.poll(); }
    std::optional<int> first_frame_ms() const override { return mailbox_.first_frame_ms(); }
    const std::optional<std::array<float, 16>>& shading() const override { return shading_; }
    void cancel() override { mailbox_.cancel(); }

    struct Decoding;

protected:
    void run() override;

private:
    class Session;

    std::shared_ptr<NativeDevice> device_;
    FrameComparison comparison_;
    FrameSide side_;
    std::optional<std::array<float, 16>> shading_;
    NativeShading shaded_ = NativeShading::none;
    // Target size when downscaling the reference to match the test video.
    std::optional<Size> scale_to_;
    // Lead offset (ns) aligning this video's timeline to the reference's.
    std::int64_t lead_ns_ = 0;

    DecoderMailbox mailbox_;
};

}  // namespace vml::app

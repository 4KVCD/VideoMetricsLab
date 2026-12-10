// One video of a comparison decoded for Video Compare's native playback. It
// is read with libavformat and decoded by the GPU's video decoding
// (Direct3D 11's on the presenter's device; VideoToolbox's on macOS) where
// the GPU decodes the video, else by FFmpeg's software decoder (dav1d for
// AV1, native_dav1d.h) and uploaded. Its frames
// are timed from the video's first frame (a raw stream's, which have no
// times, are counted from its start). It decodes freely, at most a frame
// ahead of what is taken; seeks are made on its thread, only the latest one
// asked for.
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

// A software-decoded picture of an odd width or height is written into
// NV12's or P010's even sizes, one column or row larger: this repeats the
// picture's last luma column and row (`sample` bytes a sample, `pitch` bytes
// a row) into that one, so that nothing unwritten lies at its edge to be
// filtered in when it is drawn or scaled. The chroma planes already cover it.
void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample);

// The decoder as the playback pool uses it.
class NativeVideo : public QThread {
    Q_OBJECT

public:
    using QThread::QThread;
    // Asks for the frames from `position_ms` (counted from the video's first
    // frame) on: the latest seek asked for replaces any not yet made.
    virtual void seek(int position_ms) = 0;
    // Whether the last seek asked for is still to be made: until it is,
    // frames from before it can still come.
    virtual bool seeking() const = 0;
    // The next frame decoded, or nothing yet.
    virtual NativeFramePtr try_pull() = 0;
    virtual NativeUpdate poll() = 0;
    // Where the video's first frame is on the file's timeline, once known.
    virtual std::optional<int> first_frame_ms() const = 0;
    // How the presenter's shader shows this video's frames.
    virtual const std::optional<std::array<float, 16>>& shading() const = 0;
    // Stops it soon; it finishes on its own thread.
    virtual void cancel() = 0;
};

class FfmpegNativeVideo : public NativeVideo {
    Q_OBJECT

public:
    // `comparison`'s `side`, from `position_ms` on, decoded on `device`.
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

    // One opening of the video (native_decoder.cpp).
    struct Decoding;

protected:
    void run() override;

private:
    // One playing of the video on its thread (native_decoder.cpp).
    class Session;

    std::shared_ptr<NativeDevice> device_;
    FrameComparison comparison_;
    FrameSide side_;
    std::optional<std::array<float, 16>> shading_;
    NativeShading shaded_ = NativeShading::none;
    // The size the source is scaled down to, when it is.
    std::optional<Size> scale_to_;
    // How far the video's frames are from the reference's (side_lead), as a
    // time: its frames' times are counted on the reference's.
    std::int64_t lead_ns_ = 0;

    DecoderMailbox mailbox_;
};

}  // namespace vml::app

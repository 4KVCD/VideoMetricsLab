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

#include <QString>
#include <QThread>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "vml/frame_extract.h"
#include "vml/native_playback.h"

#ifdef _WIN32
struct ID3D11Texture2D;
#else
struct __CVBuffer;
#endif

namespace vml::app {

class NativeDevice;

// The decoded frames of one video each holder keeps at most, which size the
// GPU decoders' surface pools (native_decoder.cpp): ready in the decoder to
// be taken; kept by the playback pool (two frames before the one shown, that
// one and two after it); waiting for the presenter to draw them.
constexpr std::size_t decoder_ready_frames = 1;
constexpr std::size_t pool_kept_frames = 5;
constexpr std::size_t presenter_waiting_frames = 2;

// A software-decoded picture of an odd width or height is written into
// NV12's or P010's even sizes, one column or row larger: this repeats the
// picture's last luma column and row (`sample` bytes a sample, `pitch` bytes
// a row) into that one, so that nothing unwritten lies at its edge to be
// filtered in when it is drawn or scaled. The chroma planes already cover it.
void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample);

// A decoded frame on the GPU: a slice of a decoder's texture array, or the
// upload of a picture decoded in software, in NV12 or P010 (on macOS a
// VideoToolbox pixel buffer, or one a software picture is written to, in
// their layouts). It stays valid while anything holds it.
struct NativeFrame {
    // From the video's first frame.
    std::int64_t time_ns = 0;
#ifdef _WIN32
    ID3D11Texture2D* texture = nullptr;
    unsigned subresource = 0;
#else
    // A CVPixelBufferRef.
    __CVBuffer* picture = nullptr;
#endif
    // The picture's size; its texture can be larger (a decoder pads it).
    int width = 0;
    int height = 0;
    bool ten_bit = false;
    // The name of its YUV matrix (yuv_matrix_name), and its range.
    std::string matrix = "bt709";
    bool full_range = false;
    // PQ video shown as it comes, in BT.2020 (on an HDR display): the
    // swapchain then takes HDR10.
    bool hdr10 = false;
    // Already cropped and scaled to the size it is shown at (the source
    // scaled down to the test video's size): drawn whole.
    bool prepared = false;
    // What keeps the texture (the picture): the decoder's frame, or the
    // uploaded texture.
    std::shared_ptr<void> keep;
};
using NativeFramePtr = std::shared_ptr<const NativeFrame>;

// What changed since the last poll: a status line, an error, the video's end.
struct NativeUpdate {
    std::optional<QString> status;
    std::optional<QString> error;
    bool ended = false;
};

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

    void seek(int position_ms) override;
    bool seeking() const override;
    NativeFramePtr try_pull() override;
    NativeUpdate poll() override;
    std::optional<int> first_frame_ms() const override;
    const std::optional<std::array<float, 16>>& shading() const override { return shading_; }
    void cancel() override;

    // For the tests: decodes in software from the start, as on a GPU without
    // a decoder for the video. Before start().
    void decode_in_software() { gpu_decoding_ = false; }

    // One opening of the video (native_decoder.cpp).
    struct Decoding;

protected:
    void run() override;

private:
    // One playing of the video on its thread (native_decoder.cpp).
    class Session;

    // Waits while a frame waits to be taken; false once cancelled or a seek
    // is asked for that can be made (once the first frame is known).
    bool wait_for_room();
    bool cancelled() const;
    // FFmpeg's reading asks it whether to stop: once cancelled (a file on a
    // slow disk would otherwise hold Cancel until its read ends).
    static int interrupted(void* self);
    void deliver(NativeFramePtr frame);
    void fail(const QString& error);

    std::shared_ptr<NativeDevice> device_;
    FrameComparison comparison_;
    FrameSide side_;
    std::optional<std::array<float, 16>> shading_;
    NativeShading shaded_ = NativeShading::none;
    // The size the source is scaled down to, when it is.
    std::optional<Size> scale_to_;
    bool gpu_decoding_ = true;
    // How far the video's frames are from the reference's (side_lead), as a
    // time: its frames' times are counted on the reference's.
    std::int64_t lead_ns_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<NativeFramePtr> frames_;
    bool cancelled_ = false;
    std::optional<int> wanted_ms_;  // a seek asked for, not yet made
    int seeks_asked_ = 0;
    int seeks_made_ = 0;
    std::optional<int> first_frame_ms_;  // set with the first frame: seeks can then be made
    std::optional<QString> status_;
    std::optional<QString> error_;
    bool ended_ = false;  // the end, reached since the last poll and the last seek asked
};

}  // namespace vml::app

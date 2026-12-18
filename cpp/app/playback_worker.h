// FFmpeg subprocess decode worker for Video Compare's fallback playback.
// One worker runs per active video (up to 3 frames ahead); VideoCompareView
// owns the master clock and drains frames via drain_through() without passing
// raw pixel buffers through Qt signals.
#pragma once

#include <QString>
#include <QThread>

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "playback_status.h"
#include "vml/cancel.h"
#include "vml/frame_extract.h"
#include "vml/hardware_decoding.h"
#include "vml/video_playback.h"

namespace vml::platform {
class ChildProcess;
}

namespace vml::app {

// Contiguous 8-bit RGBA frame buffer.
using FramePixels = std::shared_ptr<std::vector<unsigned char>>;

struct PlaybackFrame {
    long long number = 0;  // 0-based frame index from the video's start.
    FramePixels pixels;
};

// Abstract decoder interface used by VideoCompareView (mocked in tests).
class PlaybackDecoder : public QThread {
    Q_OBJECT

public:
    using QThread::QThread;

    virtual void cancel() = 0;
    // Pop and return all decoded frames with number <= `frame`.
    virtual std::vector<PlaybackFrame> drain_through(long long frame) = 0;
    // Return a consumed pixel buffer to the worker's spare pool.
    virtual void recycle(FramePixels pixels) = 0;
    virtual std::optional<long long> latest_frame_number() const = 0;

signals:
    void ready(const vml::app::playback::FfmpegDecoding& decoding);
    void failed(const QString& error);
};

// Background worker piping RGBA frames from FFmpeg (up to 3 frames ahead).
// Falls through playback_modes() on failure from the next undecoded frame so
// already-queued frames are never discarded or re-decoded.
class StreamDecodeWorker : public PlaybackDecoder {
    Q_OBJECT

public:
    // If `plan` is nullopt, hardware decoding capabilities are probed on the worker thread.
    StreamDecodeWorker(std::string ffmpeg, FrameComparison comparison, FrameSide side, long long start_frame,
                       PreviewColorSettings colors, std::optional<HardwareDecoding> plan,
                       std::optional<Size> maximum, QObject* parent = nullptr);
    ~StreamDecodeWorker() override;

    void cancel() override;
    std::vector<PlaybackFrame> drain_through(long long frame) override;
    void recycle(FramePixels pixels) override;
    std::optional<long long> latest_frame_number() const override;

    bool ended() const;
    QString error() const;

protected:
    void run() override;

private:
    struct Attempt {
        bool gave_frames = false;
        QString error;
        std::optional<int> exit_code;
        std::string error_output;
    };

    FramePixels buffer();
    bool put(long long frame, FramePixels pixels);
    bool cancelled() const;
    std::optional<Attempt> try_decoding(PlaybackProcessing processing, const HardwareDecoding& plan,
                                        long long& next_frame, const std::vector<QString>& errors);
    bool read_frames(platform::ChildProcess& process, PlaybackProcessing processing, long long& next_frame,
                     const std::vector<QString>& errors, Attempt& attempt);

    std::string ffmpeg_;
    FrameComparison comparison_;
    FrameSide side_;
    long long start_frame_;
    PreviewColorSettings colors_;
    std::optional<HardwareDecoding> plan_;
    std::optional<Size> maximum_;
    CancelToken cancel_;

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<PlaybackFrame> frames_;
    std::vector<FramePixels> spare_;
    std::size_t frame_bytes_ = 0;
    bool cancelled_ = false;
    bool ended_ = false;
    QString error_;
};

}  // namespace vml::app

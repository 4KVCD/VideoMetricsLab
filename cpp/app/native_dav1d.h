// Software AV1 (dav1d) and AV2 (splot) decoders for Video Compare's native
// playback (bundled FFmpeg lacks libdav1d and AV2 support). dav1d is loaded
// dynamically via native/dav1d/dav1d_api.h; splot via vml/splot_library.h.
#pragma once

#include <QString>

#include <memory>
#include <optional>
#include <string>

struct AVCodecParameters;
struct AVFrame;
struct AVPacket;

namespace vml::app {

// Common send/receive interface mirroring avcodec for software decoders.
class SoftwareVideo {
public:
    virtual ~SoftwareVideo() = default;
    // Feed a packet (or nullptr to signal EOF). Returns 0 or negative AVERROR.
    virtual int send(const AVPacket* packet) = 0;
    // Receive next decoded picture into `frame` (buffers valid until release()).
    // Returns 0, AVERROR(EAGAIN), AVERROR_EOF, or a negative error code.
    virtual int receive(AVFrame* frame) = 0;
    // Finish a retained picture once before upload. Seek preroll skips this.
    virtual int prepare_for_display(AVFrame*) { return 0; }
    // Release the most recently received picture's buffers.
    virtual void release() = 0;
    // Discard buffered packets and pictures for seeking.
    virtual void flush() = 0;
};

class Dav1dVideo : public SoftwareVideo {
public:
    // Returns an error message if dav1d is unavailable, or nullopt if usable.
    static std::optional<QString> unavailable();

    // Open a dav1d decoder for `stream` (feeding any sequence header from
    // extradata before the first packet and after each flush). Throws on failure.
    Dav1dVideo(const AVCodecParameters& stream, bool apply_grain, bool allow_defer = true);
    ~Dav1dVideo() override;
    int prepare_for_display(AVFrame* frame) override;
    Dav1dVideo(const Dav1dVideo&) = delete;
    Dav1dVideo& operator=(const Dav1dVideo&) = delete;

    int send(const AVPacket* packet) override;
    int receive(AVFrame* frame) override;
    void release() override;
    void flush() override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

class SplotVideo : public SoftwareVideo {
public:
    // Returns an error message if splot is unavailable, or nullopt if usable.
    static std::optional<QString> unavailable();

    // Open a splot AV2 decoder. Its pictures have the colour the stream states, else the video's `color_space`
    // and `color_range` (FFmpeg's names), which its container may have stated.
    // Throws std::runtime_error if splot is unavailable or fails to open.
    SplotVideo(bool apply_grain, const std::string& color_space, const std::string& color_range);
    ~SplotVideo() override;
    SplotVideo(const SplotVideo&) = delete;
    SplotVideo& operator=(const SplotVideo&) = delete;

    int send(const AVPacket* packet) override;
    int receive(AVFrame* frame) override;
    void release() override;
    void flush() override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml::app

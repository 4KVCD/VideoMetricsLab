// One video's frames read ahead from the pipe its FFmpeg writes them to, for VMAF on
// the GPU (gpu_attempt.h) and the perceptual metrics on the CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vml/libvmaf.h"

namespace vml {

// A video's frames that end inside one: its FFmpeg stopped writing mid-frame,
// as one that fails does, or one ended because the other failed
// (run_ffmpeg_pair). FFmpeg's failure, then, not the scoring's.
class FramesCutError : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// One video as FFmpeg's filter chain gives it: its frames as a YUV4MPEG
// stream (FFmpeg's yuv4mpegpipe output), or as bare frames one after the
// other (its rawvideo output), on a pipe this process serves. A thread reads
// the frames ahead into a few buffers; pull() gives them in order, and each
// is given back with release().
class StreamReader {
public:
    // How the frames come.
    enum class Framing {
        yuv4mpeg,  // a header line, then a "FRAME" line before each frame
        raw,       // nothing but the frames
    };

    // A reader of frames of `frame_bytes` each, its pipe's path ending in
    // `name`, with `buffers` buffers: the frame being used and those read
    // ahead (by default 3) before the feeder takes them. Throws
    // platform::PipeError.
    StreamReader(std::string_view name, std::size_t frame_bytes, Framing framing = Framing::yuv4mpeg,
                 std::size_t buffers = 4);
    ~StreamReader();
    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    // What FFmpeg writes to.
    const std::string& path() const;

    // The descriptor the FFmpeg writing to path() inherits, as
    // platform::InboundPipe::take_writer: -1 when it opens path() as a file.
    int take_writer();

    // Starts the reading thread.
    void start();

    // The next frame, or nullptr at the video's end. Throws LibvmafError
    // when the stream is not what FFmpeg writes.
    std::vector<std::uint8_t>* pull();

    // Gives a frame's buffer back for the next frame.
    void release(std::vector<std::uint8_t>* frame);

    // Says the comparison is over: whatever FFmpeg still writes is read and
    // dropped.
    void drop_rest();

    // Says FFmpeg has gone, so the reader stops waiting for more. FFmpeg
    // opens no output that got no frame, and one that never started opens
    // none: a wait for a writer that will not come ends here.
    void ffmpeg_ended();

    // Stops reading, even while waiting for FFmpeg.
    void stop();

    // Whether stop() came while the pipe was still being read: the app then
    // closed it, and an FFmpeg still writing into it fails because of that.
    bool stopped_while_reading() const;

    // Waits for the reading thread to end, and throws its error, if any.
    void join();

private:
    void read_frames();
    void read_yuv4mpeg_frames();
    void read_raw_frames();

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml

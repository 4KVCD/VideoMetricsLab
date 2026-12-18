// Threaded read-ahead pipe reader for decoded FFmpeg video frames, used by GPU
// VMAF (gpu_attempt.h) and CPU perceptual metrics.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vml/libvmaf.h"

namespace vml {

// Thrown when an FFmpeg pipe ends mid-frame (indicating FFmpeg exited or was
// aborted rather than a scoring error).
class FramesCutError : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// Reads YUV4MPEG (`yuv4mpegpipe`) or raw (`rawvideo`) frames from an FFmpeg
// pipe on a background thread into a bounded buffer pool. Consumers call pull()
// for frames in order and return buffers via release().
class StreamReader {
public:
    enum class Framing {
        yuv4mpeg,  // Y4M stream header + "FRAME\n" delimiter per frame
        raw,       // contiguous raw frame bytes
    };

    // Creates a pipe ending in `name` for `frame_bytes`-sized frames with a pool
    // of `buffers` buffers (1 in-use + read-ahead). Throws platform::PipeError.
    StreamReader(std::string_view name, std::size_t frame_bytes, Framing framing = Framing::yuv4mpeg,
                 std::size_t buffers = 4);
    ~StreamReader();
    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    // Pipe path passed to FFmpeg as its output destination.
    const std::string& path() const;

    // Returns the inheritable writer FD for FFmpeg (or -1 if FFmpeg opens path() directly).
    int take_writer();

    // Starts the background reader thread.
    void start();

    // Returns the next frame buffer, or nullptr at EOF. Throws LibvmafError on invalid framing.
    std::vector<std::uint8_t>* pull();

    // Returns a pulled frame buffer to the reader pool.
    void release(std::vector<std::uint8_t>* frame);

    // Drains and discards any remaining frames written by FFmpeg.
    void drop_rest();

    // Notifies the reader that FFmpeg has exited, unblocking any wait for a writer to connect.
    void ffmpeg_ended();

    // Immediately aborts reading (even while waiting for FFmpeg to connect).
    void stop();

    // True if stop() interrupted an active read (causing FFmpeg's pipe write to fail).
    bool stopped_while_reading() const;

    // Joins the background reader thread and rethrows any captured exception.
    void join();

private:
    void read_frames();
    void read_yuv4mpeg_frames();
    void read_raw_frames();

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml

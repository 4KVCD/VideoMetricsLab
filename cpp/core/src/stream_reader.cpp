#include "vml/stream_reader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "vml/app_log.h"
#include "vml/libvmaf.h"
#include "vml/platform/pipe.h"
#include "vml/threads.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_gpu");

// A queue of frame buffers between two threads. nullptr in it says that no
// more will come.
using BufferQueue = Channel<std::vector<std::uint8_t>*>;

// Fills `size` bytes at `into` from the pipe (read_full). False at the
// stream's end before the first byte; throws FramesCutError when it ends
// inside them.
bool read_exactly(platform::InboundPipe& pipe, std::uint8_t* into, std::size_t size) {
    const std::size_t filled = pipe.read_full(into, size);
    if (filled == size) {
        return true;
    }
    if (filled != 0) {
        throw FramesCutError("FFmpeg's frames ended inside one (" + std::to_string(filled) + " of " +
                             std::to_string(size) + " bytes)");
    }
    return false;
}

}  // namespace

struct StreamReader::State {
    State(std::string_view name, std::size_t frame_bytes, Framing framing, std::size_t buffer_count)
        : name(name),
          pipe(name, platform::frame_pipe_bytes),
          frame_bytes(frame_bytes),
          framing(framing),
          buffers(std::max<std::size_t>(1, buffer_count)) {
        for (std::vector<std::uint8_t>& buffer : buffers) {
            buffer.resize(frame_bytes);
            free.put(&buffer);
        }
    }

    std::string name;  // what the pipe's path ends in: "distorted", "reference"
    platform::InboundPipe pipe;
    std::size_t frame_bytes;
    Framing framing;
    // The frame being paired and those read ahead.
    std::vector<std::vector<std::uint8_t>> buffers;
    BufferQueue free;    // buffers to read into; nullptr: stop reading frames
    BufferQueue pixels;  // frames read; nullptr: the end
    std::atomic<bool> stopped{false};
    std::atomic<bool> connected{false};  // the wait for a writer is over (InboundPipe::connect)
    std::atomic<bool> finished{false};   // the reading thread has ended
    std::atomic<bool> stopped_while_reading{false};
    std::exception_ptr error;            // set before the final nullptr in pixels
    std::thread thread;
};

StreamReader::StreamReader(std::string_view name, std::size_t frame_bytes, Framing framing, std::size_t buffers)
    : state_(std::make_unique<State>(name, frame_bytes, framing, buffers)) {}

StreamReader::~StreamReader() {
    if (state_->thread.joinable()) {
        stop();
        state_->thread.join();
    }
}

const std::string& StreamReader::path() const { return state_->pipe.path(); }

int StreamReader::take_writer() { return state_->pipe.take_writer(); }

void StreamReader::start() { state_->thread = std::thread([this] { read_frames(); }); }

// The stream is a header line, "YUV4MPEG2 W.. H.. ...\n", then for each frame
// a "FRAME\n" line and the frame's planes, packed.
void StreamReader::read_yuv4mpeg_frames() {
    State& s = *state_;
    std::string header;
    std::uint8_t byte = 0;
    while (byte != '\n' && header.size() < 1024 && s.pipe.read(&byte, 1) == 1) {
        header += static_cast<char>(byte);
    }
    if (!header.empty() && !header.starts_with("YUV4MPEG2 ")) {
        throw LibvmafError("FFmpeg's frames are not a YUV4MPEG stream");
    }
    std::array<std::uint8_t, 6> marker{};
    while (!header.empty() && !s.stopped) {
        if (!read_exactly(s.pipe, marker.data(), marker.size())) {
            return;
        }
        if (std::memcmp(marker.data(), "FRAME\n", marker.size()) != 0) {
            throw LibvmafError("FFmpeg's frames are not where they were expected");
        }
        std::vector<std::uint8_t>* buffer = s.free.get();
        if (buffer == nullptr) {
            return;
        }
        if (!read_exactly(s.pipe, buffer->data(), buffer->size())) {
            throw FramesCutError("FFmpeg's frames ended after a frame's start");
        }
        s.pixels.put(buffer);
    }
}

// The stream is the frames, one after the other: it ends between two, and a
// frame cut short is FFmpeg's failure (read_exactly).
void StreamReader::read_raw_frames() {
    State& s = *state_;
    while (!s.stopped) {
        std::vector<std::uint8_t>* buffer = s.free.get();
        if (buffer == nullptr) {
            return;
        }
        if (!read_exactly(s.pipe, buffer->data(), buffer->size())) {
            s.free.put(buffer);
            return;
        }
        s.pixels.put(buffer);
    }
}

void StreamReader::read_frames() {
    State& s = *state_;
    try {
        s.pipe.connect();
        s.connected = true;
        if (!s.stopped) {
            if (s.framing == Framing::raw) {
                read_raw_frames();
            } else {
                read_yuv4mpeg_frames();
            }
            // The comparison may end before this video does: what FFmpeg
            // still writes is read and dropped, so that it can finish.
            std::vector<std::uint8_t> spare(4 * 1024 * 1024);
            while (!s.stopped) {
                try {
                    if (!read_exactly(s.pipe, spare.data(), spare.size())) {
                        break;
                    }
                } catch (const LibvmafError&) {
                    break;  // the tail, shorter than the buffer
                }
            }
        }
    } catch (const FramesCutError& error) {
        // Which video's FFmpeg stopped mid-frame, for the log: the run
        // reports the FFmpeg that failed.
        logger.info("The " + s.name + " pipe: " + error.what());
        s.error = std::current_exception();
    } catch (...) {
        s.error = std::current_exception();
    }
    s.pipe.close();
    s.finished = true;
    s.pixels.put(nullptr);
}

std::vector<std::uint8_t>* StreamReader::pull() {
    State& s = *state_;
    std::vector<std::uint8_t>* frame = s.pixels.get();
    if (frame == nullptr) {
        s.pixels.put(nullptr);  // the end, for the next pull too
        if (s.error) {
            std::rethrow_exception(s.error);
        }
    }
    return frame;
}

void StreamReader::release(std::vector<std::uint8_t>* frame) { state_->free.put(frame); }

void StreamReader::drop_rest() { state_->free.put(nullptr); }

void StreamReader::ffmpeg_ended() {
    State& s = *state_;
    s.pipe.no_writer_will_come();
    // Again until the reading thread has gone past waiting for a writer,
    // which it does a moment after it starts: for a named pipe, opened now
    // and read only after that.
    for (int attempt = 0; attempt < 200 && s.thread.joinable() && !s.connected && !s.finished; ++attempt) {
        s.pipe.no_writer_will_come();
        if (s.connected || s.finished) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void StreamReader::stop() {
    if (!state_->finished) {
        state_->stopped_while_reading = true;
    }
    state_->stopped = true;
    state_->free.put(nullptr);
    ffmpeg_ended();
}

bool StreamReader::stopped_while_reading() const { return state_->stopped_while_reading; }

void StreamReader::join() {
    State& s = *state_;
    if (s.thread.joinable()) {
        s.thread.join();
    }
    if (s.error) {
        std::rethrow_exception(s.error);
    }
}

}  // namespace vml

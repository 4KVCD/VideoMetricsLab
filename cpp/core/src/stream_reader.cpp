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
#include "vml/decode_timing.h"
#include "vml/libvmaf.h"
#include "vml/platform/pipe.h"
#include "vml/threads.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_gpu");

// Channel passing frame buffers between reader and consumer threads; nullptr signals EOF/stop.
using BufferQueue = Channel<std::vector<std::uint8_t>*>;

// Reads `size` bytes into `into`. Returns false on clean EOF before the first byte;
// throws FramesCutError on a partial read mid-frame.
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

    void publish(std::vector<std::uint8_t>* frame) {
        // Count only complete pictures, before the scorer consumes them. Exclude
        // headers, cut frames and any spare data drained after scoring stops.
        if (timing) timing->picture(std::chrono::steady_clock::now());
        pixels.put(frame);
    }

    decode_timing::Stream* timing = nullptr;
    std::string name;  // Pipe suffix for logging ("distorted" or "reference")
    platform::InboundPipe pipe;
    std::size_t frame_bytes;
    Framing framing;
    // Frame buffers currently paired plus read-ahead slots.
    std::vector<std::vector<std::uint8_t>> buffers;
    BufferQueue free;    // Available buffers to fill; nullptr tells the reader to stop.
    BufferQueue pixels;  // Filled frames ready for pull(); nullptr signals EOF.
    std::atomic<bool> stopped{false};
    std::atomic<bool> connected{false};  // True once InboundPipe::connect() has returned.
    std::atomic<bool> finished{false};   // True once the reader thread has exited its loop.
    std::atomic<bool> stopped_while_reading{false};
    std::exception_ptr error;            // Captured before pushing the final nullptr to pixels.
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

void StreamReader::start() {
    if (decode_timing::worker) state_->timing = decode_timing::worker->attach();
    state_->thread = std::thread([this] { read_frames(); });
}

// Reads a YUV4MPEG2 stream: header line ("YUV4MPEG2 ...\n"), followed by "FRAME\n"
// and packed plane bytes for each frame.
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
        s.publish(buffer);
    }
}

// Reads back-to-back raw frames; a truncated frame throws FramesCutError via read_exactly().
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
        s.publish(buffer);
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
            // If the comparison ended early, drain remaining pipe data so FFmpeg can exit cleanly.
            std::vector<std::uint8_t> spare(4 * 1024 * 1024);
            while (!s.stopped) {
                try {
                    if (!read_exactly(s.pipe, spare.data(), spare.size())) {
                        break;
                    }
                } catch (const LibvmafError&) {
                    break;  // Final partial chunk smaller than spare.size().
                }
            }
        }
    } catch (const FramesCutError& error) {
        // Log which stream truncated mid-frame; the caller reports the failing FFmpeg process.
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
        s.pixels.put(nullptr);  // Re-enqueue EOF sentinel for any subsequent pull().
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
    // Retry briefly in case the reader thread has not yet entered connect() on the named pipe.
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

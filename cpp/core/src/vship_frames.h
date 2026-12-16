// A Vship pass's frames on their way to Vship (vship_pass.cpp): buffers in
// Vship's pinned memory or its GPU memory, the rings of frames each video
// fills, and the streams that fill them: FFmpeg's (FrameStream) or a
// decoder of the app's (NativeFrameStream). Private to vml_core, its bodies
// inline: they run for every frame.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "chroma_split.h"
#include "vml/gpu_frames.h"
#include "vml/grain_feed.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "vml/threads.h"
#include "vml/vship.h"
#include "vship_run_parts.h"
#include "watched_ffmpeg.h"

namespace vml::vship_parts {

// Vship handlers working at once per metric. Where the GPU sets the pace,
// more keep it busy between one handler's kernels: Vship-fast's README
// measures three at 1.2-1.6x the speed of one on an RTX 3070. Where decoding
// does, they change nothing: on an RTX 5090, FFmpeg decoding 4K 10-bit, each
// metric scored about 50 pairs a second with one, two or three, with the
// same scores. On MoltenVK one: on an M1 Pro two gained at most 3%
// (1080p, 480 pairs: SSIMULACRA2 53.2 against 54.5 pairs a second,
// Butteraugli 21.7 against 22.0, CVVDP 39.1 against 39.2), for twice the
// handlers' memory; Vship 5.1.2 lost the GPU there with two Butteraugli
// handlers.
#ifdef __APPLE__
constexpr std::size_t lanes_per_metric = 1;
#else
constexpr std::size_t lanes_per_metric = 2;
#endif
// Frames in flight per video whose frames reach Vship through pinned memory:
// one per lane being scored, one waiting and one being filled, so that
// decoding, transfer and GPU work overlap. A 4K 10-bit frame is 25 MB of
// pinned memory, so this is 250 MB for a 4K pair.
constexpr int ring_slots = static_cast<int>(lanes_per_metric) + 3;
// The pictures a GPU decoder keeps of its own, in GPU memory.
constexpr int decoder_pool = 4;
// Where the decoder copies its pictures into Vship's GPU memory instead
// (DeviceSlots), the ring is GPU memory too, beside the decoder's own: one
// slot per lane, and two pictures for the decoder to decode ahead into, keep
// a video at the 4 frames of GPU memory its decoder held alone before. On an
// RTX 5090, a 4K 10-bit pair, against 5 slots and 4 pictures: SSIMULACRA2
// 21.84 against 21.87 s, all three metrics 78.57 against 78.32 s, the GPU's
// peak memory 2175 against 2634 MB above idle (2170 through pinned memory).
constexpr int device_ring_slots = static_cast<int>(lanes_per_metric);
constexpr int device_decoder_pool = 2;
constexpr int end_of_video = -1;
constexpr std::string_view y4m_frame_marker = "FRAME\n";
// How long an FFmpeg that ended partway through a frame is given to exit by
// itself.
constexpr std::chrono::seconds partial_frame_exit_wait(10);

// An exit code as the log gives it: in hexadecimal too, as Windows' crash
// codes are known (0xC0000005).
inline std::string exit_code_for_log(int code) {
    std::array<char, 16> hex{};
    std::snprintf(hex.data(), hex.size(), "0x%08X", static_cast<unsigned>(code));
    return platform::exit_code_text(code) + " (" + hex.data() + ")";
}

// ------------------------------------------------------------ frame memory

// One frame's buffer in Vship's pinned (page-locked) memory, its size rounded
// up to whole host_import_alignment, so that a GPU decoder can import all of it.
class PinnedBuffer {
public:
    static constexpr std::size_t import_alignment = host_import_alignment;

    PinnedBuffer(const VshipLibrary& library, std::size_t bytes, int gpu_id)
        : library_(library),
          capacity_((bytes + import_alignment - 1) / import_alignment * import_alignment),
          gpu_id_(gpu_id) {
        const int error = library_.pinned_malloc(&address_, capacity_, gpu_id);
        if (error != 0 || address_ == nullptr) {
            address_ = nullptr;
            throw VshipUnavailableError("Could not allocate Vship pinned frame memory: " + library_.message(error));
        }
    }
    ~PinnedBuffer() {
        if (address_ != nullptr) {
            library_.pinned_free(address_, gpu_id_);
        }
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    std::uint8_t* data() const { return static_cast<std::uint8_t*>(address_); }
    std::size_t capacity() const { return capacity_; }
    // Whether a GPU decoder can import the whole buffer (Vship's allocations
    // have started 64 KiB aligned on every GPU tried)
    bool importable() const { return reinterpret_cast<std::uintptr_t>(address_) % import_alignment == 0; }

    // The frame's three planes, in the order Vship reads them.
    std::array<const std::uint8_t*, 3> planes(const VshipImageFormat& format,
                                              const std::array<std::size_t, 3>& sizes) const {
        const std::array<std::size_t, 3> offsets{0, sizes[0], sizes[0] + sizes[1]};
        std::array<const std::uint8_t*, 3> found{};
        for (std::size_t plane = 0; plane < 3; ++plane) {
            found[plane] = data() + offsets[static_cast<std::size_t>(format.plane_order[plane])];
        }
        return found;
    }

private:
    const VshipLibrary& library_;
    std::size_t capacity_;
    void* address_ = nullptr;
    int gpu_id_;
};

// How a hardware-decoded frame crosses the pipe as it was downloaded (NV12,
// P010): a luma plane of `luma` bytes, then U and V interleaved, `plane`
// bytes each once split, 2 bytes a sample when `wide`.
struct InterleavedChroma {
    std::size_t luma = 0;
    std::size_t plane = 0;
    bool wide = false;
};

using Planes = std::vector<std::array<const std::uint8_t*, 3>>;  // each slot's planes

// A ring's frames in Vship's GPU memory instead of pinned memory, each
// imported by the video's own decoder, which copies its pictures there on the
// GPU (copy_planes): a picture then never crosses to system memory and back,
// and Vship reads it where it is. Each slot is one allocation, imported once
// (a second import of an allocation fails), its planes packed as a host
// frame's, each starting on a plane_alignment boundary.
class DeviceSlots {
public:
    // Nothing for a decoder that does not copy its pictures on the GPU (the software decoder, Intel's, AMD's not
    // handing over), and, logged, where Vship's build has no such memory, the pictures are RGB (the decoders copy
    // YUV's planes), or the memory cannot be made or the decoder cannot import it: the video's frames then go
    // through pinned memory. `label` is the video's, for the log. `own_chroma`: the pictures with the chroma that the
    // decoder keeps beside those it hands back (GpuFrameStream::copy_own_planes).
    static std::unique_ptr<DeviceSlots> open(const VshipLibrary& library, GpuFrameStream& decoder,
                                             const VshipImageFormat& image, const VshipImageFormat::Layout& layout,
                                             const std::string& label, int gpu_id, bool own_chroma = false) {
        if (own_chroma ? !decoder.copies_own_planes() : !decoder.copies_planes()) {
            return nullptr;
        }
        std::optional<std::string> refusal = refusal_for(library, image);
        if (!refusal) {
            try {
                std::unique_ptr<DeviceSlots> slots(
                    new DeviceSlots(library, decoder, image, layout, gpu_id, own_chroma));
                logger.info("Vship: the " + label + "'s pictures are copied on the GPU by its decoder (" +
                            (decoder.backend() == vvdec_decoder ? "vvdec-vulkan" : decoder.backend()) +
                            ") into Vship's GPU memory");
                return slots;
            } catch (const VshipUnavailableError& error) {
                refusal = error.what();
            }
        }
        logger.info("Vship: the " + label + "'s pictures go through system memory (" + *refusal + ")");
        return nullptr;
    }

    // Why a video with this `image` cannot have its frames in Vship's GPU
    // memory, whatever its decoder; nothing where it can.
    static std::optional<std::string> refusal_for(const VshipLibrary& library, const VshipImageFormat& image) {
        if (library.device_input_malloc == nullptr || library.device_input_free == nullptr ||
            library.shared_device_info == nullptr || library.compute_handler_from_device == nullptr) {
            return "this Vship cannot take frames in GPU memory";
        }
        if (image.family == 1) {
            return "it is RGB";
        }
        return std::nullopt;
    }

    ~DeviceSlots() {
        unimport();
        for (const Slot& slot : slots_) {
            library_.device_input_free(slot.address, gpu_id_);
        }
    }
    DeviceSlots(const DeviceSlots&) = delete;
    DeviceSlots& operator=(const DeviceSlots&) = delete;

    // Copies the decoder's picture in `picture` into ring slot `slot` with
    // the GPU, returning once it is there.
    void copy(int picture, int slot) {
        const std::uint64_t base = slots_[static_cast<std::size_t>(slot)].imported;
        const std::array<std::uint64_t, 3> places{base + offsets_[0], base + offsets_[1], base + offsets_[2]};
        if (own_chroma_) {
            decoder_.copy_own_planes(picture, places, strides_);
        } else {
            decoder_.copy_planes(picture, places, strides_);
        }
    }

    // Each slot's planes as Vship's device addresses, in the order Vship
    // reads them.
    Planes planes() const {
        Planes found;
        for (const Slot& slot : slots_) {
            std::array<const std::uint8_t*, 3> planes{};
            for (std::size_t plane = 0; plane < 3; ++plane) {
                const std::uint64_t address =
                    slot.address + offsets_[static_cast<std::size_t>(image_.plane_order[plane])];
                planes[plane] = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(address));
            }
            found.push_back(planes);
        }
        return found;
    }

    // Gives the imports back to the decoder: before it closes, which
    // forgets them.
    void unimport() {
        for (Slot& slot : slots_) {
            if (slot.import != nullptr) {
                decoder_.unimport(slot.import);
                slot.import = nullptr;
            }
        }
    }

private:
    // Vship needs 16 bytes; a GPU page of alignment costs nothing here.
    static constexpr std::uint64_t plane_alignment = 256;

    struct Slot {
        std::uint64_t address = 0;   // Vship's
        std::uint64_t imported = 0;  // the decoder's, for the same memory
        void* import = nullptr;      // what the decoder's unimport takes
    };

    DeviceSlots(const VshipLibrary& library, GpuFrameStream& decoder, const VshipImageFormat& image,
                const VshipImageFormat::Layout& layout, int gpu_id, bool own_chroma)
        : library_(library),
          decoder_(decoder),
          image_(image),
          strides_(layout.strides),
          gpu_id_(gpu_id),
          own_chroma_(own_chroma) {
        for (std::size_t plane = 1; plane < 3; ++plane) {
            const std::uint64_t end = offsets_[plane - 1] + layout.plane_bytes[plane - 1];
            offsets_[plane] = (end + plane_alignment - 1) / plane_alignment * plane_alignment;
        }
        const std::uint64_t bytes = offsets_[2] + layout.plane_bytes[2];
        // AMD's decoder and vvdec-vulkan import into a Vulkan device of their
        // own, which must be Vship's GPU and driver.
        SharedDevice exporter;
        if (library_.shared_device_info(exporter.device_uuid.data(), exporter.driver_uuid.data(), gpu_id) != 0) {
            throw VshipUnavailableError("Vship cannot share its GPU memory: " + library_.message(std::nullopt));
        }
        try {
            // One at a time, so that a failure part-way through frees those
            // already made (the destructor does not run).
            for (int count = 0; count < device_ring_slots; ++count) {
                Slot slot;
                void* handle = nullptr;
                std::uint64_t allocation = 0;
                if (library_.device_input_malloc(&slot.address, &handle, &allocation, &exporter.memory_type, bytes,
                                                 gpu_id) != 0) {
                    throw VshipUnavailableError("Vship's GPU memory for frames: " + library_.message(std::nullopt));
                }
                const std::optional<std::pair<std::uint64_t, void*>> imported =
                    decoder_.import_memory(handle, allocation, &exporter);
                platform::close_native_handle(handle);
                if (!imported) {
                    library_.device_input_free(slot.address, gpu_id);
                    throw VshipUnavailableError("the decoder cannot write into Vship's GPU memory");
                }
                std::tie(slot.imported, slot.import) = *imported;
                slots_.push_back(slot);
            }
        } catch (...) {
            unimport();
            for (const Slot& slot : slots_) {
                library_.device_input_free(slot.address, gpu_id);
            }
            throw;
        }
    }

    const VshipLibrary& library_;
    GpuFrameStream& decoder_;
    VshipImageFormat image_;
    std::array<std::uint64_t, 3> offsets_{};
    std::array<std::int64_t, 3> strides_;
    int gpu_id_;
    bool own_chroma_;
    std::vector<Slot> slots_;
};

// A ring of pinned frame buffers that a thread fills with one video's
// frames, handing them over in order, and that the scoring gives each slot
// back to once Vship is done with it. The pinned memory is freed with the
// ring, once the thread that fills it has stopped (each kind of stream's
// close).
class FrameRing {
public:
    // Without `pinned`, the slots' memory is the kind's own (NativeFrameStream's DeviceSlots).
    FrameRing(const VshipLibrary& library, std::size_t frame_bytes, int gpu_id, bool pinned = true) {
        // One at a time, so that a failure part-way through frees those
        // already allocated (25 MB of pinned memory each for 4K 10-bit).
        const int slots = pinned ? ring_slots : device_ring_slots;
        for (int slot = 0; slot < slots; ++slot) {
            if (pinned) {
                buffers_.push_back(std::make_unique<PinnedBuffer>(library, frame_bytes, gpu_id));
            }
            free_.put(slot);
        }
    }
    virtual ~FrameRing() = default;
    FrameRing(const FrameRing&) = delete;
    FrameRing& operator=(const FrameRing&) = delete;

    // Each slot's planes, in the order Vship reads them.
    virtual Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const {
        Planes found;
        for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
            found.push_back(buffer->planes(format, sizes));
        }
        return found;
    }

    // Whether planes() are addresses in Vship's GPU memory.
    virtual bool on_device() const { return false; }

    // Starts decoding.
    virtual void start() = 0;

    // Stops decoding and the thread that fills the ring.
    virtual void close() = 0;

    // The next filled slot, or end_of_video. Throws the filling thread's
    // error, and Cancelled; checks `cancel` every 100 ms while it waits.
    int next(const CancelToken& cancel) {
        while (true) {
            cancel.throw_if_cancelled();
            if (std::optional<Filled> item = filled_.get_for(std::chrono::milliseconds(100))) {
                if (item->error) {
                    std::rethrow_exception(item->error);
                }
                return item->slot;
            }
        }
    }

    // Gives a slot back once Vship is done with it.
    void release(int slot) { free_.put(slot); }

protected:
    struct Filled {
        int slot = end_of_video;
        std::exception_ptr error;  // the filling thread's, handed over instead of a slot
    };

    std::vector<std::unique_ptr<PinnedBuffer>> buffers_;
    Channel<int> free_;
    Channel<Filled> filled_;
    std::thread thread_;
};

// One video decoded by FFmpeg, feeding a ring: a thread reads FFmpeg's frames into free slots. If hardware decoding
// fails before giving a frame, the same pictures are decoded in software instead (the next command), and `on_software`
// is called first. `video` is the file it decodes, which a VideoSizeChanged names. With a `feed`, FFmpeg reads the
// video's pictures from the app (grain_feed.h; its one command has the feed's input): the feeding's failure, or its end
// before the video's, fails the pass for good, whatever FFmpeg did.
class FrameStream : public FrameRing {
public:
    FrameStream(const VshipLibrary& library, std::size_t frame_bytes, std::vector<std::vector<std::string>> commands,
                std::filesystem::path video, std::string label, std::optional<InterleavedChroma> split,
                std::function<void()> on_software, int gpu_id, std::unique_ptr<PictureFeed> feed = nullptr)
        : FrameRing(library, frame_bytes, gpu_id),
          frame_bytes_(frame_bytes),
          commands_(std::move(commands)),
          video_(std::move(video)),
          label_(std::move(label)),
          split_(split),
          on_software_(std::move(on_software)),
          feed_(std::move(feed)) {
        if (split_) {
            staging_.resize(2 * split_->plane);
        }
    }

    ~FrameStream() override { close(); }

    void start() override {
        thread_ = std::thread([this] { run(); });
    }

    void close() override {
        {
            const std::lock_guard lock(process_mutex_);
            stopping_ = true;
            if (process_ != nullptr) {
                process_->terminate();
            }
        }
        free_.put(end_of_video);  // wakes a reader waiting for a slot
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:

    // The reading thread: runs each FFmpeg command in turn (hardware decoding
    // first) until one succeeds. What fails here is the pass's input
    // (VshipInputError).
    void run() {
        try {
            for (std::size_t attempt = 0; attempt < commands_.size(); ++attempt) {
                std::tuple<long long, int, std::string> decoded;
                try {
                    decoded = decode(commands_[attempt]);
                } catch (...) {
                    finish_feed();  // a failed feeding is the cause of what FFmpeg then did
                    throw;
                }
                if (stopping_) {
                    return;
                }
                finish_feed();
                const auto& [frames, code, errors] = decoded;
                if (code == 0) {
                    filled_.put({end_of_video, nullptr});
                    return;
                }
                if (frames == 0 && attempt + 1 < commands_.size()) {
                    // Hardware decoding refused this stream: decode it in software.
                    if (on_software_) {
                        on_software_();
                    }
                    continue;
                }
                logger.error("Vship: FFmpeg failed while decoding the " + label_ + " (exit code " +
                             exit_code_for_log(code) + ")");
                throw VshipUnavailableError("FFmpeg failed while decoding the " + label_ + " for Vship" +
                                            (errors.empty() ? "." : ": " + errors));
            }
        } catch (const VshipInputError&) {  // handed to the scoring thread, never lost
            filled_.put({end_of_video, std::current_exception()});
        } catch (const VideoSizeChanged&) {  // the pass is made again, the video scaled first
            filled_.put({end_of_video, std::current_exception()});
        } catch (const FilmGrainRefusal&) {  // final, not an input to read again
            filled_.put({end_of_video, std::current_exception()});
        } catch (const Cancelled&) {
            filled_.put({end_of_video, std::current_exception()});
        } catch (const std::exception& error) {
            filled_.put({end_of_video, std::make_exception_ptr(VshipInputError(error.what()))});
        } catch (...) {
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    // Once FFmpeg has ended, unless the stream is closing (the feeding is then
    // let go as the feed is destroyed): waits for the feeding of the video's
    // pictures, if FFmpeg had one. Throws FilmGrainRefusal if it failed.
    void finish_feed() {
        if (feed_ && !stopping_) {
            feed_->finish();
        }
    }

    // Runs one FFmpeg command into the ring: the frames it gave, its exit
    // code, and the end of its error output.
    std::tuple<long long, int, std::string> decode(const std::vector<std::string>& command) {
        platform::ProcessOptions options;
        options.output_pipe_bytes = platform::frame_pipe_bytes;
        // FFmpeg rebuilding its filters partway (the video's size changed:
        // size_changes.h) stops the reading: what it sends after is not what
        // the pass scores. Attached to no run: close() ends it.
        std::optional<WatchedFfmpeg> watched;
        try {
            watched.emplace(command, options, nullptr);
        } catch (const platform::ProcessError& error) {
            throw VshipUnavailableError("Could not start FFmpeg for Vship: " + std::string(error.what()));
        }
        platform::ChildProcess& process = watched->process();
        {
            const std::lock_guard lock(process_mutex_);
            process_ = &process;
            if (stopping_) {
                process.terminate();
            }
        }
        long long frames = 0;
        const bool y4m = std::find(command.begin(), command.end(), "yuv4mpegpipe") != command.end();
        std::optional<std::string> cut;  // how much came of a frame FFmpeg ended partway through
        std::exception_ptr failure;
        try {
            bool reading = !y4m || y4m_header(process);  // no header: FFmpeg wrote nothing, its code says why
            while (reading && !stopping_ && !watched->rebuild()) {
                const int slot = free_.get();
                if (slot == end_of_video) {
                    break;
                }
                if (y4m && !y4m_frame(process, cut)) {
                    free_.put(slot);
                    break;
                }
                const std::size_t received = fill(process, slot);
                if (received == frame_bytes_) {
                    filled_.put({slot, nullptr});
                    ++frames;
                    continue;
                }
                free_.put(slot);
                if (received > 0 || y4m) {  // a "FRAME" line with no frame after it
                    cut = std::to_string(received) + " of its " + std::to_string(frame_bytes_) + " bytes";
                }
                reading = false;
            }
        } catch (...) {
            failure = std::current_exception();
            process.terminate();
        }
        if (watched->rebuild()) {
            process.terminate();
        }
        // An FFmpeg that ended partway through a frame has closed its output.
        // It is given a while to exit by itself, so that the exit code kept
        // is its own, but not for ever: it could still be running.
        bool still_running = false;
        if (cut && !failure && !process.wait_for(partial_frame_exit_wait)) {
            still_running = true;
            process.terminate();
        }
        const int code = process.wait();
        // The end of FFmpeg's error output.
        std::string errors = error_lines_of(process.standard_error());
        if (errors.size() > 2000) {
            errors.erase(0, errors.size() - 2000);
        }
        {
            const std::lock_guard lock(process_mutex_);
            process_ = nullptr;
        }
        if (watched->rebuild()) {  // every line read: standard_error waited for the output's end
            throw VideoSizeChanged(video_, watched->rebuild().size());
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        errors = std::string(python_strip(replace_invalid_utf8(errors)));
        if (cut) {
            log_partial_frame(command, frames, *cut, still_running, code, process.output_error(), errors);
            throw VshipInputError("FFmpeg ended partway through a " + label_ + " frame.");
        }
        // Reading failing between two frames looks like the video's end.
        if (const int read_error = process.output_error(); read_error != 0 && !stopping_) {
            throw VshipInputError("Reading FFmpeg's " + label_ + " frames failed (system error " +
                                  std::to_string(read_error) + ").");
        }
        return {frames, code, errors};
    }

    // Logs what is known of an FFmpeg that ended partway through a frame.
    // The pass's own message stays the one the window has a translation for.
    void log_partial_frame(const std::vector<std::string>& command, long long frames, const std::string& cut,
                           bool still_running, int code, int output_error, const std::string& errors) const {
        const bool hardware = std::find(command.begin(), command.end(), "-hwaccel") != command.end();
        const std::string ended =
            still_running ? "still running " + std::to_string(partial_frame_exit_wait.count()) + " s later, so ended"
                          : "exit code " + exit_code_for_log(code);
        const std::string output = output_error == 0 ? "FFmpeg closed its output"
                                                     : "reading its output failed (system error " +
                                                           std::to_string(output_error) + ")";
        logger.error("Vship: FFmpeg ended partway through the " + label_ + "'s frame " + std::to_string(frames) +
                     " (" + cut + "), decoding " + (hardware ? "on the GPU" : "in software") + "; " + output +
                     "; " + ended + (errors.empty() ? "" : "; FFmpeg said: " + errors));
    }

    // Reads a YUV4MPEG stream's first line; false if there is no stream.
    bool y4m_header(platform::ChildProcess& process) {
        std::string line;
        std::uint8_t byte = 0;
        while (process.read(&byte, 1) == 1) {
            if (byte == '\n') {
                if (!line.starts_with("YUV4MPEG2 ")) {
                    break;
                }
                return true;
            }
            line += static_cast<char>(byte);
            if (line.size() > 1024) {
                break;
            }
        }
        if (!line.empty()) {
            throw VshipUnavailableError("FFmpeg's " + label_ + " frames are not a YUV4MPEG stream.");
        }
        return false;
    }

    // Reads the "FRAME" line before a frame; false at the stream's end, with
    // `cut` set if FFmpeg ended partway through the line.
    bool y4m_frame(platform::ChildProcess& process, std::optional<std::string>& cut) {
        std::array<std::uint8_t, y4m_frame_marker.size()> marker{};
        const std::size_t received = process.read_full(marker.data(), marker.size());
        if (received == 0) {
            return false;
        }
        if (received < marker.size()) {
            cut = std::to_string(received) + " of the " + std::to_string(marker.size()) + " bytes of its FRAME line";
            return false;
        }
        if (std::memcmp(marker.data(), y4m_frame_marker.data(), marker.size()) != 0) {
            throw VshipUnavailableError("FFmpeg's " + label_ + " frames are not where they were expected.");
        }
        return true;
    }

    // Reads one frame into `slot`, straight into its pinned memory, and
    // returns the number of bytes read. A frame sent as NV12 or P010 has its
    // luma read straight into the slot, and its U and V pairs into staging
    // memory, from which they are split into the slot's U and V planes.
    std::size_t fill(platform::ChildProcess& process, int slot) {
        std::uint8_t* frame = buffers_[static_cast<std::size_t>(slot)]->data();
        if (!split_) {
            return process.read_full(frame, frame_bytes_);
        }
        const std::size_t received = process.read_full(frame, split_->luma);
        if (received < split_->luma) {
            return received;
        }
        const std::size_t chroma = process.read_full(staging_.data(), staging_.size());
        if (chroma == staging_.size()) {
            std::uint8_t* u = frame + split_->luma;
            std::uint8_t* v = u + split_->plane;
            if (split_->wide) {
                split_p010_chroma(staging_.data(), u, v, split_->plane / 2);
            } else {
                split_nv12_chroma(staging_.data(), u, v, split_->plane);
            }
        }
        return received + chroma;
    }

    std::size_t frame_bytes_;
    std::vector<std::vector<std::string>> commands_;
    std::filesystem::path video_;
    std::string label_;
    std::optional<InterleavedChroma> split_;
    std::function<void()> on_software_;
    std::vector<std::uint8_t> staging_;
    std::atomic<bool> stopping_{false};
    std::mutex process_mutex_;
    platform::ChildProcess* process_ = nullptr;  // the FFmpeg running, if one is
    std::unique_ptr<PictureFeed> feed_;          // the feeding of FFmpeg's input, if any
};

// One video decoded in this process by the GPU's decoder or the software decoder (gpu_frames.h), feeding a ring as
// FrameStream does: each picture FFmpeg's chain would send goes straight into a free slot, copied there by the GPU from
// NVIDIA's decoder, vvdec-vulkan and AMD's handing over (into Vship's GPU memory where it can take them, DeviceSlots,
// else into pinned memory), or by the CPU from the others. FFmpeg's chain numbers the frames, keeps every `step`-th,
// and its trim those `range` decodes (the pictures before them passed over undownloaded). A decoding failure after the
// start is thrown from next() as GpuDecodeFailedError, and the pass is then made again without decoding here
// (remade_vship_pass).
class NativeFrameStream : public FrameRing {
public:
    // `range`: this video's own frames (video_frames: moved by `lead`, how far
    // its numbers are from the reference's), whose every `step`-th frame of
    // the reference's numbering is kept.
    // With `device`, the decoder's DeviceSlots: the ring's frames are there,
    // not in pinned memory.
    NativeFrameStream(const VshipLibrary& library, std::size_t frame_bytes, std::unique_ptr<GpuFrameStream> decoder,
                      std::unique_ptr<DeviceSlots> device, int step, const FrameRange& range, long long lead,
                      int gpu_id)
        : FrameRing(library, frame_bytes, gpu_id, device == nullptr),
          decoder_(std::move(decoder)),
          device_(std::move(device)),
          frame_bytes_(frame_bytes),
          step_(step),
          range_(range),
          lead_(lead) {}

    ~NativeFrameStream() override { close(); }

    Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const override {
        return device_ ? device_->planes() : FrameRing::planes(format, sizes);
    }

    bool on_device() const override { return device_ != nullptr; }

    void start() override {
        // vvdec-vulkan copies each picture on the GPU straight into Vship's
        // memory, which it must import first: before it starts decoding, so
        // that a buffer it cannot take starts nothing. It has no other way to
        // hand its pictures out, so the pass is then made again with the
        // app's VVdeC on the CPU (GpuDecodeFailedError).
        if (decoder_->backend() == vvdec_decoder && !device_) {
            for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
                if (!buffer->importable() || !decoder_->pin(buffer->data(), buffer->capacity())) {
                    throw GpuDecodeFailedError("vvdec-vulkan could not import Vship's frame memory",
                                               std::string(vvdec_decoder));
                }
                pinned_.push_back(buffer->data());
            }
            logger.info("Vship: " + std::to_string(pinned_.size()) +
                        " frame buffers imported by vvdec-vulkan, which copies the pictures into them on the GPU");
        }
        decoder_->start();
        // NVIDIA's decoder and FFmpeg's Vulkan one copy each picture with the
        // GPU: straight into Vship's memory once they know it too (page-locked
        // by CUDA, imported by Vulkan); else through memory of their own.
        if (copies_into_known_memory(decoder_->backend()) && !device_) {
            for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
                if (decoder_->pin(buffer->data(), frame_bytes_)) {
                    pinned_.push_back(buffer->data());
                }
            }
            logger.info("Vship: " + std::to_string(pinned_.size()) + " of " + std::to_string(buffers_.size()) +
                        " frame buffers made known to the GPU for the " + decoder_->backend() + " decoder's copies");
        }
        thread_ = std::thread([this] { run(); });
    }

    void close() override {
        stopping_ = true;
        stop_.cancel();  // ends the decoder's wait for its next picture
        free_.put(end_of_video);  // wakes a copier waiting for a slot
        if (thread_.joinable()) {
            thread_.join();
        }
        for (void* host : pinned_) {
            decoder_->unpin(host);
        }
        pinned_.clear();
        if (device_) {
            device_->unimport();
        }
        decoder_->close();
    }

private:
    // What FFmpeg's chain does with a decoded picture.
    enum class Taken { piped, skipped, ended };

    // The selection of the picture numbered `at` in the whole video
    // (range_.decode_start, less the lead, is a multiple of the step, so the
    // picked frames are a run over the whole video's).
    Taken select(long long at) const {
        if (range_.decode_end && at >= *range_.decode_end) {
            return Taken::ended;
        }
        return (at - lead_) % step_ == 0 ? Taken::piped : Taken::skipped;
    }

    // The copying thread: copies each selected picture into a free slot.
    void run() {
        try {
            if (range_.decode_start > 0 && !decoder_->skip(range_.decode_start, stop_)) {
                filled_.put({end_of_video, nullptr});
                return;
            }
            long long number = range_.decode_start;  // each decoded picture's number, as FFmpeg's chain numbers it
            while (!stopping_) {
                const std::optional<GpuFrameStream::Picture> picture = decoder_->next(stop_);
                if (!picture) {
                    break;  // the end, checked
                }
                const Taken taken = select(number++);
                if (taken == Taken::ended) {
                    decoder_->release(picture->slot);  // the output ends here
                    break;
                }
                if (taken == Taken::skipped) {
                    decoder_->release(picture->slot);
                    continue;
                }
                const int slot = free_.get();
                if (slot == end_of_video) {
                    decoder_->release(picture->slot);
                    return;
                }
                try {
                    if (device_) {
                        device_->copy(picture->slot, slot);
                    } else {
                        decoder_->download(picture->slot,
                                           {buffers_[static_cast<std::size_t>(slot)]->data(), frame_bytes_});
                    }
                } catch (...) {
                    decoder_->release(picture->slot);
                    throw;
                }
                decoder_->release(picture->slot);
                filled_.put({slot, nullptr});
            }
            filled_.put({end_of_video, nullptr});
        } catch (...) {  // handed to the scoring thread, never lost
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    std::unique_ptr<GpuFrameStream> decoder_;
    std::unique_ptr<DeviceSlots> device_;  // after decoder_: freed first, as it holds it
    std::size_t frame_bytes_;
    std::vector<void*> pinned_;  // the buffers the decoder's GPU copies into, unpinned before the decoder closes
    int step_;
    FrameRange range_;
    long long lead_ = 0;
    std::atomic<bool> stopping_{false};
    CancelToken stop_;  // set by close()
};

}  // namespace vml::vship_parts

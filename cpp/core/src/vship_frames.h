// Frame buffers, ring queues, and decoder streams feeding Vship passes (vship_pass.cpp):
// PinnedBuffer (host pinned), DeviceSlots (GPU memory), FrameStream (FFmpeg pipe), and
// NativeFrameStream (in-process decoder). Private to vml_core; inline for hot-path use.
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
#include "vml/decode_timing.h"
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

// Concurrent Vship handlers per metric. 2 lanes overlap kernel launches on discrete GPUs;
// macOS/MoltenVK stays at 1 (2 gained <=3% on M1 Pro for 2x VRAM and crashed Vship 5.1.2 Butteraugli).
#ifdef __APPLE__
constexpr std::size_t lanes_per_metric = 1;
#else
constexpr std::size_t lanes_per_metric = 2;
#endif
// Host pinned ring slots per video: one per active lane, one queued, one being filled
// (~25 MB per 4K 10-bit frame -> ~250 MB per pair).
constexpr int ring_slots = static_cast<int>(lanes_per_metric) + 3;
// GPU decoder surface pool size when downloading to host pinned memory.
constexpr int decoder_pool = 4;
// GPU-memory handover ring (DeviceSlots): 1 slot per lane + 2 decoder lookahead surfaces keeps
// total GPU frame memory at 4 frames (matching host-path VRAM with identical speed on RTX 5090).
constexpr int device_ring_slots = static_cast<int>(lanes_per_metric);
constexpr int device_decoder_pool = 2;
constexpr int end_of_video = -1;
constexpr std::string_view y4m_frame_marker = "FRAME\n";
// Grace period for FFmpeg to exit on its own after closing output mid-frame.
constexpr std::chrono::seconds partial_frame_exit_wait(10);

// Formats a process exit code with hex (e.g., Windows crash code 0xC0000005) for logging.
inline std::string exit_code_for_log(int code) {
    std::array<char, 16> hex{};
    std::snprintf(hex.data(), hex.size(), "0x%08X", static_cast<unsigned>(code));
    return platform::exit_code_text(code) + " (" + hex.data() + ")";
}

// ------------------------------------------------------------ Frame memory

// Single frame buffer in Vship pinned host memory, rounded up to host_import_alignment
// so GPU decoders can import the entire allocation.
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
    // True if base address meets host-import alignment (Vship aligns to 64 KiB on tested GPUs).
    bool importable() const { return reinterpret_cast<std::uintptr_t>(address_) % import_alignment == 0; }

    // Returns the 3 plane pointers in Vship's expected channel order.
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

// Layout for semi-planar hardware-decoded frames piped from FFmpeg (NV12/P010):
// `luma` bytes followed by interleaved U/V (`plane` bytes per split plane; 2 bytes/sample if `wide`).
struct InterleavedChroma {
    std::size_t luma = 0;
    std::size_t plane = 0;
    bool wide = false;
};

using Planes = std::vector<std::array<const std::uint8_t*, 3>>;  // Plane pointers per ring slot

// Ring of frame buffers in Vship GPU memory imported by the video's decoder for zero-copy
// GPU-to-GPU handover. Each slot is one allocation with planes aligned to plane_alignment.
class DeviceSlots {
public:
    // Opens GPU handover slots if `decoder` and `library` support it for `image`, else logs why
    // and returns nullptr (falling back to pinned host memory). `own_chroma` copies native 4:2:2/4:4:4.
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

    // Returns a reason if `library`/`image` cannot use GPU handover slots, or nullopt if supported.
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

    // Copies decoded surface `picture` into GPU ring slot `slot` synchronously.
    void copy(int picture, int slot) {
        const std::uint64_t base = slots_[static_cast<std::size_t>(slot)].imported;
        const std::array<std::uint64_t, 3> places{base + offsets_[0], base + offsets_[1], base + offsets_[2]};
        if (own_chroma_) {
            decoder_.copy_own_planes(picture, places, strides_);
        } else {
            decoder_.copy_planes(picture, places, strides_);
        }
    }

    // Returns each slot's Vship GPU device addresses in Vship's expected plane order.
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

    // Releases imported handles from the decoder before the decoder closes.
    void unimport() {
        for (Slot& slot : slots_) {
            if (slot.import != nullptr) {
                decoder_.unimport(slot.import);
                slot.import = nullptr;
            }
        }
    }

private:
    // Vship requires 16-byte alignment; 256 bytes is cheap and GPU-friendly.
    static constexpr std::uint64_t plane_alignment = 256;

    struct Slot {
        std::uint64_t address = 0;   // Vship device address
        std::uint64_t imported = 0;  // Decoder-side imported device address
        void* import = nullptr;      // Decoder import handle for unimport()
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
        // Query Vship's GPU/driver UUIDs so Vulkan decoders (AMD, vvdec-vulkan) verify device match.
        SharedDevice exporter;
        if (library_.shared_device_info(exporter.device_uuid.data(), exporter.driver_uuid.data(), gpu_id) != 0) {
            throw VshipUnavailableError("Vship cannot share its GPU memory: " + library_.message(std::nullopt));
        }
        try {
            // Allocate one slot at a time so partial failures clean up earlier slots cleanly.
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

// Producer-consumer ring of frame slots for one video stream. Subclasses fill slots on
// a worker thread and release them back to `free_` once Vship finishes scoring.
class FrameRing {
public:
    // Pass `pinned = false` when the subclass manages GPU memory directly (DeviceSlots).
    FrameRing(const VshipLibrary& library, std::size_t frame_bytes, int gpu_id, bool pinned = true) {
        // Allocate one at a time so partial failures free earlier buffers cleanly.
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

    // Returns plane pointers per slot in Vship's channel order.
    virtual Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const {
        Planes found;
        for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
            found.push_back(buffer->planes(format, sizes));
        }
        return found;
    }

    // True if planes() returns GPU device addresses rather than host pointers.
    virtual bool on_device() const { return false; }

    // Starts decoding.
    virtual void start() = 0;

    // Stops decoding and joins the producer thread.
    virtual void close() = 0;

    // Returns the next filled slot index, or end_of_video. Rethrows producer errors or Cancelled
    // (polling `cancel` every 100 ms).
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

    // Returns `slot` to the free pool once all scorers are done with it.
    void release(int slot) { free_.put(slot); }

protected:
    struct Filled {
        int slot = end_of_video;
        std::exception_ptr error;  // Producer error forwarded in place of a slot
    };

    std::vector<std::unique_ptr<PinnedBuffer>> buffers_;
    Channel<int> free_;
    Channel<Filled> filled_;
    std::thread thread_;
};

// FFmpeg-backed FrameRing. Tries `commands` in order (typically GPU then software decode,
// calling `on_software` on fallback). If `feed` is present, FFmpeg reads frames from an
// in-process PictureFeed (grain_feed.h) whose failure aborts the pass.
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
        free_.put(end_of_video);  // Wake producer if blocked waiting for a free slot.
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:

    // Producer loop: tries each FFmpeg command (hardware first) until one succeeds.
    // Wraps generic decode failures in VshipInputError.
    void run() {
        try {
            for (std::size_t attempt = 0; attempt < commands_.size(); ++attempt) {
                std::tuple<long long, int, std::string> decoded;
                try {
                    decoded = decode(commands_[attempt]);
                } catch (...) {
                    finish_feed();  // Surface PictureFeed failure as the root cause.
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
                    // Hardware decode produced 0 frames; fall back to the software command.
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
        } catch (const VshipInputError&) {  // Forward to scoring thread.
            filled_.put({end_of_video, std::current_exception()});
        } catch (const VideoSizeChanged&) {  // Trigger pass retry with explicit scaling.
            filled_.put({end_of_video, std::current_exception()});
        } catch (const FilmGrainRefusal&) {  // Fatal; do not retry.
            filled_.put({end_of_video, std::current_exception()});
        } catch (const Cancelled&) {
            filled_.put({end_of_video, std::current_exception()});
        } catch (const std::exception& error) {
            filled_.put({end_of_video, std::make_exception_ptr(VshipInputError(error.what()))});
        } catch (...) {
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    // Joins the optional PictureFeed after FFmpeg exits (skipped during close()); throws on feed error.
    void finish_feed() {
        if (feed_ && !stopping_) {
            feed_->finish();
        }
    }

    // Runs one FFmpeg command into the ring; returns (frames read, exit code, stderr tail).
    std::tuple<long long, int, std::string> decode(const std::vector<std::string>& command) {
        platform::ProcessOptions options;
        options.output_pipe_bytes = platform::frame_pipe_bytes;
        // Watch stderr for mid-stream filter graph rebuilds (size_changes.h); close() handles termination.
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
        // Attach per command so a decoder retry cannot mix rates across attempts.
        auto* timing = decode_timing::worker ? decode_timing::worker->attach() : nullptr;
        long long frames = 0;
        const bool y4m = std::find(command.begin(), command.end(), "yuv4mpegpipe") != command.end();
        std::optional<std::string> cut;  // Description of truncated trailing frame, if any
        std::exception_ptr failure;
        try {
            bool reading = !y4m || y4m_header(process);  // Empty output: exit code will explain why.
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
                    if (timing) timing->picture(std::chrono::steady_clock::now());
                    filled_.put({slot, nullptr});
                    ++frames;
                    continue;
                }
                free_.put(slot);
                if (received > 0 || y4m) {  // Truncated frame or "FRAME\n" with no payload.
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
        // Give FFmpeg a brief grace period to exit on its own after closing stdout mid-frame
        // so we capture its real exit code before terminating.
        bool still_running = false;
        if (cut && !failure && !process.wait_for(partial_frame_exit_wait)) {
            still_running = true;
            process.terminate();
        }
        const int code = process.wait();
        // Keep the tail of FFmpeg's stderr for error reporting.
        std::string errors = error_lines_of(process.standard_error());
        if (errors.size() > 2000) {
            errors.erase(0, errors.size() - 2000);
        }
        {
            const std::lock_guard lock(process_mutex_);
            process_ = nullptr;
        }
        if (watched->rebuild()) {  // Safe to inspect now: standard_error() drained stderr.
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
        // A pipe read error between frames looks like clean EOF unless checked explicitly.
        if (const int read_error = process.output_error(); read_error != 0 && !stopping_) {
            throw VshipInputError("Reading FFmpeg's " + label_ + " frames failed (system error " +
                                  std::to_string(read_error) + ").");
        }
        return {frames, code, errors};
    }

    // Logs diagnostic details for a truncated frame while keeping the thrown message translatable.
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

    // Reads the YUV4MPEG2 header line; returns false on empty stream.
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

    // Reads the per-frame "FRAME\n" marker; returns false on EOF (setting `cut` if truncated).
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

    // Reads one frame into pinned `slot`, deinterleaving NV12/P010 UV via `staging_` when `split_` is set.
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
    platform::ChildProcess* process_ = nullptr;  // Active FFmpeg process, if any
    std::unique_ptr<PictureFeed> feed_;          // Optional in-process PictureFeed feeding FFmpeg
};

// In-process decoder FrameRing (gpu_frames.h). Copies selected frames into GPU DeviceSlots
// or pinned host buffers, applying the same range trim and subsampling step as FFmpeg.
// Mid-stream failures surface from next() as GpuDecodeFailedError for fallback (remade_vship_pass).
class NativeFrameStream : public FrameRing {
public:
    // `range`: this video's frame range (shifted by `lead` relative to reference); keeps every
    // `step`-th reference frame. Pass `device` for GPU-memory ring slots instead of pinned host.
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
        // vvdec-vulkan requires importing host buffers before decoding starts; throw on failure
        // so the pass falls back to CPU VVdeC.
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
        // Register pinned buffers with CUDA/Vulkan decoders for direct GPU downloads.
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
        stop_.cancel();  // Interrupt decoder wait.
        free_.put(end_of_video);  // Wake producer if blocked on a free slot.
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
    // Disposition of a decoded frame (matching FFmpeg's trim + select chain).
    enum class Taken { piped, skipped, ended };

    // Decides whether frame `at` is kept, skipped by subsampling, or past `range_.decode_end`.
    Taken select(long long at) const {
        if (range_.decode_end && at >= *range_.decode_end) {
            return Taken::ended;
        }
        return (at - lead_) % step_ == 0 ? Taken::piped : Taken::skipped;
    }

    // Producer thread: copies selected decoded frames into free ring slots.
    void run() {
        try {
            if (range_.decode_start > 0 && !decoder_->skip(range_.decode_start, stop_)) {
                filled_.put({end_of_video, nullptr});
                return;
            }
            long long number = range_.decode_start;  // Decoded frame index matching FFmpeg's chain.
            while (!stopping_) {
                const std::optional<GpuFrameStream::Picture> picture = decoder_->next(stop_);
                if (!picture) {
                    break;  // Clean EOF.
                }
                const Taken taken = select(number++);
                if (taken == Taken::ended) {
                    decoder_->release(picture->slot);  // Reached end of requested range.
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
        } catch (...) {  // Forward exception to scoring thread.
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    std::unique_ptr<GpuFrameStream> decoder_;
    std::unique_ptr<DeviceSlots> device_;  // Destroyed before decoder_ so handles unimport first.
    std::size_t frame_bytes_;
    std::vector<void*> pinned_;  // Pinned buffers registered with decoder_; unpinned before close.
    int step_;
    FrameRange range_;
    long long lead_ = 0;
    std::atomic<bool> stopping_{false};
    CancelToken stop_;  // Cancelled by close().
};

}  // namespace vml::vship_parts

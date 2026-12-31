// Frame buffers, ring queues, and decoder streams feeding Vship passes (vship_pass.cpp):
// PinnedBuffer (host pinned), DeviceSlots (GPU memory), FrameStream (FFmpeg pipe), and
// NativeFrameStream (in-process decoder). Private to vml_core.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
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
#include <vector>

#include "vml/gpu_frames.h"
#include "vml/threads.h"
#include "vml/vship.h"
#include "vship_run_parts.h"

namespace vml {
class PictureFeed;
namespace platform {
class ChildProcess;
}  // namespace platform
}  // namespace vml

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
std::string exit_code_for_log(int code);

// ------------------------------------------------------------ Frame memory

// Single frame buffer in Vship pinned host memory, rounded up to host_import_alignment
// so GPU decoders can import the entire allocation.
class PinnedBuffer {
public:
    static constexpr std::size_t import_alignment = host_import_alignment;

    PinnedBuffer(const VshipLibrary& library, std::size_t bytes, int gpu_id);
    ~PinnedBuffer();
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    std::uint8_t* data() const { return static_cast<std::uint8_t*>(address_); }
    std::size_t capacity() const { return capacity_; }
    // True if base address meets host-import alignment (Vship aligns to 64 KiB on tested GPUs).
    bool importable() const { return reinterpret_cast<std::uintptr_t>(address_) % import_alignment == 0; }

    // Returns the 3 plane pointers in Vship's expected channel order.
    std::array<const std::uint8_t*, 3> planes(const VshipImageFormat& format,
                                              const std::array<std::size_t, 3>& sizes) const;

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
                                             const std::string& label, int gpu_id, bool own_chroma = false);

    // Returns a reason if `library`/`image` cannot use GPU handover slots, or nullopt if supported.
    static std::optional<std::string> refusal_for(const VshipLibrary& library, const VshipImageFormat& image);

    ~DeviceSlots();
    DeviceSlots(const DeviceSlots&) = delete;
    DeviceSlots& operator=(const DeviceSlots&) = delete;

    // Copies decoded surface `picture` into GPU ring slot `slot` synchronously.
    void copy(int picture, int slot);

    // Returns each slot's Vship GPU device addresses in Vship's expected plane order.
    Planes planes() const;

    // Releases imported handles from the decoder before the decoder closes.
    void unimport();

private:
    // Vship requires 16-byte alignment; 256 bytes is cheap and GPU-friendly.
    static constexpr std::uint64_t plane_alignment = 256;

    struct Slot {
        std::uint64_t address = 0;   // Vship device address
        std::uint64_t imported = 0;  // Decoder-side imported device address
        void* import = nullptr;      // Decoder import handle for unimport()
    };

    DeviceSlots(const VshipLibrary& library, GpuFrameStream& decoder, const VshipImageFormat& image,
                const VshipImageFormat::Layout& layout, int gpu_id, bool own_chroma);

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
    FrameRing(const VshipLibrary& library, std::size_t frame_bytes, int gpu_id, bool pinned = true);
    virtual ~FrameRing() = default;
    FrameRing(const FrameRing&) = delete;
    FrameRing& operator=(const FrameRing&) = delete;

    // Returns plane pointers per slot in Vship's channel order.
    virtual Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const;

    // True if planes() returns GPU device addresses rather than host pointers.
    virtual bool on_device() const { return false; }

    // Starts decoding.
    virtual void start() = 0;

    // Stops decoding and joins the producer thread.
    virtual void close() = 0;

    // Returns the next filled slot index, or end_of_video. Rethrows producer errors or Cancelled
    // (polling `cancel` every 100 ms).
    int next(const CancelToken& cancel);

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
                std::function<void()> on_software, int gpu_id, std::unique_ptr<PictureFeed> feed = nullptr);
    ~FrameStream() override;

    void start() override;
    void close() override;

private:
    void run();
    void finish_feed();
    std::tuple<long long, int, std::string> decode(const std::vector<std::string>& command);
    void log_partial_frame(const std::vector<std::string>& command, long long frames, const std::string& cut,
                           bool still_running, int code, int output_error, const std::string& errors) const;
    bool y4m_header(platform::ChildProcess& process);
    bool y4m_frame(platform::ChildProcess& process, std::optional<std::string>& cut);
    std::size_t fill(platform::ChildProcess& process, int slot);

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
                      int gpu_id);
    ~NativeFrameStream() override;

    Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const override;
    bool on_device() const override { return device_ != nullptr; }
    void start() override;
    void close() override;

private:
    // Disposition of a decoded frame (matching FFmpeg's trim + select chain).
    enum class Taken { piped, skipped, ended };

    Taken select(long long at) const;
    void run();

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

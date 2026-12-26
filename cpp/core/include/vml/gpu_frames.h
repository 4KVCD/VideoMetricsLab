// In-process video decoding (GPU and software) for scoring passes (GPU VMAF,
// Vship, and in-app CPU PSNR/SSIM/XPSNR).
//
// Backends share a single C ABI (native/gpu_frames.h): NVIDIA NVDEC (GPU
// memory), Intel oneVPL, AMD AMF / Media Foundation (with D3D11->Vulkan GPU
// handover where supported), Apple VideoToolbox, vvdec-vulkan, and in-process
// software libavcodec. FFmpeg only demuxes compressed packets (`-c:v copy`),
// avoiding the CPU and pipe bandwidth overhead of raw frame pipes.
//
// Decoded and scaled frames match FFmpeg bit-for-bit (native/scale/scale_filter.h).
// PictureChecks verifies every frame count and timestamp against input packets;
// unsupported streams throw GpuDecodeUnavailableError before frame 0, and
// mid-stream failures throw GpuDecodeFailedError so callers fall back to FFmpeg.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "vml/cancel.h"
#include "vml/frame_sync.h"
#include "vml/pair_scorer.h"
#include "vml/video.h"

// Related decoding headers re-exported for callers of gpu_frames.h.
#include "vml/annex_b.h"
#include "vml/decode_errors.h"
#include "vml/decode_facts.h"
#include "vml/decode_plan.h"
#include "vml/decoder_choice.h"
#include "vml/decoding_trust.h"
#include "vml/keyframe_previews.h"
#include "vml/packet_listing.h"
#include "vml/picture_checks.h"
#include "vml/range_seek_proof.h"

namespace vml {

// Alignment (address and size) required for host buffers imported by GPU
// decoders such as vvdec-vulkan (device alignment is 4-64 KiB).
inline constexpr std::size_t host_import_alignment = 64 * 1024;

// Vulkan device/driver identity and memory type for cross-device external
// memory import (used by AMD's handover Vulkan device to match Vulkan VMAF).
struct SharedDevice {
    std::array<std::uint8_t, 16> device_uuid{};
    std::array<std::uint8_t, 16> driver_uuid{};
    std::uint32_t memory_type = 0;
};

// In-process decoded frame stream backed by `backend` on GPU `device`, holding
// display-order frames in a pool of `pool` slots. A feeder thread pushes
// demuxed packets; callers pull slots via next() and return them via release().
// NVIDIA always keeps frames on GPU; AMD does so when `handover` is true and
// supported (preferring Media Foundation, else AMF excluding AV1).
class GpuFrameStream {
public:
    // Opens the decoder and launches the packet-demuxing FFmpeg process (from
    // `start` seconds if set). Throws GpuDecodeUnavailableError if the decoder
    // refuses the stream, or platform::ProcessError if FFmpeg fails to launch.
    GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool, std::string_view backend,
                   const std::string& ffmpeg, const std::string& ffprobe, bool handover = false,
                   std::optional<double> start = std::nullopt, bool shared_output = false);
    ~GpuFrameStream();
    GpuFrameStream(const GpuFrameStream&) = delete;
    GpuFrameStream& operator=(const GpuFrameStream&) = delete;

    // Active decoder backend name ("nvidia", "intel", "amd", "software", etc.).
    const std::string& backend() const;

    // True if zero-copy GPU handover (import_memory / pin) is active.
    bool handover() const;

    // True if this stream and `other` share the same handover library instance
    // (so imported/pinned memory and timeline semaphores are shared). Always
    // true for two NVIDIA streams, never for vvdec-vulkan, and conditional for
    // AMD depending on MF vs AMF fallback.
    bool shares_gpu_memory_with(const GpuFrameStream& other) const;

    // Starts the background packet-feeding thread (or in-process AV2 reader).
    void start();

    // Optional two-slot output pool, installed before start(). Keep both
    // addresses valid until stop_feeder() succeeds, even on cancellation.
    bool accepts_output_slots() const;
    void set_output_slots(std::uint64_t first, std::uint64_t second, std::uint64_t bytes);
    bool stop_feeder();

    // Decoded frame handle: pool slot index and presentation timestamp.
    struct Picture {
        int slot = 0;
        long long pts = 0;
    };

    // Waits for the next decoded frame (polling `cancel` every 100 ms), or
    // returns std::nullopt at verified EOF. Throws GpuDecodeFailedError (or
    // FilmGrainRefusal for software_only plans) on decode/check failure, or Cancelled.
    std::optional<Picture> next(const CancelToken& cancel);

    // Returns a slot to the decoder pool after its frame has been consumed.
    void release(int slot);

    // Discards the next `count` frames without downloading (reporting progress
    // via `on_skipped` every 250 ms). Returns false on early EOF; for seeked
    // streams, throws SeekRefused if frames do not match the seek proof.
    bool skip(long long count, const CancelToken& cancel,
              const std::function<void(long long)>& on_skipped = {});

    // Number of frames skipped by range seeking (0 if decoded from start).
    long long seeked_over() const;

    // Waits up to 60 s for the demuxer's stream time base (used by WindowCut).
    // Throws GpuDecodeFailedError or Cancelled.
    Rational time_base(const CancelToken& cancel);

    // Copies the slot's packed frame (plan.frame_bytes()) to `host`. Throws
    // std::logic_error if `host` is smaller than frame_bytes(). For vvdec-vulkan,
    // `host` must point into importable_buffer() or pinned memory.
    void download(int slot, std::span<std::uint8_t> host);

    // Lazily allocates and imports a single frame_bytes() host buffer for
    // vvdec-vulkan (call before start() so refusal happens pre-pass). Throws
    // GpuDecodeUnavailableError (backend "vvdec") on import failure.
    std::uint8_t* importable_buffer();

    // True if slot_planes() can lend host planes directly without copying.
    bool gives_planes() const;
    // True if the downloads raise 10-bit samples to 12 bits (DecodePlan::raised_to_12), reading back what they wrote:
    // give them ordinary memory, not a GPU's upload memory, which is slow to read.
    bool raises_to_12() const;

    // Returns direct pointers and strides to the cropped host planes in `slot`
    // (valid until release(slot)).
    FramePlanes slot_planes(int slot);

    // Copies `slot`'s luma plane on the GPU into imported memory at `address`
    // with row stride `pitch`.
    void copy_luma(int slot, std::uint64_t address, std::int64_t pitch);

    // True if copy_planes() is supported on this handover stream.
    bool copies_planes() const;

    // Copies `slot`'s Y/U/V planes on the GPU into imported addresses (0 skips a plane).
    void copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                     const std::array<std::int64_t, 3>& pitches);

    // Native 4:2:2/4:4:4 chroma accessors when DecodePlan::keeps_own_chroma is set.
    bool gives_own_chroma() const;
    bool copies_own_planes() const;
    // GPU-copies native Y/U/V planes into imported addresses.
    void copy_own_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                         const std::array<std::int64_t, 3>& pitches);
    // Downloads packed native U and V planes into host memory.
    void download_own_chroma(int slot, std::uint8_t* u, std::uint8_t* v);

    // Returns a Win32 handle to the timeline semaphore signaled by async GPU
    // copies (caller owns handle), or nullptr if copies are synchronous.
    void* timeline();

    // Asynchronous versions of copy_luma / copy_planes; return the timeline
    // semaphore value to wait on (or 0 if completed synchronously).
    std::uint64_t copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch);
    std::uint64_t copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                    const std::array<std::int64_t, 3>& pitches);

    // True if slot_texture() exposes D3D11 shared textures (AMD Media Foundation).
    bool gives_textures() const;

    // Shared D3D11 texture handle (KMT, no keyed mutex), dimensions, and crop
    // origin for `slot` (valid until release(slot)).
    struct Texture {
        void* handle = nullptr;
        unsigned width = 0;
        unsigned height = 0;
        int x = 0;
        int y = 0;
    };
    Texture slot_texture(int slot);

    // Imports an exported Vulkan memory handle (`size` bytes) for GPU copy
    // targets, returning {gpu_address, import_token} or std::nullopt. AMD
    // requires `exporter` to match the scoring Vulkan device and driver.
    std::optional<std::pair<std::uint64_t, void*>> import_memory(void* handle, std::uint64_t size,
                                                                 const SharedDevice* exporter = nullptr);

    // Releases a handle returned by import_memory().
    void unimport(void* memory);

    // Page-locks `host` (`size` bytes) for direct GPU-to-host DMA downloads;
    // returns false if unsupported (downloads still work via staging memory).
    bool pin(void* host, std::uint64_t size);

    // Releases page-locked memory registered with pin().
    void unpin(void* host);

    // Downloads Y/U/V planes into separate caller buffers with custom `pitches`
    // (null pointer skips a plane; handover decoders only).
    void download_planes(int slot, const std::array<void*, 3>& planes, const std::array<std::int64_t, 3>& pitches);

    // Stops decoding and releases resources (idempotent).
    void close();

private:
    std::optional<Picture> next_picture(const CancelToken& cancel);
    bool skip_after_seek(long long count, const CancelToken& cancel, const std::function<void(long long)>& on_skipped);
    // Converts GpuDecodeFailedError to FilmGrainRefusal for software_only plans
    // so fallback layers propagate it instead of retrying FFmpeg.
    void throw_final_if_software_only(const GpuDecodeFailedError& error) const;

    struct State;
    std::shared_ptr<State> state_;  // shared with feeder thread in case close() times out
};

// Opens a pass GpuFrameStream: uses vvdec-vulkan on `vvdec_device` (-1 = auto)
// when `vvdec` is true, else `backend` on device 0. Refusals from vvdec-vulkan
// throw GpuDecodeUnavailableError with backend `vvdec_decoder`.
GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover = false);

}  // namespace vml

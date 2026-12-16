// Decoding videos in the app, without FFmpeg decoding them, for the metrics that take the decoded pictures: VMAF on the
// GPU (Vulkan, CUDA and VMAF v1), Vship's, and PSNR, SSIM and XPSNR in the app.
//
// On NVIDIA's GPUs the pictures are decoded into GPU memory
// (resources/native/nvdec_frames.dll); Intel's and AMD's decoders hand them
// over in system memory (vpl_frames.dll, amf_frames.dll), but for VMAF v1
// on the GPU AMD's pictures stay on the GPU too: decoded by Windows' own
// decoder (Media Foundation's, through Direct3D 11: mf_frames.dll) where it
// opens, else by AMF's, and handed over to Vulkan there. A video FFmpeg
// would decode in software is decoded on the CPU by FFmpeg's own decoders,
// built for the app (software_frames.dll). The libraries share one C API
// (native/gpu_frames.h) and are built by scripts/build_gpu_frames.ps1.
//
// Why: when FFmpeg decodes for VMAF on the GPU, it decodes each picture,
// copies it to system memory, converts it and writes it to a pipe, which
// the app reads and copies again: most of the CPU a GPU metric uses, and at
// 4K more than a pipe carries. Here FFmpeg only copies the compressed stream
// out of its container (-c:v copy, a few MB a second), and the decoder
// decodes it in this process.
//
// The pictures are the same, sample for sample, as FFmpeg's decoding gives,
// and a picture scaled here as FFmpeg's scale filter gives it
// (native/scale/scale_filter.h: swscale's arithmetic, as FFmpeg 9's x86 and
// arm64 builds run it). The pictures that
// come out, and their timestamps, are checked against the packets that went
// in (PictureChecks): a picture the decoder dropped or added fails the run,
// and FFmpeg then decodes the videos. Whatever is not decoded here (a codec
// or format a decoder does not take, another GPU's decoder) is decoded by
// FFmpeg: GpuDecodeUnavailableError comes before the first picture, and
// GpuDecodeFailedError after it.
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

// The decoding's other headers: to be included by the files that use them.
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

// The alignment of host memory a GPU decoder imports (vvdec-vulkan: memory imported in multiples of the device's
// alignment, 4 KiB on the GPUs tried, at most 64 KiB), for its address and its size.
inline constexpr std::size_t host_import_alignment = 64 * 1024;

// What a Vulkan device importing memory that another exported must match,
// and the memory type to allocate it as: the Vulkan VMAF engine's
// (vv_shared_device), for AMD's decoder, whose own Vulkan device imports it
// (GpuFrameStream::import_memory).
struct SharedDevice {
    std::array<std::uint8_t, 16> device_uuid{};
    std::array<std::uint8_t, 16> driver_uuid{};
    std::uint32_t memory_type = 0;
};

// One video decoded by `backend`'s decoder on GPU `device`, its pictures held
// in a pool of `pool` slots, in display order. A thread feeds FFmpeg's
// packets to the decoder; next() hands out the pictures, and each slot is
// given back with release() once its picture has been copied.
//
// NVIDIA's decoder keeps its pictures on the GPU, for import_memory, pin,
// copy_luma and the rest. With `handover`, AMD's does too where it can
// (can_hand_over): through Windows' own decoder where that opens, and
// otherwise through AMF (but AV1 not: AMF hands its pictures over wrongly).
// Where it cannot, it decodes without handing over, and handover() says so.
class GpuFrameStream {
public:
    // With `start` (seconds), the packets are read from there, as FFmpeg's
    // -ss reads them: from the keyframe at or before it, timestamped from it
    // (0 at `start`, the keyframe's below). FFmpeg, which reads the packets,
    // is started here, so that it reads while the decoder opens. Throws
    // GpuDecodeUnavailableError when the decoder cannot start, and
    // platform::ProcessError when FFmpeg cannot.
    GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool, std::string_view backend,
                   const std::string& ffmpeg, const std::string& ffprobe, bool handover = false,
                   std::optional<double> start = std::nullopt);
    ~GpuFrameStream();
    GpuFrameStream(const GpuFrameStream&) = delete;
    GpuFrameStream& operator=(const GpuFrameStream&) = delete;

    // The decoder: "nvidia", "intel", "amd" or "software".
    const std::string& backend() const;

    // Whether the pictures are handed over on the GPU (import_memory and pin
    // work): NVIDIA's always, AMD's when opened with handover where it can.
    bool handover() const;

    // Whether this stream and `other` both hand over through the same
    // decoder library, so that memory one imports or pins is the other's to
    // copy into, and one timeline signals both streams' copies. NVIDIA's
    // always are; two AMD streams need not be: each falls back from Windows'
    // own decoder (mf_frames.dll) to AMF's (amf_frames.dll) on its own, and
    // each library has a Vulkan device, and imports, of its own. Two
    // vvdec-vulkan streams never are: each decoder keeps its own imports.
    bool shares_gpu_memory_with(const GpuFrameStream& other) const;

    // Starts the thread that feeds the packets to the decoder (and an AV2
    // video's reader, which runs in this process).
    void start();

    // A picture handed out: its slot, and its timestamp.
    struct Picture {
        int slot = 0;
        long long pts = 0;
    };

    // The next picture, or nothing at the video's end (which is then
    // checked, see PictureChecks). Checks `cancel` every 100 ms while it
    // waits. Throws GpuDecodeFailedError when decoding failed or the
    // pictures do not match the packets (FilmGrainRefusal for a plan only the
    // software decoder makes the pictures of: DecodePlan::software_only), and
    // Cancelled.
    std::optional<Picture> next(const CancelToken& cancel);

    // Gives a slot back to the decoder once its picture has been copied.
    void release(int slot);

    // Passes over the next `count` pictures, their slots given back without
    // a copy: the frames before those a ranged run decodes (frame_range.h),
    // counted as next() hands them out. `on_skipped` is told how many have
    // gone every quarter of a second. False when the video ends first.
    // Throws as next(). A seeked stream (DecodePlan::seek) passes over only
    // those from its seek to picture `count`, and throws SeekRefused should its
    // pictures not be those, or its decoding fail, before it gets there.
    bool skip(long long count, const CancelToken& cancel,
              const std::function<void(long long)>& on_skipped = {});

    // How many pictures its seek saved skip() from passing over; 0 without one.
    long long seeked_over() const;

    // The time base of the pictures' timestamps, once FFmpeg has reported it
    // (before the first packet), for cutting a window of them by time
    // (grain_feed.h's WindowCut). Waits up to a minute. Throws
    // GpuDecodeFailedError when FFmpeg gave none, and Cancelled.
    Rational time_base(const CancelToken& cancel);

    // Copies the slot's picture, planes packed, to `host`. The decoder writes
    // the whole frame of its plan (frame_bytes(): the luma alone for a plan of
    // it), so a `host` of less, for a luma out of whole frames say, is refused
    // (std::logic_error). vvdec-vulkan's decoder copies only into its
    // importable_buffer() or memory it pinned.
    void download(int slot, std::span<std::uint8_t> host);

    // vvdec-vulkan's decoder: a buffer of the plan's frame_bytes() that it
    // has imported, so that download() has its GPU copy each picture there,
    // made at the first call (before start(), so that a refusal comes before
    // the pass). It lives until the decoder has closed (close()), and is left
    // with a decoder that does not close. Throws GpuDecodeUnavailableError
    // (backend vvdec) where the decoder cannot import it.
    std::uint8_t* importable_buffer();

    // Whether slot_planes gives this stream's pictures (can_lend_planes).
    bool gives_planes() const;

    // The slot's picture where the decoder holds it, cropped, to be read in
    // place of a download: each plane's first sample and the bytes from one
    // row to the next. Valid until the slot is given back.
    FramePlanes slot_planes(int slot);

    // Copies the slot's luma plane to GPU memory at `address` that
    // import_memory imported, with rows `pitch` bytes apart (a decoder that
    // hands over).
    void copy_luma(int slot, std::uint64_t address, std::int64_t pitch);

    // Whether copy_planes can copy this decoder's pictures (one that hands
    // over).
    bool copies_planes() const;

    // As copy_luma, for the slot's Y, U and V planes, each to its own
    // address in imported memory with rows `pitches` bytes apart; an address
    // of 0 skips that plane.
    void copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                     const std::array<std::int64_t, 3>& pitches);

    // Of a 4:2:2 or 4:4:4 video whose plan keeps its own chroma (DecodePlan::keeps_own_chroma): whether
    // download_own_chroma, and copy_own_planes on the GPU, give it.
    bool gives_own_chroma() const;
    bool copies_own_planes() const;
    // As copy_planes, with the video's own U and V.
    void copy_own_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                         const std::array<std::int64_t, 3>& pitches);
    // The video's own U and V of the slot into system memory, their rows packed.
    void download_own_chroma(int slot, std::uint8_t* u, std::uint8_t* v);

    // The timeline semaphore that copy_luma_async's and copy_planes_async's
    // copies signal (AMD's hand-over), as a Win32 handle for another Vulkan
    // device on the GPU to import; the caller closes it. nullptr where there
    // is none: the copies are then waited for instead.
    void* timeline();

    // As copy_luma and copy_planes, without waiting for the copy: the value
    // the timeline semaphore reaches once it is done, for the GPU to wait
    // for (0 when the copy was waited for after all).
    std::uint64_t copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch);
    std::uint64_t copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                    const std::array<std::int64_t, 3>& pitches);

    // Whether slot_texture gives this stream's pictures: those of Windows'
    // own decoder, handing over.
    bool gives_textures() const;

    // A slot's picture where the decoder left it: its texture's KMT handle (a
    // Direct3D 11 texture shared without a mutex), the texture's size, and
    // the place (x, y) of the picture's first sample in it. Valid until the
    // slot is given back.
    struct Texture {
        void* handle = nullptr;
        unsigned width = 0;
        unsigned height = 0;
        int x = 0;
        int y = 0;
    };
    Texture slot_texture(int slot);

    // Imports GPU memory that Vulkan allocated on this GPU and exported (a
    // Win32 handle to one buffer's allocation of `size` bytes), so that
    // copy_luma can write into it: its address here, and what unimport
    // takes. Nothing where the pictures are not handed over, or the driver
    // cannot share it. AMD's decoder imports into a Vulkan device of its own,
    // which must be `exporter`'s GPU and driver: without it, nothing is
    // imported. With AMD's decoder, memory one stream imports is copied into
    // by every stream of the process that hands over through the same
    // library (shares_gpu_memory_with).
    std::optional<std::pair<std::uint64_t, void*>> import_memory(void* handle, std::uint64_t size,
                                                                 const SharedDevice* exporter = nullptr);

    // Undoes import_memory.
    void unimport(void* memory);

    // Page-locks `size` bytes of this process's memory at `host`, so that a
    // decoder that hands over copies pictures into it directly (otherwise the
    // driver copies them through memory of its own). False where it cannot;
    // downloads then work as before. With AMD's decoder, memory pinned by one
    // stream is written into by every stream of the process that hands over
    // through the same library (shares_gpu_memory_with).
    bool pin(void* host, std::uint64_t size);

    // Undoes pin.
    void unpin(void* host);

    // Copies the slot's Y, U and V planes each to its own address, with rows
    // `pitches` bytes apart (a libvmaf picture's planes); a null address
    // skips that plane. A decoder that hands over only.
    void download_planes(int slot, const std::array<void*, 3>& planes, const std::array<std::int64_t, 3>& pitches);

    // Stops decoding and frees everything; safe to call twice.
    void close();

private:
    std::optional<Picture> next_picture(const CancelToken& cancel);
    bool skip_after_seek(long long count, const CancelToken& cancel, const std::function<void(long long)>& on_skipped);
    // A failed decoding of a plan only this decoder makes the pictures of
    // (DecodePlan::software_only) as FilmGrainRefusal, which the routes'
    // fallbacks pass on: no other route would decode them.
    void throw_final_if_software_only(const GpuDecodeFailedError& error) const;

    struct State;
    std::shared_ptr<State> state_;  // shared with the feeding thread, which may outlive a close that gives up on it
};

// A pass's stream of `info`'s pictures, `pool` slots: vvdec-vulkan's where `vvdec`, on Vulkan device `vvdec_device`
// (-1: the one it picks), its refusal thrown as GpuDecodeUnavailableError with backend vvdec_decoder, which the passes'
// fallbacks turn it off for (gpu_pass.cpp's score_plan); otherwise `backend`'s, on device 0.
GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover = false);

}  // namespace vml

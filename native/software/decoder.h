// Core decoder state, slot pool, chroma conversion, and ahead-of-time scaling shared across all
// `software_frames.cpp` engines (`libavcodec_decoding.h`, `dav1d_decoding.h`, `splot_decoding.h`).
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "av2/display_order.h"
#include "av2/splot_api.h"
#include "dav1d/dav1d_api.h"
#include "frame_queue.h"
#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"
#include "software/libraries.h"
#ifdef __APPLE__
#include "software/biplanar_crop.h"
#endif
#include "software/planar_crop.h"
#include "software/planar_pictures.h"
#if defined(_WIN32) || defined(__linux__)
#include "software/vulkan_pictures.h"
#endif
#ifdef __APPLE__
#include "videotoolbox_frames.h"
#endif

namespace {

// One decoded picture slot held for the consumer (libavcodec AVFrame, dav1d picture, or splot picture).
struct Slot {
    AVFrame *frame = nullptr;
    Dav1dPicture picture{};
    SplotPicture splot_picture{};
    bool held = false;
    // Downsampled 4:2:0 chroma buffer for 4:2:2 / 4:4:4 inputs (`make_chroma`).
    std::vector<uint8_t> chroma;
    // Pre-scaled frame buffer (`scale_ahead`); the underlying decoder frame is released immediately after scaling.
    std::vector<uint8_t> scaled;
    bool picture_released = false;
};

// Active decode backend: libavcodec (CPU, macOS VideoToolbox, or Vulkan), dav1d (AV1), or splot (AV2).
enum class Engine { libavcodec, dav1d, splot, videotoolbox, vulkan };

bool decodes_on_gpu(Engine engine) { return engine == Engine::videotoolbox || engine == Engine::vulkan; }

// Purpose for reading a decoded picture: caller download, decode-thread scaling, or 4:2:2/4:4:4 -> 4:2:0 chroma conversion.
enum class Reading { download, scaling, chroma };

struct Decoder : FrameQueue {
    vml_lcevc::Decoder lcevc;
#ifdef __APPLE__
    AppleScale12 apple_scale;
#endif
    Params params{};
    StreamFormat format{};                 // Defaults to 4:2:0 unless opened via `nvf_open_stream`.
    bool keeps_own_chroma = false;         // Opened via `nvf_open_keeping_chroma`: chroma is read despite `luma_only`.
    long long displayed = 0;               // Total frames queued for `nvf_pop` (checked by `error_reported`).
    Engine engine = Engine::libavcodec;
    std::vector<unsigned char> extradata;  // AV1 sequence header prepended before the first packet.
    PlaneScaler halver;                    // Chroma downsampler for 4:2:2 / 4:4:4 -> 4:2:0 (`make_420_chroma`).
    PlaneScaler scaler;                    // Frame scaler (first stage when two-step scaling is active).
    // Two-step resolution-test scaling (`two_steps`): intermediate dimensions, second-stage scaler, and scratch buffer.
    Params step_one{};
    PlaneScaler via_scaler;
    std::vector<uint8_t> via;
    AVCodecContext *codec_context = nullptr;
    AVBufferRef *hw_device = nullptr;      // Hardware device context for `Engine::videotoolbox`.
#if defined(_WIN32) || defined(__linux__)
    std::unique_ptr<VulkanPictures> vulkan;  // Vulkan decode/hand-over helper for `Engine::vulkan`.
    unsigned vulkan_errors_seen = 0;       // Last observed `g_vulkan_errors` count.
#endif
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;              // Receive target before moving into a `Slot`.
    void *dav = nullptr;                   // Opaque dav1d or splot decoder context.
    Av2DisplayOrder display_order;         // AV2 display-order timestamp tracker.
    unsigned errors_seen = 0;              // Last observed `g_ffmpeg_errors` count.
    StreamErrors own_errors;               // Per-decoder FFmpeg log error counters (via `codec_context->opaque`).
    unsigned own_seen = 0;                 // Last observed `own_errors.all` count.

    std::vector<Slot> slots;
    std::deque<int> free_slots;

    // True when chroma must be downsampled to 4:2:0 (skipped when `luma_only` is set).
    bool makes_chroma() const { return format.chroma != format.out_chroma && !params.luma_only; }
    bool reads_chroma() const { return !params.luma_only || keeps_own_chroma; }
    // VideoToolbox's pictures for a 12-bit comparison are scaled and converted by their own download.
    bool converts_on_download() const { return engine == Engine::videotoolbox && params.shift == 4; }
};

// Blocks until a free slot is available and returns its index, or -1 if decoding stopped.
int take_slot(Decoder *d) {
    std::unique_lock<std::mutex> guard(d->mutex);
    d->changed.wait(guard, [d] { return !d->free_slots.empty() || d->aborted || d->failed; });
    if (d->aborted || d->failed) return -1;
    int slot = d->free_slots.front();
    d->free_slots.pop_front();
    return slot;
}

bool make_chroma(Decoder *d, Slot &slot);
bool scale_ahead(Decoder *d, Slot &slot);

// Runs optional chroma downsampling and ahead-of-time scaling on `slot`, then queues it for `nvf_pop`.
bool queue_picture(Decoder *d, int slot, long long pts) {
    if (!d->converts_on_download()) {
        if (d->makes_chroma() && !make_chroma(d, d->slots[slot])) return false;
        if (is_scaled(d->params) && !scale_ahead(d, d->slots[slot])) return false;
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->slots[slot].held = true;
    d->ready.push_back({slot, pts});
    d->displayed++;
    d->changed.notify_all();
    return true;
}

// Returns the decoder's underlying picture reference in `slot` back to its library pool (thread-safe).
void release_picture(Decoder *d, Slot &slot) {
    if (slot.picture_released) return;
    switch (d->engine) {
    case Engine::dav1d:
        if (slot.frame) g_av.av_frame_free(&slot.frame);
        else g_dav1d.picture_unref(&slot.picture);
        break;
    case Engine::splot: g_splot.picture_unref(&slot.splot_picture); break;
    case Engine::libavcodec:
    case Engine::videotoolbox:
    case Engine::vulkan: g_av.av_frame_unref(slot.frame); break;
    }
    slot.picture_released = true;
}

void unhold(Decoder *d, Slot &slot) {
    release_picture(d, slot);
    slot.picture_released = false;
    slot.held = false;
}

// Extracts raw plane pointers and row strides from a software-decoded `slot`.
void picture_planes(Decoder *d, Slot &slot, uint8_t *planes[3], ptrdiff_t pitches[3]) {
    if (d->engine == Engine::dav1d && !slot.frame) {
        for (int c = 0; c < 3; c++) planes[c] = static_cast<uint8_t *>(slot.picture.data[c]);
        pitches[0] = slot.picture.stride[0];
        pitches[1] = pitches[2] = slot.picture.stride[1];
    } else if (d->engine == Engine::splot) {
        // splot plane pointers already point to the first visible sample.
        for (int c = 0; c < 3; c++) {
            planes[c] = static_cast<uint8_t *>(const_cast<void *>(slot.splot_picture.planes[c].data));
            pitches[c] = slot.splot_picture.planes[c].stride;
        }
    } else {
        for (int c = 0; c < 3; c++) {
            planes[c] = slot.frame->data[c];
            pitches[c] = slot.frame->linesize[c];
        }
    }
}

// Returns the cropped view of a software-decoded `slot` in its native chroma format.
CroppedPicture decoded_crop(Decoder *d, Slot &slot) {
    uint8_t *planes[3];
    ptrdiff_t pitches[3];
    picture_planes(d, slot, planes, pitches);
    return crop_picture(d->params, planes, pitches, d->format.chroma);
}

// Replaces `picture`'s chroma planes with `slot.chroma` (or drops them for `luma_only`) when converting to 4:2:0.
CroppedPicture with_made_chroma(const Decoder *d, const Slot &slot, CroppedPicture picture) {
    if (d->format.chroma == d->format.out_chroma) return picture;
    return with_420_chroma(d->params, picture, d->makes_chroma() ? &slot.chroma : nullptr);
}

// Invokes `use` with the cropped view of `slot` (locking VideoToolbox buffers or downloading requested
// Vulkan planes to host memory as needed). Returns false if reading failed and stopped the decoder.
template <typename Use>
bool read_crop(Decoder *d, Slot &slot, Reading reading, const Use &use) {
#if defined(_WIN32) || defined(__linux__)
    if (d->engine == Engine::vulkan) {
        const bool chroma_kept = d->format.chroma == d->format.out_chroma && !d->params.luma_only;
        const WantedPlanes wanted = reading == Reading::chroma ? WantedPlanes{false, true} : WantedPlanes{true, chroma_kept};
        if (d->vulkan->read(slot.frame, wanted, reading != Reading::download, use)) return true;
        d->fail("the GPU's picture could not be read");
        return false;
    }
#else
    (void)reading;
#endif
#ifdef __APPLE__
    if (d->engine == Engine::videotoolbox) {
        const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(slot.frame->data[3]));
        // Packed y416 is read only by the dedicated 12-bit downloader.
        if (!planes.ok() || planes.packed) {
            d->fail(VT_UNREADABLE);
            return false;
        }
        use(crop_biplanar(d->params, planes.y, planes.pitch, planes.uv, planes.uv_pitch, d->format.chroma));
        return true;
    }
#endif
    use(decoded_crop(d, slot));
    return true;
}

// Returns `&d->slots[slot]` if currently held by the caller, or nullptr otherwise.
Slot *held_slot(Decoder *d, int slot) {
    if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return nullptr;
    Slot &held = d->slots[slot];
    std::lock_guard<std::mutex> guard(d->mutex);
    return held.held ? &held : nullptr;
}

// Downsamples 4:2:2 or 4:4:4 chroma in `slot` to 4:2:0 on the decode thread, leaving luma untouched.
bool make_chroma(Decoder *d, Slot &slot) {
    return read_crop(d, slot, Reading::chroma, [&](const CroppedPicture &crop) {
        make_420_chroma(d->params, d->halver, crop, slot.chroma);
    });
}

// Scales `slot` on the decode thread immediately after decode so `nvf_download` only copies bytes and
// the decoder's frame returns to its pool right away (scaling on the consumer thread stalled scoring by
// ~8 ms/frame on 4K 10-bit HEVC -> 1080p). For two-step resolution tests, scales into `d->via` first.
bool scale_ahead(Decoder *d, Slot &slot) {
    slot.scaled.resize(frame_bytes(d->params, d->format.out_chroma));
    const bool two = two_steps(d->params);
    const Params &p = two ? d->step_one : d->params;
    uint8_t *out = two ? d->via.data() : slot.scaled.data();
    bool read = true;
    if (d->engine == Engine::videotoolbox && d->format.chroma == CHROMA_420) {
#ifdef __APPLE__
        // Read VideoToolbox NV12/P010 planes directly in place (`videotoolbox_frames.h`).
        const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(slot.frame->data[3]));
        read = planes.ok();
        if (read) {
            scale_frame(p, d->scaler, planes.y, planes.uv, planes.pitch, true, out);
        } else {
            d->fail(VT_UNREADABLE);
        }
#endif
    } else {
        read = read_crop(d, slot, Reading::scaling, [&](const CroppedPicture &crop) {
            scale_planar(p, d->scaler, with_made_chroma(d, slot, crop), out);
        });
    }
    release_picture(d, slot);
    if (read && two)
        scale_via(d->params, d->via_scaler, d->via.data(), d->format.out_chroma, slot.scaled.data());
    return read;
}

// Returns an in-place `CroppedPicture` view for a held software unscaled slot, or std::nullopt otherwise.
std::optional<CroppedPicture> held_picture(Decoder *d, int slot) {
    Slot *held = held_slot(d, slot);
    if (!held || is_scaled(d->params) || decodes_on_gpu(d->engine)) return std::nullopt;
    return with_made_chroma(d, *held, decoded_crop(d, *held));
}

// Maps `ChromaFormat` to its display name or matching dav1d/splot pixel layout constant.
const char *chroma_name(int chroma) {
    return chroma == CHROMA_444 ? "4:4:4" : chroma == CHROMA_422 ? "4:2:2" : "4:2:0";
}
int picture_layout(int chroma) {
    static_assert(kDav1dI420 == kSplotI420 && kDav1dI422 == kSplotI422 && kDav1dI444 == kSplotI444);
    return chroma == CHROMA_444 ? kDav1dI444 : chroma == CHROMA_422 ? kDav1dI422 : kDav1dI420;
}

// Validates a decoded picture's dimensions, chroma layout, and bit depth against `d->params`.
std::optional<Failure> picture_wrong(const Decoder *d, int width, int height, int layout, int depth) {
    if (width != d->params.width || height != d->params.height) return wrong_size(width, height, d->params);
    if (layout != picture_layout(d->format.chroma) || depth != d->params.bit_depth)
        return Failure{FAILURE_OTHER,
                       std::string("a picture is not ") + chroma_name(d->format.chroma) + " at the video's depth"};
    return std::nullopt;
}

// Allocates a `Decoder` for `engine` with all slots free (copying AV1 extradata for dav1d).
Decoder *allocate_decoder(const Params &params, const StreamFormat &format, Engine engine) {
    Decoder *d = new Decoder();
    d->params = params;
    d->format = format;
    d->engine = engine;
    if (engine == Engine::dav1d && params.extradata && params.extradata_size > 0)
        d->extradata.assign(params.extradata, params.extradata + params.extradata_size);
    d->params.extradata = nullptr;
    d->slots.resize(params.pool);
    for (int slot = 0; slot < params.pool; slot++) d->free_slots.push_back(slot);
    return d;
}

// Precomputes chroma-halving and scaling filters (both stages for two-step resolution tests).
// Returns false with `LEFT_TO_FFMPEG_DOWNSCALE` if the downscale ratio exceeds filter limits.
bool prepare_scaling(Decoder *d, std::string &why) {
    if (d->converts_on_download()) return true;
    const int chroma = d->format.out_chroma;
    if (d->makes_chroma()) prepare_halver(d->params, d->halver, d->format.chroma);
    if (!is_scaled(d->params)) return true;
    const bool two = two_steps(d->params);
    if (two) {
        d->step_one = first_step(d->params);
        d->via.resize(frame_bytes(d->step_one, chroma));
    }
    if (prepare_scaler(two ? d->step_one : d->params, d->scaler, chroma) &&
        (!two || prepare_scaler(second_step(d->params), d->via_scaler, chroma)))
        return true;
    why = LEFT_TO_FFMPEG_DOWNSCALE;
    return false;
}

void destroy(Decoder *d) {
#if defined(_WIN32) || defined(__linux__)
    d->vulkan.reset();  // Wait for Vulkan copies before freeing the frames they read.
#endif
    for (Slot &slot : d->slots) {
        if (slot.held) unhold(d, slot);
        if (slot.frame) g_av.av_frame_free(&slot.frame);
    }
    if (d->codec_context) g_av.avcodec_free_context(&d->codec_context);
    if (d->hw_device) g_av.av_buffer_unref(&d->hw_device);
    {
        // Safe to unregister now that the codec context and its worker threads are destroyed.
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.erase(&d->own_errors);
    }
    if (d->packet) g_av.av_packet_free(&d->packet);
    if (d->frame) g_av.av_frame_free(&d->frame);
    if (d->dav && d->engine == Engine::dav1d) g_dav1d.close(&d->dav);
    if (d->dav && d->engine == Engine::splot) g_splot.close(&d->dav);
    delete d;
}

}  // namespace

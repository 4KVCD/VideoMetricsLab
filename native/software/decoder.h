// The decoder the scores are made from, whatever library decodes its video: its
// slots, the pictures in them and the scaling of those. The libraries' own parts
// are libavcodec_decoding.h, dav1d_decoding.h and splot_decoding.h.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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
#ifdef _WIN32
#include "software/vulkan_pictures.h"
#endif
#ifdef __APPLE__
#include "videotoolbox_frames.h"
#endif

namespace {

// A decoded picture held for the caller: libavcodec's frame, dav1d's or splot's picture.
struct Slot {
    AVFrame *frame = nullptr;
    Dav1dPicture picture{};
    SplotPicture splot_picture{};
    bool held = false;
    // A 4:2:2 or 4:4:4 video's chroma made 4:2:0 when it was decoded (make_chroma)
    std::vector<uint8_t> chroma;
    // A scaled video's picture, scaled when it was decoded (scale_ahead); the
    // decoder's own picture was let go then.
    std::vector<uint8_t> scaled;
    bool picture_released = false;
};

// Which library decodes a decoder's video: libavcodec in software or on the GPU, with VideoToolbox on a Mac
// (videotoolbox_frames.h) and Vulkan on Windows (vulkan_pictures.h); dav1d; splot.
enum class Engine { libavcodec, dav1d, splot, videotoolbox, vulkan };

bool decodes_on_gpu(Engine engine) { return engine == Engine::videotoolbox || engine == Engine::vulkan; }

// What a decoded picture is read for: the caller's download; or, ahead of it on the decoding thread, its scaling, or
// its chroma made 4:2:0.
enum class Reading { download, scaling, chroma };

struct Decoder : FrameQueue {
    Params params{};
    StreamFormat format{};                 // 4:2:0 in and out, but for the videos opened with one (nvf_open_stream)
    long long displayed = 0;  // the pictures given to nvf_pop's queue (error_reported)
    Engine engine = Engine::libavcodec;
    std::vector<unsigned char> extradata;  // AV1: the sequence header, before the first packet
    PlaneScaler halver;                    // when 4:2:2 or 4:4:4 chroma is made 4:2:0 (make_420_chroma)
    PlaneScaler scaler;                    // when the pictures are scaled (in two steps: the first step's)
    // A resolution test's two steps (two_steps): the first's Params (first_step), the second's filters, and the
    // picture between them (scale_via)
    Params step_one{};
    PlaneScaler via_scaler;
    std::vector<uint8_t> via;
    AVCodecContext *codec_context = nullptr;
    AVBufferRef *hw_device = nullptr;      // VideoToolbox's, for Engine::videotoolbox
#ifdef _WIN32
    std::unique_ptr<VulkanPictures> vulkan;  // for Engine::vulkan
    unsigned vulkan_errors_seen = 0;       // g_vulkan_errors when this decoder last looked
#endif
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;              // received into, then moved into a slot
    void *dav = nullptr;                   // dav1d's or splot's decoder
    Av2DisplayOrder display_order;         // AV2: the stamps of the units fed, to time its pictures by
    unsigned errors_seen = 0;              // g_ffmpeg_errors when this decoder last looked
    StreamErrors own_errors;               // its own (count_errors): its codec context's opaque
    unsigned own_seen = 0;                 // own_errors.all when this decoder last looked

    std::vector<Slot> slots;
    std::deque<int> free_slots;

    // Whether the pictures' chroma is made 4:2:0 here: not where only the luma is read.
    bool makes_chroma() const { return format.chroma != format.out_chroma && !params.luma_only; }
};

// A free slot, once there is one; -1 when decoding has stopped.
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

// The decoded picture in `slot` given to nvf_pop; its chroma made 4:2:0
// first where it is not, and a scaled video's scaled. False when decoding
// has stopped.
bool queue_picture(Decoder *d, int slot, long long pts) {
    if (d->makes_chroma() && !make_chroma(d, d->slots[slot])) return false;
    if (is_scaled(d->params) && !scale_ahead(d, d->slots[slot])) return false;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->slots[slot].held = true;
    d->ready.push_back({slot, pts});
    d->displayed++;
    d->changed.notify_all();
    return true;
}

// The decoder's picture in `slot` goes back to its pool (thread-safe in each library).
void release_picture(Decoder *d, Slot &slot) {
    if (slot.picture_released) return;
    switch (d->engine) {
    case Engine::dav1d: g_dav1d.picture_unref(&slot.picture); break;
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

// The decoder's picture in `slot`, in software: each plane's first sample and
// the bytes from one row to the next.
void picture_planes(Decoder *d, Slot &slot, uint8_t *planes[3], ptrdiff_t pitches[3]) {
    if (d->engine == Engine::dav1d) {
        for (int c = 0; c < 3; c++) planes[c] = static_cast<uint8_t *>(slot.picture.data[c]);
        pitches[0] = slot.picture.stride[0];
        pitches[1] = pitches[2] = slot.picture.stride[1];
    } else if (d->engine == Engine::splot) {
        // splot's planes start at their first visible sample.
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

// The decoder's picture in `slot`, in software, cropped; its chroma the
// decoder's own.
CroppedPicture decoded_crop(Decoder *d, Slot &slot) {
    uint8_t *planes[3];
    ptrdiff_t pitches[3];
    picture_planes(d, slot, planes, pitches);
    return crop_picture(d->params, planes, pitches, d->format.chroma);
}

// `picture`, the decoder's crop in `slot`, as it is handed back before any
// scaling: with the chroma made for it (make_chroma), or none where only the
// luma of a 4:2:2 or 4:4:4 video is read.
CroppedPicture with_made_chroma(const Decoder *d, const Slot &slot, CroppedPicture picture) {
    if (d->format.chroma == d->format.out_chroma) return picture;
    return with_420_chroma(d->params, picture, d->makes_chroma() ? &slot.chroma : nullptr);
}

// Gives `use` the decoder's picture in `slot`, cropped: a software one's;
// VideoToolbox's 4:2:2 or 4:4:4 one, locked meanwhile; or Vulkan's, the planes
// `reading` needs copied into system memory. False (decoding has stopped)
// when that cannot be read.
template <typename Use>
bool read_crop(Decoder *d, Slot &slot, Reading reading, const Use &use) {
#ifdef _WIN32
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
        if (!planes.ok()) {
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

// The slot the caller holds, or null for one it does not.
Slot *held_slot(Decoder *d, int slot) {
    if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return nullptr;
    Slot &held = d->slots[slot];
    std::lock_guard<std::mutex> guard(d->mutex);
    return held.held ? &held : nullptr;
}

// The chroma of the 4:2:2 or 4:4:4 picture in `slot` made 4:2:0 as soon as it is
// decoded, on the decoding thread, as scale_ahead scales; its luma stays
// where the decoder put it. False when the picture cannot be read.
bool make_chroma(Decoder *d, Slot &slot) {
    return read_crop(d, slot, Reading::chroma, [&](const CroppedPicture &crop) {
        make_420_chroma(d->params, d->halver, crop, slot.chroma);
    });
}

// A scaled video's picture, scaled into the slot as soon as it is decoded, on
// the decoding thread: the caller, scoring the pictures before it meanwhile,
// then only copies it (nvf_download), and the decoder's picture goes back to
// its pool at once. Scaled in the download instead, on the caller's thread,
// the scaling held up the scoring: 8 ms a picture for a 4K 10-bit HEVC
// reference scaled to 1080p, which made the run slower than FFmpeg's pipe.
// In two steps (two_steps), the first scales into d->via, which the second
// scales into the slot once the decoder's picture is back in its pool.
// False when the picture cannot be read (decoding has stopped).
bool scale_ahead(Decoder *d, Slot &slot) {
    slot.scaled.resize(frame_bytes(d->params, d->format.out_chroma));
    const bool two = two_steps(d->params);
    const Params &p = two ? d->step_one : d->params;
    uint8_t *out = two ? d->via.data() : slot.scaled.data();
    bool read = true;
    if (d->engine == Engine::videotoolbox && d->format.chroma == CHROMA_420) {
#ifdef __APPLE__
        // VideoToolbox's NV12 or P010 planes, read where they are (videotoolbox_frames.h).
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

// The caller's picture in `slot` where it is (with_made_chroma). Nothing for
// a slot that is not held, a scaled video's (scale_ahead) or a GPU's.
std::optional<CroppedPicture> held_picture(Decoder *d, int slot) {
    Slot *held = held_slot(d, slot);
    if (!held || is_scaled(d->params) || decodes_on_gpu(d->engine)) return std::nullopt;
    return with_made_chroma(d, *held, decoded_crop(d, *held));
}

// A ChromaFormat's name, and dav1d's and splot's number of it.
const char *chroma_name(int chroma) {
    return chroma == CHROMA_444 ? "4:4:4" : chroma == CHROMA_422 ? "4:2:2" : "4:2:0";
}
int picture_layout(int chroma) {
    static_assert(kDav1dI420 == kSplotI420 && kDav1dI422 == kSplotI422 && kDav1dI444 == kSplotI444);
    return chroma == CHROMA_444 ? kDav1dI444 : chroma == CHROMA_422 ? kDav1dI422 : kDav1dI420;
}

// What is wrong with a picture of `width` x `height`, `layout` and `depth`
// for this decoder's video, or nothing.
std::optional<Failure> picture_wrong(const Decoder *d, int width, int height, int layout, int depth) {
    if (width != d->params.width || height != d->params.height) return wrong_size(width, height, d->params);
    if (layout != picture_layout(d->format.chroma) || depth != d->params.bit_depth)
        return Failure{FAILURE_OTHER,
                       std::string("a picture is not ") + chroma_name(d->format.chroma) + " at the video's depth"};
    return std::nullopt;
}

// A decoder of `params` by `engine`, not yet started: AV1's sequence header
// kept for dav1d, all its slots free.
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

// The filters of chroma made 4:2:0 and of a scaled video, made once:
// in two steps, each step's, and the picture between them. False (why)
// where the downscale is too large for one step's filters.
bool prepare_scaling(Decoder *d, std::string &why) {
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
#ifdef _WIN32
    d->vulkan.reset();  // its copies end before the pictures they read go
#endif
    for (Slot &slot : d->slots) {
        if (slot.held) unhold(d, slot);
        if (slot.frame) g_av.av_frame_free(&slot.frame);
    }
    if (d->codec_context) g_av.avcodec_free_context(&d->codec_context);
    if (d->hw_device) g_av.av_buffer_unref(&d->hw_device);
    {
        // After the context and its threads are gone: none reports for it now.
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

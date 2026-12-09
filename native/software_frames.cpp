// software_frames: decodes a video on the CPU in the scoring process and
// hands back its pictures cropped and laid out as the GPU metrics read them.
// It is for the videos FFmpeg would decode in software, the counterpart of
// nvdec_frames.cpp, vpl_frames.cpp and amf_frames.cpp, with the same C API
// (gpu_frames.h).
//
// Don't pipe these videos to the scoring process from FFmpeg: every picture
// goes through raw, 25 MB a frame at 4K, and a Windows pipe carries 60-80
// such frames a second however fast the decoding is. Here they are decoded
// in this process by FFmpeg's own decoders: FFmpeg 9.0.2's libavcodec and
// libavutil, built for the app with only the decoders below (LGPL;
// resources/tools/ffmpeg, from scripts/build_ffmpeg_decoders.ps1). AV1 is
// decoded by dav1d (BSD; beside them, from scripts/build_dav1d.ps1), because
// this FFmpeg has no dav1d wrapper and FFmpeg's own AV1 decoder only drives a
// GPU's; AV2, which FFmpeg does not decode, by splot (an AV2 decoder in
// Rust; scripts/build_splot.ps1). The app loads them
// (cpp/core/src/decoder_library.cpp) and hands them over with nvf_set_libraries;
// this library links none. It is compiled against FFmpeg's headers
// (native/ffmpeg) and refuses libraries of another major version; of dav1d
// and splot it mirrors the few structures it uses (dav1d/dav1d_api.h,
// av2/splot_api.h), checked against their versions. The app feeds the packets FFmpeg copies out of the container
// with their timestamps (a raw stream's made up), as for the GPU decoders;
// AV2's units, which FFmpeg cannot read, come from the app's own reader.
//
// Their pictures are the same as FFmpeg's decode, sample for sample. The
// film grain a stream asks for is as the video is scored (Params::film_grain):
// left out, its parameters exported; or added, VVC's H.274 by VVdeC (FFmpeg's
// libvvdec, of either model at any depth), AFGS1 as FFmpeg 9 adds it and
// AV1's by dav1d, AV2's by splot; or, the grain not known, as the decoders add it by
// themselves (FFmpeg's H.274 at 8 bits only). Pictures are held as the
// decoder made them, by reference, until the caller has downloaded them or
// read them where they are (nvf_slot_planes, for a picture a download would
// only copy). nvf_download makes the one CPU pass a picture costs, straight
// into the caller's buffer: it copies the crop's planes, aligns 10-bit
// samples as asked and widens 8-bit ones as FFmpeg widens them, or scales
// the crop with the GPU decoders' filters (scale_filter.h), in bands of rows
// on a few threads (scale_bands.h), as FFmpeg's scale filter scales in
// slices; a resolution test's in two steps (two_steps), as its two scale
// filters do.
//
// A damaged stream is left to FFmpeg. Its decoders conceal damage, and one
// FFmpeg's concealment is not another's: on a stream with a few garbled
// packets, FFmpeg 9 lost 200 frames where 7.1 gave every one. The FFmpeg the
// app runs is the user's, of whatever version. libavcodec reports
// what it finds at its error level, which this library counts (the log goes
// nowhere else: ffmpeg.exe's is read by the app, but this one would print to
// the scoring process's console), and dav1d or splot fails decoding: either stops
// decoding here, and the run is made again through FFmpeg.
//
// One thread feeds the packets (nvf_push, nvf_finish) and waits for a free
// slot when the pool is full; nvf_pop, nvf_download, nvf_slot_planes and
// nvf_release come from another.
//
// Black-bar detection's keyframe previews are decoded here too, demuxer
// and all (nvf_keyframe_luma, with libavformat: nvf_set_demuxer): one
// picture each, for which starting and ending an ffmpeg.exe cost 23 ms (of
// 80 ms for a 1080p H.264 preview), and a filter, Y4M and a pipe more.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdarg>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include "libavcodec/avcodec.h"
#include "libavformat/avformat.h"
#include "libavutil/dict.h"
#include "libavutil/error.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/pixdesc.h"
#ifdef __APPLE__
#include "libavutil/buffer.h"
#include "libavutil/hwcontext.h"
#endif
}

#include "dav1d/dav1d_api.h"
#include "av2/display_order.h"
#include "av2/splot_api.h"
#include "frame_queue.h"
#include "gpu_frames.h"
#include "grain/grain_decoding.h"
#ifdef __APPLE__
#include "videotoolbox_frames.h"
#endif

namespace {

// The FFmpeg program, as the reasons for leaving a video to it name it (the
// app logs them): ffmpeg.exe on Windows, ffmpeg elsewhere.
#ifdef _WIN32
constexpr const char *ffmpeg_program = "ffmpeg.exe";
#else
constexpr const char *ffmpeg_program = "ffmpeg";
#endif

// ------------------------------------------------------------- FFmpeg's

// libavutil's and libavcodec's functions, as the app's FFmpeg exports them.
struct Ffmpeg {
    decltype(&::avutil_version) avutil_version;
    decltype(&::av_frame_alloc) av_frame_alloc;
    decltype(&::av_frame_free) av_frame_free;
    decltype(&::av_frame_unref) av_frame_unref;
    decltype(&::av_frame_move_ref) av_frame_move_ref;
    decltype(&::av_dict_set) av_dict_set;
    decltype(&::av_dict_free) av_dict_free;
    decltype(&::av_strerror) av_strerror;
    decltype(&::av_mallocz) av_mallocz;
    decltype(&::av_log_set_callback) av_log_set_callback;
    decltype(&::avcodec_version) avcodec_version;
    decltype(&::avcodec_find_decoder_by_name) avcodec_find_decoder_by_name;
    decltype(&::avcodec_alloc_context3) avcodec_alloc_context3;
    decltype(&::avcodec_open2) avcodec_open2;
    decltype(&::avcodec_free_context) avcodec_free_context;
    decltype(&::avcodec_send_packet) avcodec_send_packet;
    decltype(&::avcodec_receive_frame) avcodec_receive_frame;
    decltype(&::av_packet_alloc) av_packet_alloc;
    decltype(&::av_packet_free) av_packet_free;
    decltype(&::av_new_packet) av_new_packet;
    decltype(&::av_packet_unref) av_packet_unref;
#ifdef __APPLE__
    // VideoToolbox's decoding through libavcodec (Engine::videotoolbox),
    // bound apart: without them the Mac decodes in software only.
    decltype(&::av_hwdevice_ctx_create) av_hwdevice_ctx_create;
    decltype(&::av_buffer_ref) av_buffer_ref;
    decltype(&::av_buffer_unref) av_buffer_unref;
#endif
};

// -------------------------------------------- dav1d's and splot's, as mirrored

// dav1d's functions, as this library calls them, over its structures
// (dav1d/dav1d_api.h); splot's are SplotCalls (av2/splot_api.h).
template <typename SettingsT, typename DataT, typename PictureT>
struct DavApi {
    using Settings = SettingsT;
    using Data = DataT;
    using Picture = PictureT;
    const char *name;  // "dav1d": its functions' prefix, and for messages
    unsigned api_major;
    unsigned (*version_api)() = nullptr;
    void (*default_settings)(Settings *) = nullptr;
    int (*open)(void **, const Settings *) = nullptr;
    int (*send_data)(void *, Data *) = nullptr;
    int (*get_picture)(void *, Picture *) = nullptr;
    void (*close)(void **) = nullptr;
    uint8_t *(*data_create)(Data *, size_t) = nullptr;
    void (*data_unref)(Data *) = nullptr;
    void (*picture_unref)(Picture *) = nullptr;
};
using Dav1d = DavApi<Dav1dSettings, Dav1dData, Dav1dPicture>;
static_assert(kDav1dI420 == kSplotI420, "dav1d's and splot's layouts");

Ffmpeg g_av{};
Dav1d g_dav1d{"dav1d", kDav1dApiMajor};
SplotCalls g_splot;
// Errors libavcodec has reported in this process (its log's error level)
// that no one decoder is known to have reported, and the last one's words,
// for the failure they end every decoder with.
std::atomic<unsigned> g_ffmpeg_errors{0};
std::mutex g_last_error_lock;
std::string g_last_error;

// One decoder's own errors: those its codec context (or a copy of it, which
// FFmpeg's frame threads decode with) reported, told apart by the context's
// opaque, which points here. The errors that only mark reference pictures
// ("mmco: ...") are counted apart, as a start at a recovery point gives them
// (error_reported). Read and written under g_last_error_lock.
struct StreamErrors {
    unsigned all = 0;
    unsigned not_marking = 0;  // other than "mmco: ..."
    // Of those, the ones that say a picture came before the stream's headers
    // and was dropped whole (lacks_headers), and the last of the others.
    unsigned before_headers = 0;
    std::string last;
    std::string last_other;
};
// The StreamErrors of the decoders alive, so that a context's opaque is read
// as one only while it is.
std::set<const void *> g_streams;
// The errors of the keyframe preview this thread is decoding (nvf_keyframe_luma):
// where those its demuxer and its probe's decoders report go, which name no
// decoder of ours. Never the process's (g_ffmpeg_errors): they would fail
// every decoder alive in it.
thread_local StreamErrors *t_preview_errors = nullptr;

bool marks_references(const char *text) { return strncmp(text, "mmco: ", 6) == 0; }
// A picture the decoder dropped whole as it has not had the stream's headers:
// H.264's picture parameter set, MPEG-2's sequence header (its size is 0x0).
bool lacks_headers(const char *text) {
    return strncmp(text, "non-existing PPS ", 17) == 0 || strcmp(text, "Invalid frame dimensions 0x0.") == 0;
}

void count_errors(void *ptr, int level, const char *format, va_list arguments) {
    if (level > AV_LOG_ERROR) return;
    char text[300];
    vsnprintf(text, sizeof text, format, arguments);
    size_t length = strlen(text);
    while (length > 0 && (text[length - 1] == '\n' || text[length - 1] == '\r')) text[--length] = '\0';
    const AVClass *kind = ptr != nullptr ? *static_cast<const AVClass *const *>(ptr) : nullptr;
    const bool codec = kind != nullptr && kind->class_name != nullptr && strcmp(kind->class_name, "AVCodecContext") == 0;
    const auto count = [&text](StreamErrors &errors) {
        errors.all++;
        if (!marks_references(text)) {
            errors.not_marking++;
            if (lacks_headers(text)) {
                errors.before_headers++;
            } else {
                errors.last_other = text;
            }
        }
        errors.last = text;
    };
    std::lock_guard<std::mutex> guard(g_last_error_lock);
    if (codec) {
        void *owner = static_cast<const AVCodecContext *>(ptr)->opaque;
        if (owner != nullptr && g_streams.count(owner) > 0) {
            count(*static_cast<StreamErrors *>(owner));
            return;
        }
    }
    if (t_preview_errors != nullptr) {
        count(*t_preview_errors);
        return;
    }
    g_last_error = text;
    g_ffmpeg_errors++;
}

bool g_av_ready = false, g_dav1d_ready = false, g_splot_ready = false;
std::string g_libraries_error = "the decoding libraries were not loaded";
// nvf_set_libraries has been called: the libraries are bound once for the
// process, as the app's software and VideoToolbox decoders, which share this
// library, each hand them over.
bool g_libraries_set = false;
int g_libraries_result = NVF_ERROR;
#ifdef __APPLE__
bool g_vt_ready = false;  // FFmpeg's hardware decoding functions are bound
#endif
// Why AV2 is not decoded where splot is not bundled: said to an AV2 video
// alone, as a library the app may ship without (the others always come).
std::string g_splot_missing;
std::mutex g_libraries_lock;

// `module` as the app loaded it (platform::DynamicLibrary's handle): an
// HMODULE on Windows, dlopen's elsewhere.
template <typename T>
bool bind(void *module, T &target, const char *name, std::string &missing) {
#ifdef _WIN32
    target = reinterpret_cast<T>(reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(module), name)));
#else
    target = reinterpret_cast<T>(dlsym(module, name));
#endif
    if (!target && missing.empty()) missing = name;
    return target != nullptr;
}

std::string av_error(int code) {
    char text[128] = {};
    if (g_av.av_strerror(code, text, sizeof text) < 0) snprintf(text, sizeof text, "error %d", code);
    return text;
}

// --------------------------------------------------------- planar pictures

// Copies the crop of a decoded planar 4:2:0 picture (8-bit, or 10-bit
// samples in the low bits of 16: yuv420p10le, as FFmpeg's decoders and
// dav1d give them) into `dst`, planes packed, as convert_frame does for
// the GPU decoders' NV12/P010: samples moved, never computed, but for 8-bit
// pictures widened to 10 (Params::widen), made as FFmpeg makes them: v << 2,
// the luma's top two bits repeated below when the video is full range.
void convert_planar(const Params &p, uint8_t *const plane[3], const ptrdiff_t pitch[3], uint8_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h, cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    const size_t cx = p.crop_x / 2, cy = p.crop_y / 2;
    if (p.bit_depth == 8 && p.widen) {
        uint16_t *wide = reinterpret_cast<uint16_t *>(dst);
        const bool repeat = p.widen == 2;
        for (size_t row = 0; row < h; row++) {
            const uint8_t *src = plane[0] + (p.crop_y + row) * pitch[0] + p.crop_x;
            uint16_t *o = wide + row * w;
            if (repeat) {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>((src[i] << 2) | (src[i] >> 6));
            } else {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
            }
        }
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint16_t *out = wide + w * h + (c - 1) * cw * ch;
            for (size_t row = 0; row < ch; row++) {
                const uint8_t *src = plane[c] + (cy + row) * pitch[c] + cx;
                uint16_t *o = out + row * cw;
                for (size_t i = 0; i < cw; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
            }
        }
        return;
    }
    if (p.bit_depth == 8) {
        for (size_t row = 0; row < h; row++) memcpy(dst + row * w, plane[0] + (p.crop_y + row) * pitch[0] + p.crop_x, w);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint8_t *out = dst + w * h + (c - 1) * cw * ch;
            for (size_t row = 0; row < ch; row++) memcpy(out + row * cw, plane[c] + (cy + row) * pitch[c] + cx, cw);
        }
        return;
    }
    // 10-bit: kept in the low bits (shift 6, yuv420p10le) or moved to the
    // top ones (shift 0, P016's layout, which Vship reads as 16-bit).
    const int up = p.shift ? 0 : 6;
    uint16_t *out = reinterpret_cast<uint16_t *>(dst);
    bool streamed = false;
    auto copy_plane = [&](const uint8_t *base, ptrdiff_t stride, size_t x, size_t y, size_t width, size_t height,
                          uint16_t *target) {
        for (size_t row = 0; row < height; row++) {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(base + (y + row) * stride) + x;
            uint16_t *o = target + row * width;
            if (up == 0) {
                memcpy(o, src, width * 2);
            } else {
                streamed |= shift_row(src, o, width, 0, up);
            }
        }
    };
    copy_plane(plane[0], pitch[0], p.crop_x, p.crop_y, w, h, out);
    if (!p.luma_only) {
        copy_plane(plane[1], pitch[1], cx, cy, cw, ch, out + w * h);
        copy_plane(plane[2], pitch[2], cx, cy, cw, ch, out + w * h + cw * ch);
    }
    if (streamed) stream_fence();
}

// convert_planar, scaled to the output size on the way, as scale_frame
// scales the GPU decoders' pictures.
void scale_planar(const Params &p, PlaneScaler &s, uint8_t *const plane[3], const ptrdiff_t pitch[3], uint8_t *dst) {
    const bool wide = p.bit_depth > 8, out_wide = wide_out(p);
    const size_t bps = wide ? 2 : 1, out_bps = out_wide ? 2 : 1;
    const int out_shift = wide && p.shift == 0 ? 6 : 0;
    const int ow = out_width(p), oh = out_height(p), ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const int cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * out_bps, *v = u + static_cast<size_t>(ocw) * och * out_bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(plane[0] + p.crop_y * pitch[0] + p.crop_x * bps, pitch[0], bps, wide, 0, plane_widen(p, false),
                   p.crop_w, p.crop_h, s.luma_h, s.luma_v, plane_rounding(p, oh, false), dst, ow, first, last,
                   out_shift, scratch);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            scale_rows(plane[c] + (p.crop_y / 2) * pitch[c] + (p.crop_x / 2) * bps, pitch[c], bps, wide, 0,
                       plane_widen(p, true), cw, ch, s.chroma_h, s.chroma_v, plane_rounding(p, oh, true),
                       c == 1 ? u : v, ocw, chroma_first, chroma_last, out_shift, scratch);
        }
    });
}

// A resolution test's first scaling (two_steps): the crop to via_w x via_h,
// 8-bit samples widened on the way where asked, 10-bit ones left in the low
// bits (shift 6), as FFmpeg's yuv420p or yuv420p10le picture between its two
// scale filters and nvdec_frames' d->via.
Params first_step(const Params &p) {
    Params step = p;
    step.out_w = p.via_w;
    step.out_h = p.via_h;
    step.via_w = step.via_h = 0;
    step.shift = p.bit_depth > 8 ? 6 : 0;
    return step;
}

// The second step's Params: the picture between the steps, whole, to the
// output (only its filters are made from these: prepare_scaler).
Params second_step(const Params &p) {
    Params step = p;
    step.crop_x = step.crop_y = 0;
    step.crop_w = p.via_w;
    step.crop_h = p.via_h;
    step.via_w = step.via_h = 0;
    return step;
}

// The second step: the picture between the steps (`via`, planes packed,
// samples in the low bits, 16-bit where wide_out) scaled to the output, as
// nvdec_frames' scale_picture's second step. Not widened again; the output's
// 10-bit samples aligned as p.shift asks.
void scale_via(const Params &p, PlaneScaler &s, const uint8_t *via, uint8_t *dst) {
    const bool wide = wide_out(p);
    const size_t bps = wide ? 2 : 1;
    const int out_shift = p.bit_depth > 8 && p.shift == 0 ? 6 : 0;
    const int vw = p.via_w, vh = p.via_h, vcw = (vw + 1) / 2, vch = (vh + 1) / 2;
    const int ow = out_width(p), oh = out_height(p), ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const uint8_t *via_u = via + static_cast<size_t>(vw) * vh * bps;
    const uint8_t *via_v = via_u + static_cast<size_t>(vcw) * vch * bps;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * bps, *v = u + static_cast<size_t>(ocw) * och * bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(via, vw * bps, bps, wide, 0, WIDEN_NONE, vw, vh, s.luma_h, s.luma_v, plane_rounding(p, oh, false),
                   dst, ow, first, last, out_shift, scratch);
        if (p.luma_only) return;
        const PlaneRounding rounding = plane_rounding(p, oh, true);
        scale_rows(via_u, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, u, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
        scale_rows(via_v, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, v, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
    });
}

// ----------------------------------------------------------------- decoder

// A decoded picture held for the caller: libavcodec's frame, dav1d's or splot's picture.
struct Slot {
    AVFrame *frame = nullptr;
    Dav1dPicture picture{};
    SplotPicture splot_picture{};
    bool held = false;
    // A scaled video's picture, scaled when it was decoded (scale_ahead); the
    // decoder's own picture was let go then.
    std::vector<uint8_t> scaled;
    bool picture_released = false;
};

Dav1dPicture &held_picture(Slot &slot, const Dav1d &) { return slot.picture; }

// Which library decodes a decoder's video: libavcodec in software or, on a
// Mac, with VideoToolbox (videotoolbox_frames.h); dav1d; splot.
enum class Engine { libavcodec, dav1d, splot, videotoolbox };

struct Decoder : FrameQueue {
    Params params{};
    Info info{};
    Engine engine = Engine::libavcodec;
    std::vector<unsigned char> extradata;  // AV1: the sequence header, before the first packet
    PlaneScaler scaler;                    // when the pictures are scaled (in two steps: the first step's)
    // A resolution test's two steps (two_steps): the first's Params (first_step), the second's filters, and the
    // picture between them (scale_via)
    Params step_one{};
    PlaneScaler via_scaler;
    std::vector<uint8_t> via;
    AVCodecContext *codec_context = nullptr;
#ifdef __APPLE__
    AVBufferRef *hw_device = nullptr;      // VideoToolbox's, for Engine::videotoolbox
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

bool scale_ahead(Decoder *d, Slot &slot);

// The decoded picture in `slot` given to nvf_pop; a scaled video's scaled
// first. False when decoding has stopped.
bool queue_picture(Decoder *d, int slot, long long pts) {
    if (is_scaled(d->params) && !scale_ahead(d, d->slots[slot])) return false;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->slots[slot].held = true;
    d->ready.push_back({slot, pts});
    d->info.decoded++;
    d->info.displayed++;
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
    case Engine::videotoolbox: g_av.av_frame_unref(slot.frame); break;
    }
    slot.picture_released = true;
}

void unhold(Decoder *d, Slot &slot) {
    release_picture(d, slot);
    slot.picture_released = false;
    slot.held = false;
}

// Whether libavcodec has reported an error since this decoder last looked,
// which makes the run again through FFmpeg: one of this stream's own, or one
// no decoder is known to have reported (it may be this stream's).
//
// Not the other video's (one process scores one pair): every error was
// counted for every decoder, so a start at an H.264 Blu-ray's recovery point
// failed both videos. Nor, before this stream's first picture, the errors
// that only mark reference pictures: a decoder started at a recovery point is
// told to drop pictures from before it, which it never had ("mmco: unref short
// failure", once a start on an interlaced Blu-ray), and the pictures from it
// on decode exactly (the recovery point says so: h264_opens_cleanly). A
// picture FFmpeg finds damaged still fails (AV_FRAME_FLAG_CORRUPT).
bool error_reported(Decoder *d) {
    std::string said;
    bool failed = false;
    {
        std::lock_guard<std::mutex> queue(d->mutex);
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        if (g_ffmpeg_errors.load() != d->errors_seen) {
            said = g_last_error;
            failed = true;
        } else if (d->own_errors.all != d->own_seen) {
            said = d->own_errors.last;
            failed = d->own_errors.not_marking > 0 || d->info.displayed > 0;
            d->own_seen = d->own_errors.all;
        }
    }
    if (!failed) return false;
    d->fail("the decoder found an error in the video" + (said.empty() ? std::string() : ": " + said));
    return true;
}

// A picture libavcodec has decoded (in d->frame), checked and queued for
// nvf_pop. False when decoding has stopped.
bool deliver_frame(Decoder *d) {
    AVFrame *f = d->frame;
    char text[200];
    if (error_reported(d)) {
        g_av.av_frame_unref(f);
        return false;
    }
    if (f->width != d->params.width || f->height != d->params.height) {
        snprintf(text, sizeof text, "a picture is %dx%d, not %dx%d", f->width, f->height, d->params.width,
                 d->params.height);
        g_av.av_frame_unref(f);
        d->fail(text);
        return false;
    }
    if (d->engine == Engine::videotoolbox) {
#ifdef __APPLE__
        // Not decoded by VideoToolbox (libavcodec turned to software), or
        // not as the video is scored: FFmpeg decodes it instead.
        const char *wrong = f->format != AV_PIX_FMT_VIDEOTOOLBOX || f->data[3] == nullptr
                                ? "VideoToolbox did not decode a picture"
                                : vt_picture_wrong(reinterpret_cast<CVPixelBufferRef>(f->data[3]), d->params, text);
        if (wrong != nullptr) {
            g_av.av_frame_unref(f);
            d->fail(wrong);
            return false;
        }
#endif
    } else {
        const bool format_ok = d->params.bit_depth > 8 ? f->format == AV_PIX_FMT_YUV420P10LE
                                                       : f->format == AV_PIX_FMT_YUV420P || f->format == AV_PIX_FMT_YUVJ420P;
        if (!format_ok) {
            g_av.av_frame_unref(f);
            d->fail("a picture is not 4:2:0 at the video's depth");
            return false;
        }
    }
    if (f->flags & AV_FRAME_FLAG_CORRUPT) {
        // FFmpeg would conceal the damage, perhaps not as this version does.
        g_av.av_frame_unref(f);
        d->fail("the decoder found an error in the video");
        return false;
    }
    const long long pts = f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp;
    if (pts == AV_NOPTS_VALUE) {
        g_av.av_frame_unref(f);
        d->fail("the decoder lost a picture's timestamp");
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        g_av.av_frame_unref(f);
        return false;
    }
    g_av.av_frame_move_ref(d->slots[slot].frame, f);
    return queue_picture(d, slot, pts);
}

// Takes every picture libavcodec has ready. False when decoding has stopped.
bool receive_frames(Decoder *d) {
    while (true) {
        if (d->stopped()) return false;
        int result = g_av.avcodec_receive_frame(d->codec_context, d->frame);
        if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return !error_reported(d);
        if (result < 0) {
            d->fail("the decoder failed: " + av_error(result));
            return false;
        }
        if (!deliver_frame(d)) return false;
    }
}

// Sends one packet to libavcodec (null: drains it), taking pictures out
// whenever it wants room. False when decoding has stopped.
bool send_packet(Decoder *d, const AVPacket *packet) {
    while (true) {
        if (d->stopped()) return false;
        int result = g_av.avcodec_send_packet(d->codec_context, packet);
        if (result == 0) return receive_frames(d);
        if (result == AVERROR(EAGAIN)) {
            if (!receive_frames(d)) return false;
            continue;
        }
        if (result == AVERROR_EOF && !packet) return receive_frames(d);
        d->fail("the decoder failed: " + av_error(result));
        return false;
    }
}

// What is wrong with a picture of `width` x `height`, `layout` and `depth`
// for this decoder's video; nullptr when nothing. `text` holds the words.
const char *picture_wrong(const Decoder *d, int width, int height, int layout, int depth, char (&text)[200]) {
    if (width != d->params.width || height != d->params.height) {
        snprintf(text, sizeof text, "a picture is %dx%d, not %dx%d", width, height, d->params.width,
                 d->params.height);
        return text;
    }
    if (layout != kDav1dI420 || depth != d->params.bit_depth) return "a picture is not 4:2:0 at the video's depth";
    return nullptr;
}

// A picture dav1d has decoded, checked and queued. False when decoding has stopped.
template <typename Api>
bool deliver_picture(Decoder *d, const Api &api, typename Api::Picture &picture) {
    char text[200];
    const char *wrong = picture_wrong(d, picture.p.w, picture.p.h, picture.p.layout, picture.p.bpc, text);
    const long long pts = picture.m.timestamp;
    if (wrong) {
        api.picture_unref(&picture);
        d->fail(wrong);
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        api.picture_unref(&picture);
        return false;
    }
    held_picture(d->slots[slot], api) = picture;  // the reference moves into the slot
    picture = typename Api::Picture{};
    return queue_picture(d, slot, pts);
}

// Asks dav1d for a picture: delivers it if it has one, and says if it had
// (`given`). False when decoding has stopped.
template <typename Api>
bool get_picture(Decoder *d, const Api &api, bool &given) {
    given = false;
    if (d->stopped()) return false;
    typename Api::Picture picture{};
    int result = api.get_picture(d->dav, &picture);
    if (result == kDav1dAgain) return true;  // more data wanted
    if (result < 0) {
        d->fail(std::string(api.name) + " failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_picture(d, api, picture);
}

// At the end: every picture dav1d holds. False when decoding has stopped.
template <typename Api>
bool drain_pictures(Decoder *d, const Api &api) {
    bool given = true;
    while (given) {
        if (!get_picture(d, api, given)) return false;
    }
    return true;
}

template <typename Api>
bool send_data(Decoder *d, const Api &api, typename Api::Data &data) {
    while (data.sz > 0) {
        if (d->stopped()) {
            api.data_unref(&data);
            return false;
        }
        int result = api.send_data(d->dav, &data);
        if (result < 0 && result != kDav1dAgain) {
            api.data_unref(&data);
            d->fail(std::string(api.name) + " failed decoding (error " + std::to_string(result) + ")");
            return false;
        }
        // Taken (data is empty), or the decoder wants its pictures taken first.
        // Only one is asked for: a second ask with no data sent between means
        // the video has ended to dav1d, which then waits for the pictures in
        // the making, so that its frame threads no longer work side by side.
        bool given = false;
        if (!get_picture(d, api, given)) {
            api.data_unref(&data);
            return false;
        }
    }
    return true;
}

// Starts dav1d as FFmpeg's libdav1d decoder starts it: the
// operating point's highest spatial layer only, film grain applied unless
// the video is scored without it; its own threads. False when it cannot.
template <typename Api>
bool open_dav(Decoder *d, const Api &api, bool apply_grain) {
    typename Api::Settings settings{};
    api.default_settings(&settings);
    settings.all_layers = 0;
    settings.n_threads = 0;
    settings.max_frame_delay = 0;
    settings.apply_grain = apply_grain ? 1 : 0;
    settings.logger_callback = nullptr;  // its messages would go to the scoring process's stderr
    return api.open(&d->dav, &settings) >= 0;
}

// One packet to dav1d (AV1's sequence header before the first, as the GPU
// decoders are given it). False when decoding has stopped.
template <typename Api>
bool push_dav(Decoder *d, const Api &api, const unsigned char *data, int size, long long pts) {
    typename Api::Data input{};
    const size_t extra = d->extradata.size();
    uint8_t *buffer = api.data_create(&input, extra + static_cast<size_t>(size));
    if (!buffer) {
        d->fail("out of memory");
        return false;
    }
    if (extra) memcpy(buffer, d->extradata.data(), extra);
    memcpy(buffer + extra, data, static_cast<size_t>(size));
    d->extradata.clear();
    input.m.timestamp = pts;
    return send_data(d, api, input);
}

// ------------------------------------------------------------------- splot

// splot's picture, checked, timed (av2/display_order.h) and queued; or why
// decoding stops. False when decoding has stopped.
bool deliver_splot_picture(Decoder *d, SplotPicture &picture) {
    char text[200];
    const char *wrong = picture_wrong(d, static_cast<int>(picture.width), static_cast<int>(picture.height),
                                      picture.layout, static_cast<int>(picture.bit_depth), text);
    const std::optional<long long> pts = wrong ? std::nullopt : d->display_order.shown();
    if (!wrong && !pts) wrong = "the decoder gave more pictures than packets";
    if (wrong) {
        g_splot.picture_unref(&picture);
        d->fail(wrong);
        return false;
    }
    const int slot = take_slot(d);
    if (slot < 0) {
        g_splot.picture_unref(&picture);
        return false;
    }
    d->slots[slot].splot_picture = picture;  // the reference moves into the slot
    picture = SplotPicture{};
    return queue_picture(d, slot, *pts);
}

// Takes splot's next picture, if it has one (`given`): at once where it wants
// data, else (its input full, or drained) once it has decoded one. False when
// decoding has stopped; at the end of a drained stream, true and not given.
bool take_splot_picture(Decoder *d, bool &given) {
    given = false;
    if (d->stopped()) return false;
    SplotPicture picture{};
    const int result = g_splot.get_picture(d->dav, &picture);
    if (result == kSplotAgain || result == kSplotEof) return true;
    if (result != kSplotOk) {
        d->fail("splot failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_splot_picture(d, picture);
}

// Starts splot: as many threads as the CPU has, the film grain added unless
// the video is scored without it (as cpp/core's splot_settings).
bool open_splot(Decoder *d, bool apply_grain) {
    SplotSettings settings{};
    g_splot.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frames_in_flight = 0;
    settings.skip_film_grain = apply_grain ? 0 : 1;
    return g_splot.open(&d->dav, &settings) == kSplotOk;
}

// One temporal unit to splot, which copies it: when it is full, the pictures
// it gives first. Then the pictures it has ready. False when decoding has
// stopped.
bool push_splot(Decoder *d, const unsigned char *data, int size, long long pts) {
    const SplotDataProps props{pts, 0, 0};
    bool given = false;
    while (true) {
        if (d->stopped()) return false;
        const int result = g_splot.send_data(d->dav, data, static_cast<size_t>(size), &props);
        if (result == kSplotOk) break;
        if (result != kSplotAgain) {
            d->fail("splot failed decoding (error " + std::to_string(result) + ")");
            return false;
        }
        if (!take_splot_picture(d, given)) return false;  // full: waits for a picture
    }
    d->display_order.fed(pts);
    do {
        if (!take_splot_picture(d, given)) return false;
    } while (given);
    return true;
}

// At the end: every picture splot holds, once it has decoded them. False when
// decoding has stopped.
bool finish_splot(Decoder *d) {
    g_splot.drain(d->dav);
    bool given = true;
    while (given) {
        if (!take_splot_picture(d, given)) return false;
    }
    return true;
}

// Binds splot's functions in `module`. True when all are there and it is the
// version mirrored; else says why in `problems`.
bool bind_splot(void *module, std::string &problems) {
    const char *missing = g_splot.bind([module](const char *name) {
#ifdef _WIN32
        return GetProcAddress(static_cast<HMODULE>(module), name);
#else
        return dlsym(module, name);
#endif
    });
    std::string text;
    if (missing) {
        text = std::string("splot has no ") + missing;
    } else if (strcmp(g_splot.version(), kSplotVersion) != 0) {
        text = "splot is not the version this decoder was made for";
    }
    if (!text.empty()) problems += (problems.empty() ? "" : "; ") + text;
    return text.empty();
}

// Binds dav1d's functions in `module`, by its prefix. True when
// all are there and its API is the one mirrored; else says why in `problems`.
template <typename Api>
bool bind_dav(void *module, Api &api, std::string &problems) {
    const std::string prefix = std::string(api.name) + "_";
    std::string missing;
    bool bound = bind(module, api.version_api, (prefix + "version_api").c_str(), missing)
                 && bind(module, api.default_settings, (prefix + "default_settings").c_str(), missing)
                 && bind(module, api.open, (prefix + "open").c_str(), missing)
                 && bind(module, api.send_data, (prefix + "send_data").c_str(), missing)
                 && bind(module, api.get_picture, (prefix + "get_picture").c_str(), missing)
                 && bind(module, api.close, (prefix + "close").c_str(), missing)
                 && bind(module, api.data_create, (prefix + "data_create").c_str(), missing)
                 && bind(module, api.data_unref, (prefix + "data_unref").c_str(), missing)
                 && bind(module, api.picture_unref, (prefix + "picture_unref").c_str(), missing);
    std::string text;
    if (!bound) {
        text = std::string(api.name) + " has no " + missing;
    } else if (api.version_api() >> 16 != api.api_major) {
        text = std::string(api.name) + " is not the version this decoder was made for";
    }
    if (!text.empty()) problems += (problems.empty() ? "" : "; ") + text;
    return text.empty();
}

void destroy(Decoder *d) {
    for (Slot &slot : d->slots) {
        if (slot.held) unhold(d, slot);
        if (slot.frame) g_av.av_frame_free(&slot.frame);
    }
    if (d->codec_context) g_av.avcodec_free_context(&d->codec_context);
#ifdef __APPLE__
    if (d->hw_device) g_av.av_buffer_unref(&d->hw_device);
#endif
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

// libavcodec's decoders by the codec numbers of gpu_frames.h.
const char *decoder_name(int codec) {
    switch (codec) {
    case CODEC_H264: return "h264";
    case CODEC_HEVC: return "hevc";
    case CODEC_VVC: return "vvc";
    case CODEC_VP9: return "vp9";
    case CODEC_MPEG2: return "mpeg2video";
    case CODEC_FFV1: return "ffv1";
    default: return nullptr;
    }
}

// libavcodec's decoders VideoToolbox decodes through on a Mac, by the codec
// numbers of gpu_frames.h (vt_codec_type's).
const char *videotoolbox_decoder_name(int codec) {
    switch (codec) {
    case CODEC_H264: return "h264";
    case CODEC_HEVC: return "hevc";
    case CODEC_VP9: return "vp9";
    case CODEC_AV1: return "av1";
    default: return nullptr;
    }
}

#ifdef __APPLE__

// libavcodec's get_format for VideoToolbox's decoding: its pictures, or none
// (the decoding fails, and FFmpeg decodes the video) where libavcodec offers
// only software ones.
AVPixelFormat pick_videotoolbox(AVCodecContext *, const AVPixelFormat *formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats) {
        if (*formats == AV_PIX_FMT_VIDEOTOOLBOX) return *formats;
    }
    return AV_PIX_FMT_NONE;
}
#endif

// Whether a video of `p` is decoded here by VideoToolbox, or why not: a
// codec this Mac's hardware decodes, at 8 or 10 bits, as it is scored. The
// film grain a stream describes is left out by VideoToolbox's H.264 and HEVC
// (libavcodec adds H.274 grain to software pictures only), which is how a
// video scored without its grain is decoded; one scored with it, or whose
// grain is not known (FFmpeg's software decoding would add it), is
// FFmpeg's, as is any AV1 video with grain (VideoToolbox may add AV1's).
bool decodes_with_videotoolbox(const Params &p, std::string &why) {
#ifdef __APPLE__
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_av_ready || !g_vt_ready) {
            why = !g_av_ready ? g_libraries_error : "FFmpeg's libraries have no hardware decoding";
            return false;
        }
    }
    if (!videotoolbox_decoder_name(p.codec) || !vt_hardware_decodes(p.codec)) {
        why = "this Mac's VideoToolbox does not decode this codec";
        return false;
    }
    if (!g_av.avcodec_find_decoder_by_name(videotoolbox_decoder_name(p.codec))) {
        why = "this FFmpeg build has no " + std::string(videotoolbox_decoder_name(p.codec)) + " decoder";
        return false;
    }
    if (p.film_grain_kinds != 0 && (p.film_grain != 0 || p.codec == CODEC_AV1)) {
        why = "VideoToolbox does not add film grain as the video is scored";
        return false;
    }
    return true;
#else
    (void)p;
    why = "VideoToolbox is a Mac's";
    return false;
#endif
}

// Whether `codec` is decoded here, or why not.
bool decodes(int codec, std::string &why) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (codec == CODEC_AV1 || codec == CODEC_AV2) {
        const bool ready = codec == CODEC_AV1 ? g_dav1d_ready : g_splot_ready;
        if (!ready) why = codec == CODEC_AV2 && !g_splot_missing.empty() ? g_splot_missing : g_libraries_error;
        return ready;
    }
    if (!g_av_ready) {
        why = g_libraries_error;
        return false;
    }
    const char *name = decoder_name(codec);
    if (!name || !g_av.avcodec_find_decoder_by_name(name)) {
        why = "no software decoder for this codec";
        return false;
    }
    return true;
}

// ------------------------------------------------- keyframe previews' luma

// What a black-bar keyframe preview needs beyond the decoders' functions
// (nvf_keyframe_luma): libavformat's, and a few more of libavutil's and
// libavcodec's. Bound apart (nvf_set_demuxer): without them, the app runs
// ffmpeg.exe for each preview, as it did before.
struct Demuxer {
    decltype(&::avformat_version) avformat_version;
    decltype(&::avformat_alloc_context) avformat_alloc_context;
    decltype(&::avformat_open_input) avformat_open_input;
    decltype(&::avformat_find_stream_info) avformat_find_stream_info;
    decltype(&::avformat_seek_file) avformat_seek_file;
    decltype(&::av_read_frame) av_read_frame;
    decltype(&::avformat_close_input) avformat_close_input;
    decltype(&::avcodec_find_decoder) avcodec_find_decoder;
    decltype(&::avcodec_parameters_to_context) avcodec_parameters_to_context;
    decltype(&::av_frame_apply_cropping) av_frame_apply_cropping;
    decltype(&::av_pix_fmt_desc_get) av_pix_fmt_desc_get;
    decltype(&::av_get_pix_fmt_name) av_get_pix_fmt_name;
    decltype(&::av_rescale_q) av_rescale_q;
};
Demuxer g_demux{};
bool g_demux_set = false, g_demux_ready = false;
std::string g_demux_error = "the demuxer was not loaded";

// nvf_keyframe_luma's callbacks: whether to stop (nonzero; libavformat's
// interrupt callback too), and where a picture's luma goes, given its size
// and pixel format's name (null: the format is left to ffmpeg.exe).
using StopCall = int (*)(void *);
using LumaTarget = unsigned char *(*)(void *, int width, int height, const char *pix_fmt);

// The codecs whose keyframes are decoded here, each by the app's decoder of
// it: FFmpeg's own for those whose previews were checked against
// ffmpeg.exe's; AV1 by dav1d where it is loaded, as ffmpeg.exe's libdav1d
// decodes it (this FFmpeg's own AV1 decoder only drives a GPU's); VVC by
// VVdeC (grain_decoding's decoder), as the app decodes every VVC video.
bool keyframe_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO ||
           (id == AV_CODEC_ID_AV1 && g_dav1d_ready) ||
           (id == AV_CODEC_ID_VVC && g_av.avcodec_find_decoder_by_name(grain_decoding(true, 0).decoder));
}

// Whether a codec's own-frame previews (nvf_frames_luma) are decoded here:
// FFmpeg's own decoders, which ffmpeg.exe uses too. AV1 (ffmpeg.exe's
// libdav1d) and VVC (VVdeC, fed by the app: crop_detect.cpp's
// app_decoder_previews) are not.
bool frames_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO;
}

// Whether the container crops the stream's pictures (Matroska's or MP4's
// cropping), which ffmpeg.exe does with a filter of its own.
bool container_crops(const AVCodecParameters *par) {
    for (int i = 0; i < par->nb_coded_side_data; i++) {
        if (par->coded_side_data[i].type == AV_PKT_DATA_FRAME_CROPPING) return true;
    }
    return false;
}

// The stream `-map 0:V:0` picks: the first video stream that is not a
// picture attached (a cover); -1 for none.
int first_video(const AVFormatContext *input) {
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC))
            return static_cast<int>(i);
    }
    return -1;
}

// The options ffmpeg.exe's `-thread_type slice -skip_frame nokey` give a
// stream's decoder while avformat_find_stream_info probes it, as its
// filter_codec_opts leaves them: an option goes to the streams of the types
// it is for (skip_frame: video; thread_type: video and audio; both: data,
// whose type no option names).
AVDictionary *probe_options(const AVStream *stream) {
    const AVMediaType type = stream->codecpar->codec_type;
    AVDictionary *options = nullptr;
    if (type != AVMEDIA_TYPE_SUBTITLE) g_av.av_dict_set(&options, "thread_type", "slice", 0);
    if (type != AVMEDIA_TYPE_SUBTITLE && type != AVMEDIA_TYPE_AUDIO) g_av.av_dict_set(&options, "skip_frame", "nokey", 0);
    return options;
}

// One keyframe preview's FFmpeg state, freed however it ends.
struct KeyframeDecode {
    AVFormatContext *input = nullptr;
    AVCodecContext *decoder = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    // The errors reported while the file is opened and probed: from the
    // file's start, not the keyframe's (an MPEG-TS cut mid-picture), and
    // ffmpeg.exe goes on after them.
    StreamErrors probe_errors;
    // Those from the keyframe's packet on, the decoder's (its context's
    // opaque) and the demuxer's: any that may tell of damage leaves the
    // preview to ffmpeg.exe, as damage is concealed differently by other
    // FFmpeg versions. Not those of the packets before it, which the decoder
    // skips, nor "mmco: ...", nor those of pictures dropped whole before the
    // stream's headers (lacks_headers), which every version drops alike: a
    // seek into an MPEG-TS or MPEG-PS lands between keyframes, or on one
    // whose headers came before it, as ffmpeg.exe's does.
    StreamErrors errors;
    bool at_keyframe = false;  // the first packet flagged as a keyframe has been sent
    bool vvdec = false;        // decoded by VVdeC (open_keyframe_decoder)
    // The keyframe's packet was decoded with no error reported: those
    // reported from here on are the packets' after it (decode_keyframe)
    bool past_keyframe = false;
    // An own-frame preview's pictures (decode_frames), held until all are
    // known to be ffmpeg.exe's
    std::vector<AVFrame *> kept;

    KeyframeDecode() { t_preview_errors = &probe_errors; }
    ~KeyframeDecode() {
        for (AVFrame *&picture : kept) g_av.av_frame_free(&picture);
        if (decoder) g_av.avcodec_free_context(&decoder);  // its threads joined: no log names `errors` after
        if (input) g_demux.avformat_close_input(&input);
        g_av.av_packet_free(&packet);
        g_av.av_frame_free(&frame);
        t_preview_errors = nullptr;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.erase(&errors);
    }
    KeyframeDecode(const KeyframeDecode &) = delete;
    KeyframeDecode &operator=(const KeyframeDecode &) = delete;

    // The errors from here on are the preview's own.
    void seeked() {
        t_preview_errors = &errors;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.insert(&errors);
    }
    // The errors so far forgotten: those of the packets before the keyframe's.
    void at_key_packet() {
        at_keyframe = true;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        errors = StreamErrors{};
    }
    // Why the preview is left to ffmpeg.exe, if an error says it should be.
    std::optional<std::string> failure() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        if (past_keyframe || errors.not_marking == errors.before_headers) return std::nullopt;
        return "FFmpeg reported an error: " + errors.last_other;
    }
    // Whether FFmpeg reported an error past_keyframe.
    bool errors_past_keyframe() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return past_keyframe && errors.not_marking != errors.before_headers;
    }
    // How many pictures were dropped for want of the stream's headers.
    unsigned dropped_before_headers() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return errors.before_headers;
    }
};

// How open_at probes a file's streams: with the decoder options of a
// keyframe preview's command (probe_options), or with none, as an own-frame
// preview's command (crop_detect.cpp's preview_command) leaves them. The
// probe sets the stream's video_delay, which the seek and the decoder use.
enum class Probe { keyframes, frames };

// Opens `path` and seeks it to `start_us` as ffmpeg.exe's `-ss` does
// (ffmpeg_demux.c's ifile_open; an accurate seek seeks the same way): its
// stream picked as `-map 0:V:0` picks it, the others discarded. The
// stream's index, or NVF_ERROR (why) or NVF_ABORTED.
int open_at(KeyframeDecode &k, const char *path, long long start_us, Probe probing, StopCall stop, void *context,
            std::string &why) {
    k.input = g_demux.avformat_alloc_context();
    if (!k.input) {
        why = "out of memory";
        return NVF_ERROR;
    }
    k.input->flags |= AVFMT_FLAG_NONBLOCK;
    k.input->interrupt_callback = {stop, context};
    AVDictionary *format_options = nullptr;
    g_av.av_dict_set(&format_options, "scan_all_pmts", "1", 0);
    int result = g_demux.avformat_open_input(&k.input, path, nullptr, &format_options);
    g_av.av_dict_free(&format_options);
    if (result < 0) {
        why = "the file could not be opened: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    // Probed with each stream's decoder options (a run that finds no
    // parameters goes on, as ffmpeg.exe goes on, if there are streams).
    std::vector<AVDictionary *> probe(k.input->nb_streams);
    if (probing == Probe::keyframes) {
        for (unsigned i = 0; i < k.input->nb_streams; i++) probe[i] = probe_options(k.input->streams[i]);
    }
    result = g_demux.avformat_find_stream_info(k.input, probe.data());
    for (AVDictionary *&options : probe) g_av.av_dict_free(&options);
    if (stop(context)) return NVF_ABORTED;
    if (result < 0 && k.input->nb_streams == 0) {
        why = "its streams could not be found: " + av_error(result);
        return NVF_ERROR;
    }
    const int index = first_video(k.input);
    if (index < 0) {
        why = "it has no video stream";
        return NVF_ERROR;
    }
    const AVCodecParameters *par = k.input->streams[index]->codecpar;
    if (probing == Probe::keyframes ? !keyframe_codec(par->codec_id) : !frames_codec(par->codec_id)) {
        why = std::string(probing == Probe::keyframes ? "its codec's keyframes are decoded by "
                                                      : "its codec's own frames are decoded by ") +
              ffmpeg_program;
        return NVF_ERROR;
    }
    if (container_crops(par)) {
        why = "its container crops its pictures";
        return NVF_ERROR;
    }
    // From the file's start time; a stream that holds pictures back has its
    // packets' decode times earlier than their pictures' times, so a demuxer
    // that seeks by decode time seeks a little earlier (ffmpeg.exe's
    // "dts_heuristic").
    long long target = start_us + (k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0);
    if (!(k.input->iformat->flags & AVFMT_SEEK_TO_PTS)) {
        for (unsigned i = 0; i < k.input->nb_streams; i++) {
            if (k.input->streams[i]->codecpar->video_delay) {
                target -= 3 * AV_TIME_BASE / 23;
                break;
            }
        }
    }
    result = g_demux.avformat_seek_file(k.input, -1, INT64_MIN, target, target, 0);
    if (result < 0) {
        // ffmpeg.exe would read on from where the probe left off
        why = "it could not be seeked: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    for (unsigned i = 0; i < k.input->nb_streams; i++) {
        k.input->streams[i]->discard = static_cast<int>(i) == index ? AVDISCARD_NONE : AVDISCARD_ALL;
    }
    for (unsigned p = 0; p < k.input->nb_programs; p++) {
        AVProgram *program = k.input->programs[p];
        program->discard = AVDISCARD_ALL;
        for (unsigned i = 0; i < program->nb_stream_indexes; i++) {
            if (static_cast<int>(program->stream_index[i]) == index) program->discard = AVDISCARD_DEFAULT;
        }
    }
    return index;
}

// The next packet of stream `index` into k.packet, the other streams'
// passed over, as ffmpeg.exe reads them. NVF_FRAME: one read; NVF_END: the
// file ended; NVF_ABORTED; NVF_ERROR (why).
int read_stream_packet(KeyframeDecode &k, int index, StopCall stop, void *context, std::string &why) {
    while (true) {
        if (stop(context)) return NVF_ABORTED;
        const int result = g_demux.av_read_frame(k.input, k.packet);
        if (result == AVERROR(EAGAIN)) {  // not from a file; ffmpeg.exe waits as long
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if (result == AVERROR_EOF) return NVF_END;
        if (result < 0) {
            why = "reading it failed: " + av_error(result);
            return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
        }
        if (k.packet->stream_index == index) return NVF_FRAME;
        g_av.av_packet_unref(k.packet);
    }
}

// The packet just read noted: the first flagged as a keyframe's starts the
// preview's errors (at_key_packet). False (why) where it is damaged and is
// that keyframe's or one after it.
bool note_key_packet(KeyframeDecode &k, std::string &why) {
    if (!k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_KEY)) k.at_key_packet();
    if (k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_CORRUPT)) {
        why = "a packet of it is damaged";
        return false;
    }
    return true;
}

// k's decoder of `codec` (null: FFmpeg has none) for `stream`, not yet
// opened: the stream's parameters given, its errors the preview's, its
// times in the stream's time base; k's packet and frame too.
bool new_decoder(KeyframeDecode &k, const AVCodec *codec, const AVStream *stream, std::string &why) {
    k.decoder = codec ? g_av.avcodec_alloc_context3(codec) : nullptr;
    k.packet = g_av.av_packet_alloc();
    k.frame = g_av.av_frame_alloc();
    if (!codec || !k.decoder || !k.packet || !k.frame) {
        why = codec ? "out of memory" : "FFmpeg has no decoder for it";
        return false;
    }
    const int result = g_demux.avcodec_parameters_to_context(k.decoder, stream->codecpar);
    if (result < 0) {
        why = "the decoder could not start: " + av_error(result);
        return false;
    }
    k.decoder->opaque = &k.errors;  // its errors are the preview's (count_errors)
    k.decoder->pkt_timebase = stream->time_base;
    return true;
}

// Opens new_decoder's decoder with `options`, which it frees.
bool open_decoder(KeyframeDecode &k, const AVCodec *codec, AVDictionary *options, std::string &why) {
    const int result = g_av.avcodec_open2(k.decoder, codec, &options);
    g_av.av_dict_free(&options);
    if (result < 0) why = "the decoder could not start: " + av_error(result);
    return result >= 0;
}

// The decoder of `stream` as ffmpeg.exe's `-thread_type slice -skip_frame
// nokey` opens it (ffmpeg_dec.c's dec_open): keyframes alone, on slice
// threads; its pictures' cropping applied by the caller.
bool open_keyframe_decoder(KeyframeDecode &k, const AVStream *stream, std::string &why) {
    // VVdeC's pictures without their grain, as the app's feed gave VVC's
    // previews before; it decodes every picture (no skip_frame), so only
    // its key frames are taken (decode_keyframe).
    const GrainDecoding vvc = grain_decoding(true, 0);
    k.vvdec = stream->codecpar->codec_id == AV_CODEC_ID_VVC;
    const AVCodec *codec = k.vvdec ? g_av.avcodec_find_decoder_by_name(vvc.decoder)
                                   : g_demux.avcodec_find_decoder(stream->codecpar->codec_id);
    if (!new_decoder(k, codec, stream, why)) return false;
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", "auto", 0);
    g_av.av_dict_set(&options, "thread_type", "slice", 0);
    g_av.av_dict_set(&options, "skip_frame", "nokey", 0);
    g_av.av_dict_set(&options, "apply_cropping", "0", 0);
    if (k.vvdec) {
        // Several previews decode at once (keyframe_preview_jobs, as many
        // as VVdeC's memory allows): two threads each (one took as much
        // memory and was slower), nothing parsed ahead of the keyframe.
        k.decoder->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
        g_av.av_dict_set(&options, "vvdec_threads", "2", 0);
        g_av.av_dict_set(&options, "parse_delay", "0", 0);
        g_av.av_dict_set(&options, "afgs1_threads", "0", 0);
    }
    return open_decoder(k, codec, options, why);
}

// The decoder of `stream` as ffmpeg.exe's own-frame preview command
// (preview_command, in software) opens it: every picture, on frame and
// slice threads, `threads` of them (any number gives the same pictures; the
// caller's share of the CPU); its pictures' cropping applied by the caller.
bool open_frames_decoder(KeyframeDecode &k, const AVStream *stream, int threads, std::string &why) {
    const AVCodec *codec = g_demux.avcodec_find_decoder(stream->codecpar->codec_id);
    if (!new_decoder(k, codec, stream, why)) return false;
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", std::to_string(std::max(1, threads)).c_str(), 0);
    g_av.av_dict_set(&options, "apply_cropping", "0", 0);
    return open_decoder(k, codec, options, why);
}

// The luma of a `width` x `height` picture in `pixel_format`, its first
// plane at `plane`, `pitch` bytes a row, written where `target` says, at 8
// bits: as it is, or its 9- to 16-bit samples shifted down, as ffmpeg.exe's
// `-vf extractplanes=y` gives it and Y4mLumaReader reads it. A format whose
// first plane is not the luma alone (RGB's gbrp: G) is left to ffmpeg.exe.
int write_plane_luma(AVPixelFormat pixel_format, const uint8_t *plane, ptrdiff_t pitch, int width, int height,
                     LumaTarget target, void *context, std::string &why) {
    const AVPixFmtDescriptor *format = g_demux.av_pix_fmt_desc_get(pixel_format);
    const char *name = g_demux.av_get_pix_fmt_name(pixel_format);
    const int depth = format ? format->comp[0].depth : 0;
    const uint64_t not_plain = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM;
    // The luma alone in the first plane, one sample to a byte or a word
    const bool plain = format && name && depth >= 8 && depth <= 16 && !(format->flags & not_plain)
                       && format->comp[0].plane == 0 && format->comp[0].offset == 0 && format->comp[0].shift == 0
                       && format->comp[0].step == (depth > 8 ? 2 : 1);
    unsigned char *luma = plain ? target(context, width, height, name) : nullptr;
    if (!luma) {
        why = std::string("its pictures' format (") + (name ? name : "unknown") + ") is left to " + ffmpeg_program;
        return NVF_ERROR;
    }
    const size_t row_samples = static_cast<size_t>(width);
    for (int row = 0; row < height; row++) {
        const uint8_t *src = plane + static_cast<ptrdiff_t>(row) * pitch;
        unsigned char *out = luma + row * row_samples;
        if (depth == 8) {
            memcpy(out, src, row_samples);
        } else {
            const int shift = depth - 8;
            for (size_t i = 0; i < row_samples; i++) {
                const unsigned value = src[2 * i] | (unsigned{src[2 * i + 1]} << 8);
                out[i] = static_cast<unsigned char>(value >> shift);
            }
        }
    }
    return NVF_FRAME;
}

// The luma of `frame` (decoded by libavcodec, not yet cropped) written as
// write_plane_luma writes it.
int write_luma(KeyframeDecode &k, AVFrame *frame, LumaTarget target, void *context, std::string &why) {
    // ffmpeg.exe crops by the stream's numbers to the sample (not aligned)
    if (g_demux.av_frame_apply_cropping(frame, AV_FRAME_CROP_UNALIGNED) < 0) {
        why = "its picture could not be cropped";
        return NVF_ERROR;
    }
    if (const std::optional<std::string> failed = k.failure()) {
        why = *failed;
        return NVF_ERROR;
    }
    if (frame->flags & AV_FRAME_FLAG_CORRUPT) {
        why = "FFmpeg found its picture damaged";
        return NVF_ERROR;
    }
    return write_plane_luma(static_cast<AVPixelFormat>(frame->format), frame->data[0], frame->linesize[0],
                            frame->width, frame->height, target, context, why);
}

// ------------------------------------------------- AV1's keyframes, by dav1d

// The format FFmpeg's libdav1d decoder gives a picture of dav1d's
// (libdav1d.c): by its layout and depth, and RGB (gbrp) for 4:4:4 with the
// identity matrix; none for any other.
AVPixelFormat dav1d_pixel_format(const Dav1dPicture &picture) {
    static const AVPixelFormat yuv[4][3] = {
        {AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10, AV_PIX_FMT_GRAY12},           // I400
        {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV420P12},  // I420
        {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV422P12},  // I422
        {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P12},  // I444
    };
    static const AVPixelFormat rgb[3] = {AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP12};
    const int layout = picture.p.layout;
    const int bpc = picture.p.bpc;
    if (layout < kDav1dI400 || layout > kDav1dI444 || (bpc != 8 && bpc != 10 && bpc != 12)) return AV_PIX_FMT_NONE;
    const int depth = (bpc - 8) / 2;
    const auto *sequence = static_cast<const Dav1dSequenceHeaderStart *>(picture.seq_hdr);
    if (layout == kDav1dI444 && sequence && sequence->mtrx == kDav1dMatrixIdentity) return rgb[depth];
    return yuv[layout][depth];
}

// Whether an AV1 packet (a temporal unit of OBUs, each with its size, as
// Matroska and MP4 carry them) holds a sequence header.
bool has_sequence_header(const uint8_t *data, int size) {
    constexpr int sequence_header = 1;  // obu_type
    int at = 0;
    while (at < size) {
        const uint8_t header = data[at++];
        const int type = (header >> 3) & 15;
        if (type == sequence_header) return true;
        if (header & 4) at++;              // obu_extension_flag
        if (!(header & 2)) return false;   // obu_has_size_field: no size, the rest is this OBU
        unsigned long long length = 0;     // leb128
        for (int shift = 0; at < size && shift < 56; shift += 7) {
            const uint8_t byte = data[at++];
            length |= static_cast<unsigned long long>(byte & 127) << shift;
            if (!(byte & 128)) break;
        }
        if (length > static_cast<unsigned long long>(size - at)) return false;
        at += static_cast<int>(length);
    }
    return false;
}

// A dav1d decoder for one preview, and the picture it gave.
struct Dav1dKeyframe {
    void *dav = nullptr;
    Dav1dPicture picture{};
    Dav1dKeyframe() = default;
    ~Dav1dKeyframe() {
        g_dav1d.picture_unref(&picture);
        if (dav) g_dav1d.close(&dav);
    }
    Dav1dKeyframe(const Dav1dKeyframe &) = delete;
    Dav1dKeyframe &operator=(const Dav1dKeyframe &) = delete;
};

// Starts dav1d as FFmpeg's libdav1d starts it for `-skip_frame nokey`
// (libdav1d.c's libdav1d_init): key frames alone, film grain applied (no
// export of it), the operating point's highest layer, its own threads,
// FFmpeg's picture size limit. One frame in flight, where FFmpeg lets dav1d
// choose: that changes when the picture comes out, not the picture.
bool open_dav1d_keyframes(Dav1dKeyframe &d) {
    Dav1dSettings settings{};
    g_dav1d.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frame_delay = 1;
    settings.apply_grain = 1;
    settings.all_layers = 0;
    settings.frame_size_limit = INT_MAX;  // AVCodecContext's max_pixels
    settings.strict_std_compliance = 0;
    settings.decode_frame_type = kDav1dDecodeKeyFrames;
    settings.logger_callback = nullptr;
    return g_dav1d.open(&d.dav, &settings) >= 0;
}

// An AV1 stream's keyframe preview (decode_keyframe's): its packets read on
// from where the seek landed, and given to dav1d, which decodes the key
// frames alone, as ffmpeg.exe's libdav1d does; the first picture it gives.
// Where the first packet is not a key frame's with its sequence header, or
// dav1d fails, the preview is left to ffmpeg.exe.
int decode_av1_keyframe(KeyframeDecode &k, int index, StopCall stop, LumaTarget target, void *context,
                        std::string &why) {
    Dav1dKeyframe d;
    if (!open_dav1d_keyframes(d)) {
        why = "dav1d could not start";
        return NVF_ERROR;
    }
    k.packet = g_av.av_packet_alloc();
    if (!k.packet) {
        why = "out of memory";
        return NVF_ERROR;
    }
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        int result = 0;
        if (!end) {
            // The first packet (none noted yet) must be a key frame's with its sequence header
            if (!k.at_keyframe &&
                (!(k.packet->flags & AV_PKT_FLAG_KEY) || !has_sequence_header(k.packet->data, k.packet->size))) {
                why = "the seek did not land on a key frame with its sequence header";
                return NVF_ERROR;
            }
            if (!note_key_packet(k, why)) return NVF_ERROR;
            Dav1dData data{};
            uint8_t *buffer = g_dav1d.data_create(&data, static_cast<size_t>(k.packet->size));
            if (!buffer) {
                g_av.av_packet_unref(k.packet);
                why = "out of memory";
                return NVF_ERROR;
            }
            memcpy(buffer, k.packet->data, static_cast<size_t>(k.packet->size));
            g_av.av_packet_unref(k.packet);
            // All of the packet to dav1d, its pictures taken as it wants them taken
            while (data.sz > 0) {
                result = g_dav1d.send_data(d.dav, &data);
                if (result < 0 && result != kDav1dAgain) break;
                const int picture = g_dav1d.get_picture(d.dav, &d.picture);
                if (picture == 0 || (picture < 0 && picture != kDav1dAgain)) {
                    result = picture;
                    break;
                }
                if (stop(context)) {
                    g_dav1d.data_unref(&data);
                    return NVF_ABORTED;
                }
            }
            g_dav1d.data_unref(&data);
        } else {
            result = g_dav1d.get_picture(d.dav, &d.picture);  // one frame in flight: all of them
        }
        if (result == 0 && d.picture.data[0]) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            return write_plane_luma(dav1d_pixel_format(d.picture), static_cast<const uint8_t *>(d.picture.data[0]),
                                    d.picture.stride[0], d.picture.p.w, d.picture.p.h, target, context, why);
        }
        if (result < 0 && result != kDav1dAgain) {
            why = "dav1d failed decoding (error " + std::to_string(result) + ")";
            return NVF_ERROR;
        }
        if (end) return NVF_END;
    }
}

// nvf_keyframe_luma's work: the first picture the decoder gives from where
// the seek landed, as `-frames:v 1` takes it; NVF_END when the file ends
// with none.
int decode_keyframe(KeyframeDecode &k, const char *path, long long start_us, StopCall stop, LumaTarget target,
                    void *context, std::string &why) {
    const int index = open_at(k, path, start_us, Probe::keyframes, stop, context, why);
    if (index < 0) return index;
    k.seeked();
    if (k.input->streams[index]->codecpar->codec_id == AV_CODEC_ID_AV1) {
        return decode_av1_keyframe(k, index, stop, target, context, why);
    }
    if (!open_keyframe_decoder(k, k.input->streams[index], why)) return NVF_ERROR;
    bool key_sent = false;  // the keyframe's packet has been given to the decoder
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        if (!end && !note_key_packet(k, why)) return NVF_ERROR;
        // A packet after the keyframe's, which was decoded with no error
        // reported: ffmpeg.exe counts what goes wrong from here (an HEVC
        // CRA's "Duplicate POC" once the pictures before it were skipped) and
        // reads on, and so does this decode: the same library given the same
        // packets puts out the same first picture (not always the keyframe:
        // a wrong POC can put a later one first). Not for VVdeC.
        if (key_sent && !k.past_keyframe && !k.vvdec && !k.failure()) k.past_keyframe = true;
        if (!end && k.at_keyframe) key_sent = true;
        // Every picture the decoder has is taken after each packet, so it
        // always takes the next one.
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
        if (result < 0 && result != AVERROR_EOF && result != AVERROR(EAGAIN) && k.past_keyframe) {
            continue;  // as ffmpeg.exe, which asks for no picture after a packet that failed
        }
        if (result < 0 && result != AVERROR_EOF) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            // This packet's picture dropped before the stream's headers:
            // ffmpeg.exe counts a decode error and reads on, as here
            if (!end && k.dropped_before_headers() > dropped) continue;
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
        result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        // Past the keyframe, a picture that failed is counted and the decoder
        // asked again, as ffmpeg.exe asks it (ffmpeg_dec.c's packet_decode),
        // at most 16 times: a decoder stuck on one error refuses below
        for (int retries = 0; retries < 16 && result < 0 && result != AVERROR(EAGAIN) && result != AVERROR_EOF &&
                              k.past_keyframe && !stop(context); ++retries) {
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        // VVdeC's leading pictures come out before their key frame: passed over
        while (result >= 0 && k.vvdec && !(k.frame->flags & AV_FRAME_FLAG_KEY)) {
            g_av.av_frame_unref(k.frame);
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        if (result >= 0) return write_luma(k, k.frame, target, context, why);
        if ((result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) && k.errors_past_keyframe()) {
            why = "a picture after its keyframe failed to decode, and none came out";  // another FFmpeg may differ
            return NVF_ERROR;
        }
        if (result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) {
            const std::optional<std::string> failed = k.failure();  // another FFmpeg may have given a picture
            if (failed) why = *failed;
            return failed ? NVF_ERROR : NVF_END;
        }
        if (result != AVERROR(EAGAIN)) {
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
    }
}

// ------------------------------------- an own-frame preview's pictures

// Whether an HEVC stream's pictures are all in one temporal sub-layer, as
// its sequence parameter sets (SPS) say: then a picture FFmpeg's
// AVDISCARD_NONREF skips (TRAIL_N, RASL_N and the others: a sub-layer
// non-reference picture, which only a picture of a higher sub-layer may
// refer to) is referred to by no picture at all, and skipping it changes no
// other picture. Read from the stream's extradata (hvcC, or Annex B) and
// from the packets given to read (in-band SPSs); no until an SPS is seen,
// and for good once any NAL unit says more layers or sub-layers.
class HevcOneSubLayer {
public:
    explicit HevcOneSubLayer(const AVCodecParameters *par) {
        const uint8_t *data = par->extradata;
        const size_t size = par->extradata_size > 0 ? static_cast<size_t>(par->extradata_size) : 0;
        if (size >= 23 && data[0] == 1) {  // hvcC (ISO/IEC 14496-15): packets' NAL units length-prefixed
            length_size_ = (data[21] & 3) + 1;
            read_hvcc(data, size);
        } else {
            read_annex_b(data, size);
        }
    }

    // A packet's NAL units
    void read(const uint8_t *data, int packet_size) {
        const size_t size = packet_size > 0 ? static_cast<size_t>(packet_size) : 0;
        if (length_size_ == 0) {
            read_annex_b(data, size);
            return;
        }
        size_t at = 0;
        while (size - at >= length_size_) {
            size_t length = 0;
            for (size_t i = 0; i < length_size_; i++) length = length << 8 | data[at++];
            if (length > size - at) return;
            nal(data + at, length);
            at += length;
        }
    }

    bool yes() const { return seen_sps_ && one_; }

private:
    // hvcC's arrays of NAL units after its 23-byte header, each unit's
    // length in 2 bytes
    void read_hvcc(const uint8_t *data, size_t size) {
        size_t at = 23;
        for (int array = 0; array < data[22]; array++) {
            if (size - at < 3) return;
            const size_t units = static_cast<size_t>(data[at + 1] << 8 | data[at + 2]);
            at += 3;
            for (size_t unit = 0; unit < units; unit++) {
                if (size - at < 2) return;
                const size_t length = static_cast<size_t>(data[at] << 8 | data[at + 1]);
                at += 2;
                if (length > size - at) return;
                nal(data + at, length);
                at += length;
            }
        }
    }

    // NAL units each after a 00 00 01 start code, up to the next one (a
    // 4-byte start code's first 00 ends the unit before: only the first
    // bytes of a unit are read)
    void read_annex_b(const uint8_t *data, size_t size) {
        size_t begin = 0;
        bool in_unit = false;
        for (size_t i = 0; i + 2 < size; i++) {
            if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
                if (in_unit) nal(data + begin, i - begin);
                begin = i + 3;
                in_unit = true;
                i += 2;
            }
        }
        if (in_unit && begin < size) nal(data + begin, size - begin);
    }

    // One NAL unit, its 2-byte header first (forbidden bit, nal_unit_type 6
    // bits, nuh_layer_id 6, nuh_temporal_id_plus1 3); an SPS's first byte
    // after it holds sps_video_parameter_set_id (4 bits), then
    // sps_max_sub_layers_minus1 (3 bits). No emulation prevention byte can
    // come before that byte: the header's second byte is never 0.
    void nal(const uint8_t *unit, size_t size) {
        constexpr int sps = 33;
        if (size < 2) return;
        const int type = (unit[0] >> 1) & 63;
        const int layer = (unit[0] & 1) << 5 | unit[1] >> 3;
        const int temporal_id_plus1 = unit[1] & 7;
        if (layer != 0 || temporal_id_plus1 > 1) one_ = false;
        if (type != sps || size < 3) return;
        seen_sps_ = true;
        if ((unit[2] >> 1) & 7) one_ = false;
    }

    size_t length_size_ = 0;  // the bytes of a NAL unit's length in packets (hvcC); 0: Annex B start codes
    bool seen_sps_ = false;
    bool one_ = true;
};

// What ffmpeg.exe's filters are built for (ffmpeg_filter.c's
// ifilter_send_frame): a picture that differs from the first in any of it
// has them built again, which a detection takes as the video changing size
// (crop_detect.cpp's run_detection).
std::array<long long, 9> filters_built_for(const AVFrame *picture) {
    return {picture->width,
            picture->height,
            picture->format,
            picture->color_range,
            picture->colorspace,
            static_cast<long long>(picture->crop_top),
            static_cast<long long>(picture->crop_bottom),
            static_cast<long long>(picture->crop_left),
            static_cast<long long>(picture->crop_right)};
}

// decode_frames: pictures were skipped where that may change the pictures
// after them or their times; decode the preview again, skipping none.
constexpr int kDecodeInFull = -100;

// decode_frames' skipping: where it is asked for and the stream is HEVC of
// one sub-layer (HevcOneSubLayer), the pictures before the preview's time
// (`first`, in the stream's time base) that no picture refers to are not
// decoded, while every packet so far had a time.
class HevcSkipping {
public:
    HevcSkipping(bool skip, const AVCodecParameters *par, long long first)
        : may_skip_(skip && par->codec_id == AV_CODEC_ID_HEVC), one_sub_layer_(par), first_(first) {}

    // What the decoder does with the picture of `packet`, the packet just
    // read: AVDISCARD_NONREF skips it if no picture refers to it,
    // AVDISCARD_DEFAULT decodes it. Nothing where a picture was skipped and
    // this packet has no time: its picture's time would be guessed from
    // those before it (kDecodeInFull).
    std::optional<AVDiscard> discard_for(const AVPacket &packet) {
        if (packet.pts == AV_NOPTS_VALUE) {
            if (skipped_) return std::nullopt;
            timed_ = false;
        }
        if (may_skip_) one_sub_layer_.read(packet.data, packet.size);
        const bool skipping = may_skip_ && timed_ && one_sub_layer_.yes() && packet.pts < first_;
        skipped_ = skipped_ || skipping;
        return skipping ? AVDISCARD_NONREF : AVDISCARD_DEFAULT;
    }

    // Whether a picture may have been skipped.
    bool skipped() const { return skipped_; }

private:
    const bool may_skip_;
    HevcOneSubLayer one_sub_layer_;
    const long long first_;
    bool timed_ = true;     // every packet so far had a time
    bool skipped_ = false;  // a picture may have been skipped
};

// The picture just decoded checked against what ffmpeg.exe makes of it: 0
// where it is taken as it is; NVF_ERROR (why) where ffmpeg.exe builds its
// filters again (`filters`: what they were built for, from the first
// picture) or makes its time up; kDecodeInFull where its time may differ
// for a picture skipped before it.
int check_picture(const AVFrame *picture, std::optional<std::array<long long, 9>> &filters, bool skipped,
                  std::string &why) {
    const std::array<long long, 9> built_for = filters_built_for(picture);
    if (filters && *filters != built_for) {
        why = std::string("its pictures change size or format (") + ffmpeg_program + " builds its filters again)";
        return NVF_ERROR;
    }
    filters = built_for;
    if (picture->best_effort_timestamp == AV_NOPTS_VALUE) {
        if (skipped) return kDecodeInFull;
        why = std::string("a picture of it has no time (") + ffmpeg_program + " makes one up)";
        return NVF_ERROR;
    }
    // The time FFmpeg picked from the packets' (guess_correct_pts) counts
    // the pictures before: fewer here
    if (skipped && picture->best_effort_timestamp != picture->pts) return kDecodeInFull;
    return 0;
}

// nvf_frames_luma's work: the first `count` pictures from `start_us` on,
// kept in k.kept, as ffmpeg.exe's own-frame preview command takes them
// (an accurate -ss: decoded from the keyframe the seek lands on, those
// before the time trimmed). Where `skip` is set and the stream is HEVC of
// one sub-layer, the pictures before the time that no picture refers to are
// not decoded (HevcSkipping: about half the work of a 4K film's preview);
// where that may change what comes after (a packet or picture with no time
// once one was skipped; a time guessed from fewer pictures than
// ffmpeg.exe's: check_picture), kDecodeInFull. NVF_FRAME: `count` kept;
// NVF_END: the file ended first.
int decode_frames(KeyframeDecode &k, const char *path, long long start_us, int count, int threads, bool skip,
                  StopCall stop, void *context, std::string &why) {
    const int index = open_at(k, path, start_us, Probe::frames, stop, context, why);
    if (index < 0) return index;
    const AVStream *stream = k.input->streams[index];
    const int format_flags = k.input->iformat->flags;
    if (format_flags & AVFMT_NOTIMESTAMPS) {
        why = std::string("its container has no times (") + ffmpeg_program + " makes them up)";
        return NVF_ERROR;
    }
    k.seeked();
    if (!open_frames_decoder(k, stream, threads, why)) return NVF_ERROR;
    // ffmpeg.exe shifts the times back by the seek's and the file's start
    // (ffmpeg_demux.c's ts_offset, rounded to the nearest in the stream's
    // time base, half away from 0) and trims the pictures before 0: those
    // before `first`, unshifted
    const long long file_start = k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0;
    const long long first = g_demux.av_rescale_q(start_us + file_start, AV_TIME_BASE_Q, stream->time_base);
    HevcSkipping skipping(skip, stream->codecpar, first);
    // In MPEG-TS and MPEG-PS ffmpeg.exe moves the times after a jump
    // (ts_discontinuity_detect): left to it
    const bool jumps_matter = format_flags & AVFMT_TS_DISCONT;
    long long last_dts = AV_NOPTS_VALUE;
    std::optional<std::array<long long, 9>> filters;  // what ffmpeg.exe's filters are built for (check_picture)
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        if (!end) {
            if (!note_key_packet(k, why)) return NVF_ERROR;
            const long long dts = k.packet->dts;
            if (jumps_matter && dts != AV_NOPTS_VALUE) {
                if (last_dts != AV_NOPTS_VALUE &&
                    (dts < last_dts ||
                     g_demux.av_rescale_q(dts - last_dts, stream->time_base, AV_TIME_BASE_Q) > AV_TIME_BASE)) {
                    why = std::string("its times jump (") + ffmpeg_program + " moves the pictures after)";
                    return NVF_ERROR;
                }
                last_dts = dts;
            }
            const std::optional<AVDiscard> discard = skipping.discard_for(*k.packet);
            if (!discard) return kDecodeInFull;
            k.decoder->skip_frame = *discard;  // frame threads take it per packet
        }
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
        if (result < 0 && result != AVERROR_EOF) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            // This packet's picture dropped before the stream's headers:
            // ffmpeg.exe counts a decode error and reads on, as here
            if (!end && k.dropped_before_headers() > dropped) continue;
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
        // Every picture the decoder has, so that it takes the next packet
        while ((result = g_av.avcodec_receive_frame(k.decoder, k.frame)) >= 0) {
            if (const int wrong = check_picture(k.frame, filters, skipping.skipped(), why)) return wrong;
            if (k.frame->best_effort_timestamp < first) {
                g_av.av_frame_unref(k.frame);
                continue;
            }
            AVFrame *picture = g_av.av_frame_alloc();
            if (!picture) {
                why = "out of memory";
                return NVF_ERROR;
            }
            k.kept.push_back(picture);  // reserved: freed with k from here
            g_av.av_frame_move_ref(picture, k.frame);
            if (k.kept.size() == static_cast<size_t>(count)) return NVF_FRAME;
        }
        if (result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) {
            const std::optional<std::string> failed = k.failure();
            if (failed) why = *failed;
            return failed ? NVF_ERROR : NVF_END;
        }
        if (result != AVERROR(EAGAIN)) {
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
    }
}

}  // namespace

// --------------------------------------------------------------------- API

// What is wrong with the libraries nvf_set_libraries was given (empty: nothing).
NVF_API int nvf_libraries_error(char *out, int size) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    copy_text(out, size, g_libraries_error);
    return static_cast<int>(g_libraries_error.size());
}

// The libraries to decode with, loaded by the app (their module handles):
// its FFmpeg's libavutil and libavcodec, dav1d and splot (any may be null).
// 0 when all work; else what is wrong, in nvf_open's and nvf_supports'
// refusals. Bound by the first call only: the app's software and
// VideoToolbox decoders each hand over the same libraries, and a second
// binding would rewrite the functions while the other decodes.
NVF_API int nvf_set_libraries(void *avutil, void *avcodec, void *dav1d, void *splot) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (g_libraries_set) return g_libraries_result;
    g_libraries_set = true;
    std::string missing, problems;
    if (avutil && avcodec) {
        void *u = avutil, *c = avcodec;
        Ffmpeg &a = g_av;
        bool bound = bind(u, a.avutil_version, "avutil_version", missing)
                     && bind(u, a.av_frame_alloc, "av_frame_alloc", missing)
                     && bind(u, a.av_frame_free, "av_frame_free", missing)
                     && bind(u, a.av_frame_unref, "av_frame_unref", missing)
                     && bind(u, a.av_frame_move_ref, "av_frame_move_ref", missing)
                     && bind(u, a.av_dict_set, "av_dict_set", missing) && bind(u, a.av_dict_free, "av_dict_free", missing)
                     && bind(u, a.av_strerror, "av_strerror", missing)
                     && bind(u, a.av_mallocz, "av_mallocz", missing)
                     && bind(u, a.av_log_set_callback, "av_log_set_callback", missing)
                     && bind(c, a.avcodec_version, "avcodec_version", missing)
                     && bind(c, a.avcodec_find_decoder_by_name, "avcodec_find_decoder_by_name", missing)
                     && bind(c, a.avcodec_alloc_context3, "avcodec_alloc_context3", missing)
                     && bind(c, a.avcodec_open2, "avcodec_open2", missing)
                     && bind(c, a.avcodec_free_context, "avcodec_free_context", missing)
                     && bind(c, a.avcodec_send_packet, "avcodec_send_packet", missing)
                     && bind(c, a.avcodec_receive_frame, "avcodec_receive_frame", missing)
                     && bind(c, a.av_packet_alloc, "av_packet_alloc", missing)
                     && bind(c, a.av_packet_free, "av_packet_free", missing)
                     && bind(c, a.av_new_packet, "av_new_packet", missing)
                     && bind(c, a.av_packet_unref, "av_packet_unref", missing);
        if (!bound) {
            problems = "FFmpeg's libraries have no " + missing;
        } else if (a.avutil_version() >> 16 != LIBAVUTIL_VERSION_MAJOR
                   || a.avcodec_version() >> 16 != LIBAVCODEC_VERSION_MAJOR) {
            problems = "FFmpeg's libraries are not the version this decoder was built for (libavutil "
                       + std::to_string(a.avutil_version() >> 16) + ", libavcodec "
                       + std::to_string(a.avcodec_version() >> 16) + ")";
        } else {
            g_av_ready = true;
            a.av_log_set_callback(count_errors);
#ifdef __APPLE__
            std::string vt_missing;
            g_vt_ready = bind(u, a.av_hwdevice_ctx_create, "av_hwdevice_ctx_create", vt_missing)
                         && bind(u, a.av_buffer_ref, "av_buffer_ref", vt_missing)
                         && bind(u, a.av_buffer_unref, "av_buffer_unref", vt_missing);
#endif
        }
    } else {
        problems = "FFmpeg's libraries are not bundled";
    }
    if (dav1d) {
        g_dav1d_ready = bind_dav(dav1d, g_dav1d, problems);
    } else {
        problems += (problems.empty() ? "" : "; ") + std::string("dav1d is not bundled");
    }
    g_splot_missing = splot ? "" : "splot is not bundled";
    if (splot) g_splot_ready = bind_splot(splot, problems);
    g_libraries_error = problems.empty() ? "" : problems;
    g_libraries_result = problems.empty() ? 0 : NVF_ERROR;
    return g_libraries_result;
}

// What black-bar keyframe previews need beyond nvf_set_libraries' (their
// module handles, after it): FFmpeg's libavformat, and more of its
// libavutil's and libavcodec's functions. 0 when they work; else what is
// wrong (`error`), and nvf_keyframe_luma refuses every preview. Bound by
// the first call only.
NVF_API int nvf_set_demuxer(void *avutil, void *avcodec, void *avformat, char *error, int error_size) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (!g_demux_set) {
        g_demux_set = true;
        std::string missing;
        Demuxer &d = g_demux;
        const bool bound = g_av_ready && avutil && avcodec && avformat
                           && bind(avformat, d.avformat_version, "avformat_version", missing)
                           && bind(avformat, d.avformat_alloc_context, "avformat_alloc_context", missing)
                           && bind(avformat, d.avformat_open_input, "avformat_open_input", missing)
                           && bind(avformat, d.avformat_find_stream_info, "avformat_find_stream_info", missing)
                           && bind(avformat, d.avformat_seek_file, "avformat_seek_file", missing)
                           && bind(avformat, d.av_read_frame, "av_read_frame", missing)
                           && bind(avformat, d.avformat_close_input, "avformat_close_input", missing)
                           && bind(avcodec, d.avcodec_find_decoder, "avcodec_find_decoder", missing)
                           && bind(avcodec, d.avcodec_parameters_to_context, "avcodec_parameters_to_context", missing)
                           && bind(avutil, d.av_frame_apply_cropping, "av_frame_apply_cropping", missing)
                           && bind(avutil, d.av_pix_fmt_desc_get, "av_pix_fmt_desc_get", missing)
                           && bind(avutil, d.av_get_pix_fmt_name, "av_get_pix_fmt_name", missing)
                           && bind(avutil, d.av_rescale_q, "av_rescale_q", missing);
        if (!g_av_ready) {
            g_demux_error = g_libraries_error;
        } else if (!avformat) {
            g_demux_error = "FFmpeg's libavformat is not bundled";
        } else if (!bound) {
            g_demux_error = "FFmpeg's libraries have no " + missing;
        } else if (d.avformat_version() >> 16 != LIBAVFORMAT_VERSION_MAJOR) {
            g_demux_error = "FFmpeg's libavformat is not the version this decoder was built for (libavformat "
                            + std::to_string(d.avformat_version() >> 16) + ")";
        } else {
            g_demux_ready = true;
            g_demux_error.clear();
        }
    }
    copy_text(error, error_size, g_demux_error);
    return g_demux_ready ? 0 : NVF_ERROR;
}

// The luma of the picture ffmpeg.exe's `-thread_type slice -skip_frame nokey
// -noaccurate_seek -ss <start> -noautorotate -i <path> -map 0:V:0 -frames:v 1
// -vf extractplanes=y` gives (crop_detect.cpp's keyframe_preview_command),
// at 8 bits, decoded here instead of by a program of its own: the keyframe
// the seek lands on. `path` in UTF-8, `start_us` -ss's time in
// microseconds. `stop` is asked between steps and as libavformat waits
// (nonzero: stop, which it may also hold off while the run is paused);
// `target` gives where the luma goes. NVF_FRAME: written; NVF_END: the file
// ended with no keyframe; NVF_ABORTED: stopped; NVF_ERROR: left to ffmpeg.exe,
// why in `error` (a codec, format or container not decoded here, an error
// FFmpeg reported, libavformat not bundled).
NVF_API int nvf_keyframe_luma(const char *path, long long start_us, StopCall stop, LumaTarget target, void *context,
                              char *error, int error_size) {
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why;
    int result;
    {
        KeyframeDecode k;
        result = decode_keyframe(k, path, start_us, stop, target, context, why);
    }
    copy_text(error, error_size, why);
    return result;
}

// The lumas of the `count` pictures ffmpeg.exe's `-ss <start> -noautorotate
// -i <path> -map 0:V:0 -frames:v <count> -vf extractplanes=y -fps_mode
// passthrough` gives (crop_detect.cpp's preview_command in software: a
// black-bar preview's own frames, from the keyframe the seek lands on, those
// before the time trimmed), each at 8 bits where `target` says, in order,
// decoded here on `threads` threads instead (FFmpeg's own decoders: H.264,
// HEVC, VP9, MPEG-2). Written only once all are known to be ffmpeg.exe's.
// NVF_FRAME: `count` written; NVF_END: the file ended after fewer (perhaps
// none); NVF_ABORTED: stopped (`stop` as nvf_keyframe_luma's); NVF_ERROR:
// left to ffmpeg.exe, why in `error`.
NVF_API int nvf_frames_luma(const char *path, long long start_us, int count, int threads, StopCall stop,
                            LumaTarget target, void *context, char *error, int error_size) {
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why = count < 1 ? "no pictures asked for" : "";
    int result = count < 1 ? NVF_ERROR : kDecodeInFull;
    for (bool skip = true; result == kDecodeInFull; skip = false) {
        KeyframeDecode k;
        k.kept.reserve(static_cast<size_t>(count));
        result = decode_frames(k, path, start_us, count, threads, skip, stop, context, why);
        if (result == NVF_FRAME || result == NVF_END) {
            for (AVFrame *picture : k.kept) {
                const int written = write_luma(k, picture, target, context, why);
                if (written != NVF_FRAME) {
                    result = written;
                    break;
                }
            }
        }
    }
    copy_text(error, error_size, why);
    return result;
}

// ------------------------------- a video's packets, as ffprobe lists them

// One packet as `ffprobe -show_packets` gives it: its times in its
// stream's time base (AV_NOPTS_VALUE where it has none), its place in the
// file (-1 where unknown), its size, its flags (AV_PKT_FLAG_KEY, _DISCARD,
// _CORRUPT, ffprobe's K, D and C), its stream and that stream's time base,
// and how many pieces of side data it carries (ffprobe lists them).
// Mirrored by the app (vml::PacketFacts, gpu_frames.h).
struct PacketFacts {
    long long pts, dts, duration, pos;
    int size, flags, stream_index, time_base_num, time_base_den, side_data;
};
static_assert(sizeof(PacketFacts) == 56, "PacketFacts");
// Takes a batch of packets; nonzero: stop.
using PacketSink = int (*)(void *context, const PacketFacts *packets, int count);

// Which packets an ffprobe command lists, its options as nvf_list_packets
// takes them. Mirrored by the app (vml::PacketQuery, gpu_frames.h).
struct PacketQuery {
    int size;     // sizeof(PacketQuery), so that a library and app of other builds refuse each other
    int streams;  // packet_streams_*: no -select_streams, v:0 or V:0
    int analysed;           // 0: -probesize 32 -analyzeduration 0
    int export_film_grain;  // -export_side_data film_grain
    // -read_intervals' one interval, as ffprobe's parse_read_interval
    // keeps it: a start (microseconds), an end in microseconds or, with
    // end_is_packets, in packets, which with end_is_offset counts from the
    // first packet read
    int has_start, has_end, end_is_offset, end_is_packets;
    long long start, end;
};
static_assert(sizeof(PacketQuery) == 48, "PacketQuery");
constexpr int packet_streams_all = 0, packet_streams_first_video = 1, packet_streams_first_video_not_picture = 2;

// The video codecs FFmpeg here has both a parser and a decoder for: packets
// are cut and timed by them, so a codec without them here could be read
// otherwise than by the user's ffprobe.
bool packets_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VVC || id == AV_CODEC_ID_VP9 ||
           id == AV_CODEC_ID_AV1 || id == AV_CODEC_ID_MPEG2VIDEO;
}

// The other codecs whose packets a Matroska or MP4 file's every-stream
// listing may read here: those FFmpeg here has a parser for
// (scripts/build_ffmpeg_decoders.ps1), and those no FFmpeg has one for
// (libavcodec/parsers.c, 9.0.2). Any other is left to ffprobe.
bool listed_codec(AVCodecID id) {
    switch (id) {
    case AV_CODEC_ID_AAC: case AV_CODEC_ID_AAC_LATM: case AV_CODEC_ID_AC3: case AV_CODEC_ID_EAC3:
    case AV_CODEC_ID_DTS: case AV_CODEC_ID_MLP: case AV_CODEC_ID_TRUEHD: case AV_CODEC_ID_FLAC:
    case AV_CODEC_ID_OPUS: case AV_CODEC_ID_VORBIS: case AV_CODEC_ID_MP1: case AV_CODEC_ID_MP2:
    case AV_CODEC_ID_MP3:
    case AV_CODEC_ID_PCM_S16LE: case AV_CODEC_ID_PCM_S16BE: case AV_CODEC_ID_PCM_S24LE:
    case AV_CODEC_ID_PCM_S24BE: case AV_CODEC_ID_PCM_S32LE: case AV_CODEC_ID_PCM_S32BE:
    case AV_CODEC_ID_PCM_F32LE: case AV_CODEC_ID_PCM_F32BE: case AV_CODEC_ID_PCM_U8:
    case AV_CODEC_ID_SUBRIP: case AV_CODEC_ID_ASS: case AV_CODEC_ID_SSA: case AV_CODEC_ID_WEBVTT:
    case AV_CODEC_ID_MOV_TEXT: case AV_CODEC_ID_HDMV_PGS_SUBTITLE: case AV_CODEC_ID_BIN_DATA:
        return true;
    default:
        return packets_codec(id);
    }
}

// Whether FFmpeg here picks the demuxer the user's ffprobe picked: the one
// it named (`format_name`), or, where not known, one whose files say what
// they are in their first bytes (FFmpeg gives that its highest score).
bool same_demuxer(const char *name, const char *format_name) {
    if (*format_name != '\0') return strcmp(name, format_name) == 0;
    return strcmp(name, "matroska,webm") == 0 || strcmp(name, "mov,mp4,m4a,3gp,3g2,mj2") == 0 ||
           strcmp(name, "mpegts") == 0;
}

// The streams `query` lists, as ffprobe's -select_streams matches them
// once the streams are probed (none for a stream found later), or why the
// listing is left to ffprobe.
std::vector<char> listed_streams(const AVFormatContext *input, const PacketQuery &query, std::string &why) {
    std::vector<char> listed(input->nb_streams, 0);
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        const bool video = stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
        const bool picture = (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0;
        if (query.streams == packet_streams_all) {
            listed[i] = 1;
        } else if (video && (query.streams == packet_streams_first_video ||
                             (query.streams == packet_streams_first_video_not_picture && !picture))) {
            listed[i] = 1;
            break;  // `v:0` / `V:0`: the first
        }
    }
    // Matroska and MP4 files give every packet's times; others leave some to
    // the parsers and libavformat's guesses, which may be another FFmpeg's
    // than the user's ffprobe's: after a seek in MPEG-TS, FFmpeg 9.0.2 here
    // gave the first packet half the duration 9.0.1's ffprobe gave it.
    const bool every = query.streams == packet_streams_all;
    const bool indexed = strcmp(input->iformat->name, "matroska,webm") == 0 ||
                         strcmp(input->iformat->name, "mov,mp4,m4a,3gp,3g2,mj2") == 0;
    if ((every || query.has_start) && !indexed) {
        why = std::string(every ? "every stream's packets" : "packets from a seek") +
              " are read here only from Matroska and MP4, not " + input->iformat->name;
        return {};
    }
    bool any = false;
    for (unsigned i = 0; i < input->nb_streams; i++) {
        if (!listed[i]) continue;
        any = true;
        const AVStream *stream = input->streams[i];
        const AVCodecID id = stream->codecpar->codec_id;
        // Cover art's one packet, and a Matroska attachment's none (fonts), pass no parser
        const bool uncut = (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
                           stream->codecpar->codec_type == AVMEDIA_TYPE_ATTACHMENT;
        if (!(every ? uncut || listed_codec(id) : packets_codec(id))) {
            why = "FFmpeg here might cut the packets of stream " + std::to_string(i) +
                  " otherwise (FFmpeg's codec id " + std::to_string(static_cast<int>(id)) + ")";
            return {};
        }
    }
    if (!any) {
        why = "it has no video stream";
        return {};
    }
    return listed;
}

// Opens `path` for an ffprobe packet listing as fftools/ffprobe.c 9.0.2's
// open_input_file opens it: with scan_all_pmts, the streams probed with
// its codec option, the streams `query` does not list discarded (into
// `listed`). 0 where it is open; NVF_ERROR (why) where ffprobe would fail
// or where FFmpeg here might read the file otherwise than the user's
// ffprobe: another demuxer (same_demuxer), or a stream FFmpeg here has no
// parser for (listed_streams); NVF_ABORTED.
int open_for_listing(KeyframeDecode &k, const char *path, const char *format_name, const PacketQuery &query,
                     StopCall stop, void *context, std::vector<char> &listed, std::string &why) {
    k.input = g_demux.avformat_alloc_context();
    k.packet = g_av.av_packet_alloc();
    if (!k.input || !k.packet) {
        why = "out of memory";
        return NVF_ERROR;
    }
    k.input->interrupt_callback = {stop, context};
    AVDictionary *format_options = nullptr;
    g_av.av_dict_set(&format_options, "scan_all_pmts", "1", 0);
    if (!query.analysed) {
        // They cap the probe below; it still runs, as in ffprobe
        g_av.av_dict_set(&format_options, "probesize", "32", 0);
        g_av.av_dict_set(&format_options, "analyzeduration", "0", 0);
    }
    int result = g_demux.avformat_open_input(&k.input, path, nullptr, &format_options);
    g_av.av_dict_free(&format_options);
    if (result < 0) {
        why = "the file could not be opened: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    if (!same_demuxer(k.input->iformat->name, format_name)) {
        why = std::string("FFmpeg here reads it as ") + k.input->iformat->name + ", ffprobe as " +
              (*format_name ? format_name : "another format, perhaps");
        return NVF_ERROR;
    }
    std::vector<AVDictionary *> probe(k.input->nb_streams, nullptr);
    if (query.export_film_grain) {
        for (AVDictionary *&options : probe) g_av.av_dict_set(&options, "export_side_data", "film_grain", 0);
    }
    result = g_demux.avformat_find_stream_info(k.input, probe.data());
    for (AVDictionary *&options : probe) g_av.av_dict_free(&options);
    if (result < 0) {
        why = "its streams could not be probed: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    listed = listed_streams(k.input, query, why);
    if (listed.empty()) return NVF_ERROR;
    for (unsigned i = 0; i < k.input->nb_streams; i++) {
        if (!listed[i]) k.input->streams[i]->discard = AVDISCARD_ALL;
    }
    return 0;
}

// read_interval_packets' interval, its names kept: from the first listed
// packet with a time to the interval's end, a count of listed packets or a
// time (microseconds) that the listed packets' times reach, given or
// counted from the first.
struct IntervalWindow {
    const PacketQuery &query;
    int64_t cur_ts;  // the last listed packet's time with one, at first the file's start
    int64_t start = -INT64_MAX, end;
    bool has_start = false, has_end;
    long long frame_count = 0;

    IntervalWindow(const PacketQuery &q, int64_t file_start)
        : query(q), cur_ts(file_start), end(q.end), has_end(q.has_end && !q.end_is_offset) {}

    // Whether a listed packet, of a stream with `time_base`, is within the
    // interval (counted in); false: it is past the end, where the listing
    // stops.
    bool takes(const AVPacket &packet, AVRational time_base) {
        const int64_t pts = packet.pts != AV_NOPTS_VALUE ? packet.pts : packet.dts;
        if (pts != AV_NOPTS_VALUE) cur_ts = g_demux.av_rescale_q(pts, time_base, AV_TIME_BASE_Q);
        if (!has_start && cur_ts != AV_NOPTS_VALUE) {
            start = cur_ts;
            has_start = true;
        }
        if (has_start && !has_end && query.end_is_offset) {
            end = start + query.end;
            has_end = true;
        }
        if (query.end_is_offset && query.end_is_packets) {
            if (frame_count >= query.end) return false;
        } else if (has_end && cur_ts != AV_NOPTS_VALUE && cur_ts >= end) {
            return false;
        }
        frame_count++;
        return true;
    }
};

// The packets an ffprobe command lists (`-show_packets` with `query`'s
// options), read as fftools/ffprobe.c 9.0.2 reads them: opened as
// open_input_file opens the file (open_for_listing), then
// read_interval_packets: the seek to the interval's start (its stream
// picked among those kept), the packets to its end (IntervalWindow), or to
// the end of the file or the first read error, where ffprobe stops too,
// its packets so far listed. NVF_END when read, NVF_ABORTED, or NVF_ERROR
// (why) where ffprobe would fail (it is then asked, for its own error) or
// where FFmpeg here might read the file otherwise than the user's ffprobe
// (open_for_listing). `k` keeps the read's FFmpeg logs to itself, as a
// preview's.
int list_packets(KeyframeDecode &k, const char *path, const char *format_name, const PacketQuery &query,
                 StopCall stop, PacketSink sink, void *context, std::string &why) {
    std::vector<char> listed;
    int result = open_for_listing(k, path, format_name, query, stop, context, listed, why);
    if (result != 0) return result;
    IntervalWindow window(query, k.input->start_time);
    if (query.has_start) {
        result = g_demux.avformat_seek_file(k.input, -1, -INT64_MAX, query.start, INT64_MAX, 0);
        if (result < 0) {
            why = "it could not be sought: " + av_error(result);
            return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
        }
    }
    constexpr size_t batch_size = 4096;
    std::vector<PacketFacts> batch;
    batch.reserve(batch_size);
    const auto hand_over = [&] {
        const bool more = sink(context, batch.data(), static_cast<int>(batch.size())) == 0;
        batch.clear();
        return more;
    };
    while (true) {
        if (stop(context)) return NVF_ABORTED;
        result = g_demux.av_read_frame(k.input, k.packet);
        if (result < 0) {
            if (result == AVERROR_EXIT || stop(context)) return NVF_ABORTED;
            break;  // the end, or a read error
        }
        const AVPacket &packet = *k.packet;
        if (static_cast<size_t>(packet.stream_index) < listed.size() && listed[packet.stream_index]) {
            const AVRational time_base = k.input->streams[packet.stream_index]->time_base;
            if (!window.takes(packet, time_base)) break;
            batch.push_back({packet.pts, packet.dts, packet.duration, packet.pos, packet.size,
                             packet.flags & (AV_PKT_FLAG_KEY | AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT),
                             packet.stream_index, time_base.num, time_base.den, packet.side_data_elems});
        }
        g_av.av_packet_unref(k.packet);
        if (batch.size() == batch_size && !hand_over()) return NVF_ABORTED;
    }
    if (!batch.empty() && !hand_over()) return NVF_ABORTED;
    return NVF_END;
}

NVF_API int nvf_list_packets(const char *path, const char *format_name, const PacketQuery *query, StopCall stop,
                             PacketSink sink, void *context, char *error, int error_size) {
    if (query == nullptr || query->size != static_cast<int>(sizeof(PacketQuery))) {
        copy_text(error, error_size, "the app and the software decoder are of other builds");
        return NVF_ERROR;
    }
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why;
    int result;
    {
        KeyframeDecode k;
        result = list_packets(k, path, format_name, *query, stop, sink, context, why);
    }
    copy_text(error, error_size, why);
    return result;
}

namespace {

// Which library decodes a video of `params`: libavcodec, dav1d or splot in
// software, or libavcodec with VideoToolbox when asked.
Engine engine_for(const Params &params, bool videotoolbox) {
    return videotoolbox                ? Engine::videotoolbox
           : params.codec == CODEC_AV1 ? Engine::dav1d
           : params.codec == CODEC_AV2 ? Engine::splot
                                       : Engine::libavcodec;
}

// A decoder of `params` by `engine`, not yet started: its info as the
// parameters give it (the video's own size and depth, 4:2:0, progressive),
// AV1's sequence header kept for dav1d, all its slots free.
Decoder *allocate_decoder(const Params &params, Engine engine) {
    Decoder *d = new Decoder();
    d->params = params;
    d->engine = engine;
    if (engine == Engine::dav1d && params.extradata && params.extradata_size > 0)
        d->extradata.assign(params.extradata, params.extradata + params.extradata_size);
    d->params.extradata = nullptr;
    d->info.frame_bytes = static_cast<long long>(frame_bytes(d->params));
    d->info.coded_width = d->info.display_right = params.width;
    d->info.coded_height = d->info.display_bottom = params.height;
    d->info.bit_depth = params.bit_depth;
    d->info.chroma_format = 1;
    d->info.progressive = 1;
    d->info.decode_surfaces = params.pool;
    d->slots.resize(params.pool);
    for (int slot = 0; slot < params.pool; slot++) d->free_slots.push_back(slot);
    return d;
}

// A scaled video's filters, made once: in two steps, each step's, and the
// picture between them. False (why) where the downscale is too large for
// one step's filters.
bool prepare_scaling(Decoder *d, std::string &why) {
    if (!is_scaled(d->params)) return true;
    const bool two = two_steps(d->params);
    if (two) {
        d->step_one = first_step(d->params);
        d->via.resize(frame_bytes(d->step_one));
    }
    if (prepare_scaler(two ? d->step_one : d->params, d->scaler) &&
        (!two || prepare_scaler(second_step(d->params), d->via_scaler)))
        return true;
    why = "so large a downscale is left to FFmpeg, which makes it in two steps";
    return false;
}

// Starts dav1d (AV1) or splot (AV2), the film grain added unless the video
// is scored without it. False (why) where it cannot start.
bool open_dav_or_splot(Decoder *d, bool apply_grain, std::string &why) {
    const bool dav1d = d->engine == Engine::dav1d;
    if (dav1d ? open_dav(d, g_dav1d, apply_grain) : open_splot(d, apply_grain)) return true;
    why = std::string(dav1d ? "dav1d" : "splot") + " could not start";
    return false;
}

// libavcodec's context for `codec`, its errors the decoder's own, and the
// packet and frames it is fed and decodes into. False where any of them
// could not be allocated.
bool allocate_codec_and_frames(Decoder *d, const AVCodec *codec) {
    d->codec_context = g_av.avcodec_alloc_context3(codec);
    if (d->codec_context) {
        // Its errors told from the other video's (count_errors): its frame
        // threads' copies of the context keep the opaque.
        d->codec_context->opaque = &d->own_errors;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.insert(&d->own_errors);
    }
    d->packet = g_av.av_packet_alloc();
    d->frame = g_av.av_frame_alloc();
    for (Slot &slot : d->slots) slot.frame = g_av.av_frame_alloc();
    bool allocated = d->codec_context && d->packet && d->frame;
    for (Slot &slot : d->slots) allocated = allocated && slot.frame;
    return allocated;
}

// FFV1's size, which its frames do not carry, and its configuration (a
// version 3 stream's is not in its packets): the container's, as
// ffmpeg.exe gives its decoder. AV1's sequence header, from which
// libavcodec opens VideoToolbox (its av1C), as the container gives it to
// ffmpeg. Both from `given`, the caller's parameters (the decoder's own
// keep no extradata). Allocated as libavcodec frees it with the context,
// padded. False where that allocation failed.
bool give_container_config(Decoder *d, const Params &given) {
    const bool av1_videotoolbox = d->engine == Engine::videotoolbox && given.codec == CODEC_AV1;
    if (given.codec != CODEC_FFV1 && !av1_videotoolbox) return true;
    AVCodecContext *context = d->codec_context;
    if (given.codec == CODEC_FFV1) {
        context->width = given.width;
        context->height = given.height;
    }
    if (given.extradata && given.extradata_size > 0) {
        const size_t size = static_cast<size_t>(given.extradata_size);
        context->extradata = static_cast<uint8_t *>(g_av.av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE));
        if (!context->extradata) return false;
        memcpy(context->extradata, given.extradata, size);
        context->extradata_size = given.extradata_size;
    }
    return true;
}

#ifdef __APPLE__
// VideoToolbox's decoding, as `ffmpeg -hwaccel videotoolbox
// -hwaccel_output_format videotoolbox_vld` asks for it: the pictures stay
// VideoToolbox's (pick_videotoolbox), never turned to software.
// av_hwdevice_ctx_create's result: below 0 where VideoToolbox could not
// start.
int start_videotoolbox(Decoder *d) {
    const int made = g_av.av_hwdevice_ctx_create(&d->hw_device, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0);
    if (made < 0) return made;
    d->codec_context->hw_device_ctx = g_av.av_buffer_ref(d->hw_device);
    d->codec_context->get_format = pick_videotoolbox;
    return made;
}
#endif

// The options libavcodec's decoder `name` opens with. FFmpeg's own
// threading, as its decode in ffmpeg.exe has it; two frame threads for
// VideoToolbox. VideoToolbox's pictures are decoded by the hardware, one at
// a time, so more frame threads only hold them back: with "auto" (11 on an
// M1 Pro) a 4K HEVC video's first picture came out after 13-14 packets,
// 210 ms after a VMAF pass fed the first one; with two after 3-4, in
// 116 ms. Whole passes took as long with two as with "auto" (within 1%:
// VMAF on 1,200 pairs, SSIMULACRA2 on 600); with one, 1-3% longer, as each
// packet then waits for the hardware in the thread that feeds it.
AVDictionary *codec_options(const Decoder *d, const char *name) {
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", d->engine == Engine::videotoolbox ? "2" : "auto", 0);
    if (std::string(name) == "libvvdec") {
        // One picture parsed ahead per thread, not VVdeC's 1.5 (scoring_parse_delay).
        const std::string delay = std::to_string(scoring_parse_delay(std::thread::hardware_concurrency()));
        g_av.av_dict_set(&options, "parse_delay", delay.c_str(), 0);
    }
    return options;
}

// Starts libavcodec's decoder of the video, in software or with
// VideoToolbox, as `grain` says for its film grain; `given`: the caller's
// parameters. False (why) where it cannot start.
bool open_libavcodec(Decoder *d, const Params &given, const GrainDecoding &grain, std::string &why) {
    d->errors_seen = g_ffmpeg_errors.load();
    const char *name = d->engine == Engine::videotoolbox ? videotoolbox_decoder_name(given.codec)
                       : grain.decoder != nullptr          ? grain.decoder
                                                           : decoder_name(given.codec);
    const AVCodec *codec = g_av.avcodec_find_decoder_by_name(name);
    if (!codec) {
        why = std::string("this FFmpeg build has no ") + name + " decoder (scripts/build_ffmpeg_decoders.ps1)";
        return false;
    }
    bool allocated = allocate_codec_and_frames(d, codec) && give_container_config(d, given);
    // A video scored without its film grain: its parameters given as the
    // frames' side data, not added (H.274's, AFGS1, and VVdeC's).
    if (allocated && grain.export_grain) {
        d->codec_context->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
    }
#ifdef __APPLE__
    if (allocated && d->engine == Engine::videotoolbox) {
        const int made = start_videotoolbox(d);
        if (made < 0) {
            why = "VideoToolbox could not start: " + av_error(made);
            return false;
        }
        allocated = d->codec_context->hw_device_ctx != nullptr;
    }
#endif
    AVDictionary *options = codec_options(d, name);
    const int result = allocated ? g_av.avcodec_open2(d->codec_context, codec, &options) : -1;
    g_av.av_dict_free(&options);
    if (result < 0) {
        why = allocated ? "the decoder could not start: " + av_error(result) : std::string("out of memory");
        return false;
    }
    return true;
}

}  // namespace

// nvf_open's and, on a Mac, nvf_open_videotoolbox's: the decoder of a
// video, by libavcodec, dav1d or splot in software, or by libavcodec with
// VideoToolbox.
static void *open_decoder(const Params *params, char *error, int error_size, bool videotoolbox) {
    std::string why;
    if (!params_valid(*params, true) || !(videotoolbox ? decodes_with_videotoolbox(*params, why) : decodes(params->codec, why))) {
        copy_text(error, error_size, why.empty() ? "invalid decoder parameters" : why);
        return nullptr;
    }
    Decoder *d = allocate_decoder(*params, engine_for(*params, videotoolbox));
    const GrainDecoding grain = grain_decoding(params->codec == CODEC_VVC, params->film_grain);
    const bool dav_or_splot = d->engine == Engine::dav1d || d->engine == Engine::splot;
    const bool opened = prepare_scaling(d, why) && (dav_or_splot ? open_dav_or_splot(d, grain.apply_grain, why)
                                                                 : open_libavcodec(d, *params, grain, why));
    if (!opened) {
        copy_text(error, error_size, why);
        destroy(d);
        return nullptr;
    }
    return d;
}

NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    return open_decoder(params, error, error_size, false);
}

#ifdef __APPLE__
// The decoder of a video VideoToolbox decodes: the app's "apple" decoder
// (gpu_decoders.cpp), which shares this library with the software one.
NVF_API void *nvf_open_videotoolbox(const Params *params, char *error, int error_size) {
    return open_decoder(params, error, error_size, true);
}
#endif

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    if (size <= 0) {
        // libavcodec takes an empty packet for the end of the stream.
        d->fail("the video has an empty packet");
        return NVF_ERROR;
    }
    if (d->engine == Engine::dav1d) {
        push_dav(d, g_dav1d, data, size, pts);
    } else if (d->engine == Engine::splot) {
        push_splot(d, data, size, pts);
    } else {
        if (g_av.av_new_packet(d->packet, size) < 0) {
            d->fail("out of memory");
            return NVF_ERROR;
        }
        memcpy(d->packet->data, data, static_cast<size_t>(size));
        d->packet->pts = pts;
        d->packet->dts = AV_NOPTS_VALUE;
        send_packet(d, d->packet);
        g_av.av_packet_unref(d->packet);
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        if (d->engine == Engine::dav1d) {
            drain_pictures(d, g_dav1d);
        } else if (d->engine == Engine::splot) {
            finish_splot(d);
        } else {
            send_packet(d, nullptr);
        }
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ended = true;
    d->changed.notify_all();
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

namespace {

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

// The slot the caller holds, or null for one it does not.
Slot *held_slot(Decoder *d, int slot) {
    if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return nullptr;
    Slot &held = d->slots[slot];
    std::lock_guard<std::mutex> guard(d->mutex);
    return held.held ? &held : nullptr;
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
    slot.scaled.resize(static_cast<size_t>(d->info.frame_bytes));
    const bool two = two_steps(d->params);
    const Params &p = two ? d->step_one : d->params;
    uint8_t *out = two ? d->via.data() : slot.scaled.data();
    bool read = true;
    if (d->engine == Engine::videotoolbox) {
#ifdef __APPLE__
        // VideoToolbox's NV12 or P010 planes, read where they are (videotoolbox_frames.h).
        const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(slot.frame->data[3]));
        read = planes.ok();
        if (read) scale_frame(p, d->scaler, planes.y, planes.uv, planes.pitch, true, out);
#endif
    } else {
        uint8_t *planes[3];
        ptrdiff_t pitches[3];
        picture_planes(d, slot, planes, pitches);
        scale_planar(p, d->scaler, planes, pitches, out);
    }
    release_picture(d, slot);
    if (!read) d->fail("a picture of VideoToolbox's could not be read");
    if (read && two) scale_via(d->params, d->via_scaler, d->via.data(), slot.scaled.data());
    return read;
}

// The caller's picture in `slot`, as the decoder made it (picture_planes).
// False for a slot that is not held, a scaled video's (scale_ahead) or
// VideoToolbox's.
bool held_planes(Decoder *d, int slot, uint8_t *planes[3], ptrdiff_t pitches[3]) {
    Slot *held = held_slot(d, slot);
    if (!held || is_scaled(d->params) || d->engine == Engine::videotoolbox) return false;
    picture_planes(d, *held, planes, pitches);
    return true;
}

}  // namespace

#ifdef __APPLE__
// nvf_download's for an unscaled picture VideoToolbox made: its NV12 or P010
// planes read where they are (videotoolbox_frames.h), as Intel's are.
static int download_videotoolbox(Decoder *d, Slot &held, uint8_t *host) {
    const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(held.frame->data[3]));
    if (!planes.ok()) {
        d->fail("a picture of VideoToolbox's could not be read");
        return NVF_ERROR;
    }
    convert_frame(d->params, planes.y, planes.uv, planes.pitch, true, host);
    return 0;
}
#endif

// Copies the slot's picture, cropped (and scaled) and planes packed, into `host`.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    Slot *held = held_slot(d, slot);
    if (!held) return NVF_ERROR;
    uint8_t *out = static_cast<uint8_t *>(host);
    if (is_scaled(d->params)) {
        memcpy(out, held->scaled.data(), held->scaled.size());
        return 0;
    }
#ifdef __APPLE__
    if (d->engine == Engine::videotoolbox) return download_videotoolbox(d, *held, out);
#endif
    uint8_t *planes[3];
    ptrdiff_t pitches[3];
    picture_planes(d, *held, planes, pitches);
    convert_planar(d->params, planes, pitches, out);
    return 0;
}

// The crop of the slot's picture where the decoder holds it, for a caller
// that reads it there rather than download it: each plane's first sample and
// the bytes from one row to the next, valid until nvf_release. Only for a
// picture nvf_download would only copy (convert_planar's memcpy: neither
// scaled nor widened, 10-bit samples kept in the low bits); NVF_ERROR
// otherwise. The app's gpu_frames.cpp can_lend_planes has the same rule.
NVF_API int nvf_slot_planes(void *handle, int slot, const void **planes, long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Params &p = d->params;
    const bool copied_as_is = !is_scaled(p) && !p.widen && (p.bit_depth == 8 || p.shift != 0);
    uint8_t *base[3];
    ptrdiff_t pitch[3];
    if (!copied_as_is || !held_planes(d, slot, base, pitch)) return NVF_ERROR;
    const ptrdiff_t sample = p.bit_depth > 8 ? 2 : 1;
    for (int c = 0; c < 3; c++) {
        const ptrdiff_t x = c ? p.crop_x / 2 : p.crop_x, y = c ? p.crop_y / 2 : p.crop_y;
        planes[c] = base[c] + y * pitch[c] + x * sample;
        pitches[c] = pitch[c];
    }
    return 0;
}

NVF_API int nvf_copy_luma(void *, int, unsigned long long, long long) {
    return NVF_ERROR;  // pictures in system memory: there is no GPU copy to make
}

NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return;
    Slot &held = d->slots[slot];
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        if (!held.held) return;
    }
    unhold(d, held);  // the decoder's buffer goes back to its pool (thread-safe in both libraries)
    std::lock_guard<std::mutex> guard(d->mutex);
    d->free_slots.push_back(slot);
    d->changed.notify_all();
}

NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API void nvf_info(void *handle, Info *out) {
    Decoder *d = static_cast<Decoder *>(handle);
    std::lock_guard<std::mutex> guard(d->mutex);
    *out = d->info;
}

#ifdef __APPLE__
// Whether VideoToolbox decodes `codec` at `bit_depth` here: a codec this
// Mac's hardware decodes, 4:2:0 at 8 or 10 bits, at any size it takes (a size
// it does not is found when it decodes, and FFmpeg decodes the video).
NVF_API int nvf_supports_videotoolbox(int, int codec, int bit_depth, int width, int height, char *error,
                                      int error_size) {
    Params p{};
    p.codec = codec;
    std::string why;
    if (!decodes_with_videotoolbox(p, why)) {
        copy_text(error, error_size, why);
        return 0;
    }
    if ((bit_depth != 8 && bit_depth != 10) || width <= 0 || height <= 0) {
        copy_text(error, error_size, "VideoToolbox's decoding here takes 8- and 10-bit 4:2:0 video");
        return 0;
    }
    return 1;
}
#endif

// Whether `codec` at `bit_depth` is decoded here: 4:2:0 at 8 or 10 bits of
// a codec the libraries decode, at any size.
NVF_API int nvf_supports(int, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    std::string why;
    if (!decodes(codec, why)) {
        copy_text(error, error_size, why);
        return 0;
    }
    if ((bit_depth != 8 && bit_depth != 10) || width <= 0 || height <= 0) {
        copy_text(error, error_size, "the software decoder takes 8- and 10-bit 4:2:0 video");
        return 0;
    }
    return 1;
}

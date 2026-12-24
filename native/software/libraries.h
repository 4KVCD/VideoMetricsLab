// Dynamically bound FFmpeg, dav1d, and splot function tables and per-stream FFmpeg log error routing.
//
// Included by `software_frames.cpp` only (anonymous-namespace globals must have a single instance).

#pragma once

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include "av2/splot_api.h"
#include "dav1d/dav1d_api.h"
#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"

namespace {

// ------------------------------------------------------------- FFmpeg's

// Bound libavutil and libavcodec entry points from the app's bundled FFmpeg DLLs.
struct Ffmpeg {
    decltype(&::avutil_version) avutil_version;
    decltype(&::av_frame_alloc) av_frame_alloc;
    decltype(&::av_frame_free) av_frame_free;
    decltype(&::av_frame_unref) av_frame_unref;
    decltype(&::av_frame_move_ref) av_frame_move_ref;
    decltype(&::av_frame_ref) av_frame_ref;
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
    // Optional hwaccel entry points (VideoToolbox / Vulkan); absent in CPU-only builds.
    decltype(&::av_hwdevice_ctx_create) av_hwdevice_ctx_create;
    decltype(&::av_buffer_ref) av_buffer_ref;
    decltype(&::av_buffer_unref) av_buffer_unref;
};

// -------------------------------------------- dav1d's and splot's, as mirrored

// Dynamically bound dav1d entry points (`dav1d/dav1d_api.h`); splot uses `SplotCalls` (`av2/splot_api.h`).
template <typename SettingsT, typename DataT, typename PictureT>
struct DavApi {
    using Settings = SettingsT;
    using Data = DataT;
    using Picture = PictureT;
    const char *name;  // Symbol prefix ("dav1d") and name used in error messages.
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
// Unattributed process-wide FFmpeg `AV_LOG_ERROR` counter and last message (fails all active decoders).
std::atomic<unsigned> g_ffmpeg_errors{0};
std::mutex g_last_error_lock;
std::string g_last_error;
// FFmpeg Vulkan device/context error counter and last message (fails active Vulkan decoders only).
std::atomic<unsigned> g_vulkan_errors{0};
std::string g_last_vulkan_error;

// Per-decoder error counters routed via `AVCodecContext::opaque` (guarded by `g_last_error_lock`).
// Tracks "mmco: ..." reference-marking messages and pre-header frame drops separately.
struct StreamErrors {
    unsigned all = 0;
    unsigned not_marking = 0;  // Errors other than "mmco: ...".
    // Subset of `not_marking` caused by missing stream headers (`lacks_headers`), plus last other message.
    unsigned before_headers = 0;
    std::string last;
    std::string last_other;
};
// Live `StreamErrors*` pointers so `count_errors` only dereferences `opaque` for active decoders.
std::set<const void *> g_streams;
// Thread-local error sink for in-process preview/packet-listing calls so their errors don't fail scoring decoders.
thread_local StreamErrors *t_preview_errors = nullptr;

bool marks_references(const char *text) { return strncmp(text, "mmco: ", 6) == 0; }
// Returns true for FFmpeg errors indicating a frame was dropped before SPS/PPS or sequence headers arrived.
bool lacks_headers(const char *text) {
    return strncmp(text, "non-existing PPS ", 17) == 0 || strcmp(text, "Invalid frame dimensions 0x0.") == 0;
}

// Returns true if `ptr`/`kind` belongs to FFmpeg's Vulkan device, frames context, or `FFVulkanContext` ("vk").
bool of_vulkan_device(const void *ptr, const AVClass *kind) {
    if (kind == nullptr || kind->class_name == nullptr) return false;
    if (strcmp(kind->class_name, "vk") == 0) return true;
    const AVHWDeviceContext *device = nullptr;
    if (strcmp(kind->class_name, "AVHWDeviceContext") == 0) {
        device = static_cast<const AVHWDeviceContext *>(ptr);
    } else if (strcmp(kind->class_name, "AVHWFramesContext") == 0) {
        device = static_cast<const AVHWFramesContext *>(ptr)->device_ctx;
    }
    return device != nullptr && device->type == AV_HWDEVICE_TYPE_VULKAN;
}

// Returns true for a message of a container's reader, such as "Referenced QT chapter track not found". The app reads
// scored videos' packets in this process too (cpp/core/src/raw_packets.cpp) and checks each packet itself: what the
// container's reader says of the file is no decoding error.
bool of_container_reader(const AVClass *kind) {
    return kind != nullptr && kind->class_name != nullptr && strcmp(kind->class_name, "AVFormatContext") == 0;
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
    if (of_container_reader(kind)) return;
    if (of_vulkan_device(ptr, kind)) {
        g_last_vulkan_error = text;
        g_vulkan_errors++;
        return;
    }
    g_last_error = text;
    g_ffmpeg_errors++;
}

bool g_av_ready = false, g_dav1d_ready = false, g_splot_ready = false;
std::string g_libraries_error = "the decoding libraries were not loaded";
// Guards one-time library binding in `nvf_set_libraries` (shared by CPU and VideoToolbox/Vulkan callers).
bool g_libraries_set = false;
int g_libraries_result = NVF_ERROR;
bool g_hardware_ready = false;  // True if FFmpeg hwaccel functions were bound.
// Reason splot (optional AV2 decoder) is unavailable, reported only when opening an AV2 stream.
std::string g_splot_missing;
std::mutex g_libraries_lock;

// Resolves symbol `name` from a loaded module handle (`HMODULE` on Windows, `dlopen` handle elsewhere).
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

// Binds splot symbols from `module` and verifies version compatibility; appends any error to `problems`.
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

// Binds prefixed dav1d symbols from `module` and checks major API version; appends any error to `problems`.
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

// Additional libavformat/libavcodec/libavutil entry points bound by `nvf_set_demuxer` for in-process
// previews and packet listing (if unbound, the app falls back to spawning `ffmpeg`/`ffprobe`).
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
    decltype(&::avcodec_flush_buffers) avcodec_flush_buffers;
    decltype(&::av_frame_apply_cropping) av_frame_apply_cropping;
    decltype(&::av_pix_fmt_desc_get) av_pix_fmt_desc_get;
    decltype(&::av_get_pix_fmt_name) av_get_pix_fmt_name;
    decltype(&::av_rescale_q) av_rescale_q;
};
Demuxer g_demux{};
bool g_demux_set = false, g_demux_ready = false;
std::string g_demux_error = "the demuxer was not loaded";

}  // namespace

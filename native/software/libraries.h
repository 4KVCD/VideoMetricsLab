// The libraries software_frames decodes with, as the app loaded them: FFmpeg's,
// dav1d's and splot's functions, bound once for the process; why one of them
// cannot be used; and whose an error FFmpeg reports is (StreamErrors): one
// decoder's, the preview's this thread is decoding, or no one's known.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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

// libavutil's and libavcodec's functions, as the app's FFmpeg exports them.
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
    // The GPU's decoding through libavcodec (Engine::videotoolbox, Engine::vulkan),
    // bound apart: without them this library decodes in software only.
    decltype(&::av_hwdevice_ctx_create) av_hwdevice_ctx_create;
    decltype(&::av_buffer_ref) av_buffer_ref;
    decltype(&::av_buffer_unref) av_buffer_unref;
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
// The same of FFmpeg's Vulkan device, which the process's Vulkan decoders share: theirs alone.
std::atomic<unsigned> g_vulkan_errors{0};
std::string g_last_vulkan_error;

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

// Whether `ptr`, an object of FFmpeg's of class `kind`, is its Vulkan device, that device's pool of pictures, or what
// its Vulkan decoders run their shaders with (FFVulkanContext, "vk"), whose errors name no decoder.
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
// nvf_set_libraries has been called: the libraries are bound once for the
// process, as the app's software and VideoToolbox decoders, which share this
// library, each hand them over.
bool g_libraries_set = false;
int g_libraries_result = NVF_ERROR;
bool g_hardware_ready = false;  // FFmpeg's hardware decoding functions are bound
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

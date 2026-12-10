// The decoder libraries as the app calls them, and the decoding's log: what
// decoder_library.cpp, which loads and closes the libraries, shares with the
// files that decode with them. Private to vml_core: in a namespace of its own,
// so that no name here meets another file's own helper of the same name.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>

#include "vml/app_log.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/packet_listing.h"
#include "vml/platform/library.h"

namespace vml::frames_parts {

// What the decoder libraries answer (native/gpu_frames.h).
constexpr int nvf_frame = 1, nvf_end = 0, nvf_aborted = -2, nvf_timeout = 2;

// How long a decoder library may take to close a decoder. It normally takes
// milliseconds, but AMD's can fail to return: on a Radeon 780M, closing a
// decoder while Vulkan is in use in the same process can stop part-way.
constexpr std::chrono::seconds close_timeout(10);

// The decoding's log, one for all the files of gpu_frames (its name a constant: no state).
inline const app_log::Logger logger("vml.gpu_frames");

// The decoder libraries' Params and Info (native/gpu_frames.h), field for
// field.
struct NativeParams {
    int device;
    int codec;
    int bit_depth;
    int width;
    int height;
    int crop_x;
    int crop_y;
    int crop_w;
    int crop_h;
    int shift;
    int luma_only;
    int pool;
    const unsigned char* extradata;
    int extradata_size;
    int out_w;
    int out_h;
    int scaler;
    int widen;
    int cpu_scaling;
    int handover;
    int film_grain;
    int film_grain_kinds;
    int via_w;
    int via_h;
    int rounding;
};
// The layout above, and nvf_set_libraries with an AV2 decoder: a library
// that says another is refused (DecoderLibrary). (A software decoder built
// for dav2d, given splot, refuses AV2 videos: it finds no dav2d_ functions.)
constexpr int native_params_version = 6;

// A function of `library` that some builds of it lack: nullptr where it has
// none.
template <typename F>
F optional_function(const platform::DynamicLibrary& library, const char* name) {
    return reinterpret_cast<F>(library.find(name));
}

// A decoder library and the functions of it the app calls.
struct DecoderLibrary {
    // The Apple decoder is VideoToolbox's engine in the software decoder's
    // library (native/videotoolbox_frames.h), opened and asked by names of
    // its own; the rest of its calls are the library's.
    DecoderLibrary(const std::filesystem::path& path, std::string_view backend)
        : library(path),
          open(library.function<decltype(open)>(backend == apple_decoder ? "nvf_open_videotoolbox" : "nvf_open")),
          push(library.function<decltype(push)>("nvf_push")),
          finish(library.function<decltype(finish)>("nvf_finish")),
          pop(library.function<decltype(pop)>("nvf_pop")),
          download(library.function<decltype(download)>("nvf_download")),
          copy_luma(library.function<decltype(copy_luma)>("nvf_copy_luma")),
          release(library.function<decltype(release)>("nvf_release")),
          abort(library.function<decltype(abort)>("nvf_abort")),
          close(library.function<decltype(close)>("nvf_close")),
          error(library.function<decltype(error)>("nvf_error")),
          supports(library.function<decltype(supports)>(backend == apple_decoder ? "nvf_supports_videotoolbox"
                                                                                 : "nvf_supports")) {
        const bool amd = backend == amd_decoder || backend == media_foundation_decoder;
        if (backend == nvidia_decoder || amd) {  // pictures handed over with no CPU copy
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            download_planes = library.function<decltype(download_planes)>("nvf_download_planes");
            copy_planes = library.function<decltype(copy_planes)>("nvf_copy_planes");
            // NVIDIA's CUDA imports any export; AMD's Vulkan only one from its
            // own GPU and driver.
            if (amd) {
                import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            } else {
                import_memory = library.function<decltype(import_memory)>("nvf_import");
            }
        } else if (backend == vvdec_decoder) {
            // Copied on the GPU: the luma into Vulkan VMAF's memory, the whole picture into Vship's (pinned);
            // the planes into VMAF v1's, where the library has that (older builds of it do not: VMAF v1's
            // pictures then go through system memory).
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            copy_planes = optional_function<decltype(copy_planes)>(library, "nvf_copy_planes");
        }
        // AMD's: copies the engine waits for, rather than this thread; and a slot's
        // picture in place (Windows' decoder).
        timeline = optional_function<decltype(timeline)>(library, "nvf_timeline");
        copy_luma_async = optional_function<decltype(copy_luma_async)>(library, "nvf_copy_luma_async");
        copy_planes_async = optional_function<decltype(copy_planes_async)>(library, "nvf_copy_planes_async");
        slot_texture = optional_function<decltype(slot_texture)>(library, "nvf_slot_texture");
        supports_or_unknown = optional_function<decltype(supports_or_unknown)>(library, "nvf_supports_or_unknown");
        if (backend == software_decoder || backend == apple_decoder) {
            set_libraries = library.function<decltype(set_libraries)>("nvf_set_libraries");
            libraries_error = library.function<decltype(libraries_error)>("nvf_libraries_error");
            slot_planes = library.function<decltype(slot_planes)>("nvf_slot_planes");
            set_demuxer = optional_function<decltype(set_demuxer)>(library, "nvf_set_demuxer");
            keyframe_luma = optional_function<decltype(keyframe_luma)>(library, "nvf_keyframe_luma");
            frames_luma = optional_function<decltype(frames_luma)>(library, "nvf_frames_luma");
            list_packets = optional_function<decltype(list_packets)>(library, "nvf_list_packets");
        }
        if (backend == intel_decoder || amd) {
            scale_note = library.function<decltype(scale_note)>("nvf_scale_note");
        }
    }

    platform::DynamicLibrary library;
    void* (*open)(const NativeParams* params, char* error, int error_size);
    int (*push)(void* decoder, const unsigned char* data, int size, long long pts);
    int (*finish)(void* decoder);
    int (*pop)(void* decoder, int timeout_ms, int* slot, long long* pts);
    int (*download)(void* decoder, int slot, void* host);
    int (*copy_luma)(void* decoder, int slot, unsigned long long address, long long pitch);
    void (*release)(void* decoder, int slot);
    void (*abort)(void* decoder);
    void (*close)(void* decoder);
    int (*error)(void* decoder, char* out, int size);
    int (*supports)(int device, int codec, int bit_depth, int width, int height, char* error, int error_size);
    // NVIDIA's and AMD's, whose pictures can stay on the GPU: GPU memory
    // another API allocated, as memory copy_luma writes into (NVIDIA's
    // through CUDA, AMD's through a Vulkan device of its own, which must be
    // the exporter's GPU and driver); memory of this process page-locked for
    // its copies; a picture's planes copied each to its own place, in this
    // process's memory or in imported GPU memory.
    int (*import_memory)(void* decoder, void* handle, unsigned long long bytes, int dedicated,
                         unsigned long long* address, void** memory) = nullptr;
    int (*import_vulkan)(void* decoder, void* handle, unsigned long long bytes, unsigned memory_type,
                         const unsigned char* device_uuid, const unsigned char* driver_uuid,
                         unsigned long long* address, void** memory) = nullptr;
    void (*unimport)(void* decoder, void* memory) = nullptr;
    int (*pin)(void* decoder, void* host, unsigned long long bytes) = nullptr;
    int (*unpin)(void* decoder, void* host) = nullptr;
    int (*download_planes)(void* decoder, int slot, void* const* planes, const long long* pitches) = nullptr;
    int (*copy_planes)(void* decoder, int slot, const unsigned long long* addresses, const long long* pitches) = nullptr;
    // AMD's: the timeline semaphore its copies signal, and the copies that
    // give the value it reaches once they are done instead of waiting; a
    // slot's picture in place, as a texture (Windows' decoder only).
    int (*timeline)(void* decoder, void** win32) = nullptr;
    int (*copy_luma_async)(void* decoder, int slot, unsigned long long address, long long pitch,
                           unsigned long long* value) = nullptr;
    int (*copy_planes_async)(void* decoder, int slot, const unsigned long long* addresses, const long long* pitches,
                             unsigned long long* value) = nullptr;
    int (*slot_texture)(void* decoder, int slot, void** texture, unsigned* width, unsigned* height, int* x,
                        int* y) = nullptr;
    // NVIDIA's: supports, with a no of the decoder's told from a failure to
    // ask it (-1). Not in older builds.
    int (*supports_or_unknown)(int device, int codec, int bit_depth, int width, int height, char* error,
                               int error_size) = nullptr;
    // The software decoder's: the libraries it decodes with (their handles),
    // and why it cannot use one of them; a slot's picture in place, in
    // system memory.
    int (*set_libraries)(void* avutil, void* avcodec, void* dav1d, void* splot) = nullptr;
    int (*libraries_error)(char* out, int size) = nullptr;
    int (*slot_planes)(void* decoder, int slot, const void** planes, long long* pitches) = nullptr;
    // Its black-bar keyframe previews (software_keyframe_luma): libavformat
    // handed over too, and a keyframe's luma decoded. Not in older builds.
    int (*set_demuxer)(void* avutil, void* avcodec, void* avformat, char* error, int error_size) = nullptr;
    int (*keyframe_luma)(const char* path, long long start_us, int (*stop)(void*),
                         unsigned char* (*target)(void*, int, int, const char*), void* context, char* error,
                         int error_size) = nullptr;
    // A preview's own frames' lumas (software_frames_luma). Not in older builds.
    int (*frames_luma)(const char* path, long long start_us, int count, int threads, int (*stop)(void*),
                       unsigned char* (*target)(void*, int, int, const char*), void* context, char* error,
                       int error_size) = nullptr;
    // A video's packets as ffprobe lists them (software_list_packets). Not in
    // older builds.
    int (*list_packets)(const char* path, const char* format_name, const PacketQuery* query, int (*stop)(void*),
                        int (*sink)(void*, const PacketFacts*, int), void* context, char* error,
                        int error_size) = nullptr;
    // Intel's and AMD's, which scale the pictures on the GPU when they can:
    // why they were scaled on the CPU instead.
    int (*scale_note)(void* decoder, char* out, int size) = nullptr;
};

// decoder_library.cpp: text a library wrote into a buffer of ours
// (buffer_text); whether the software decoder is turned off
// (software_decode_off); a decoder library's file (library_path); a
// decoder library loaded once, for the life of the process (load_decoder);
// a decoder library kept loaded, with the libraries it was handed, to the
// process's very end, for a thread left running in it: not unloaded as the
// program's statics end (keep_decoder_loaded); a decoder closed on a thread
// of its own, waited for only so long (close_decoder).
std::string buffer_text(const char* buffer, std::size_t size);
bool software_decode_off();
std::filesystem::path library_path(std::string_view backend);
const DecoderLibrary& load_decoder(std::string_view backend);
void keep_decoder_loaded(const DecoderLibrary& library);
bool close_decoder(const DecoderLibrary& library, void* handle);

// The software decoder's libraries: FFmpeg's libavutil and libavcodec with
// only the decoders it needs (LGPL, built by
// scripts/build_ffmpeg_decoders.ps1, build_ffmpeg_decoders_macos.sh), dav1d
// for AV1 (dav1d_library_path, built by scripts/build_dav1d.ps1,
// build_dav1d_macos.sh) and splot for AV2 (splot_library_path, built by
// scripts/build_splot.ps1, build_splot_macos.sh), all beside each other.
// Without dav1d, FFmpeg decodes the AV1 videos FFmpeg would decode in
// software; without splot, no AV2 video is decoded.
std::filesystem::path software_folder();
#ifdef __APPLE__
constexpr std::array<const char*, 2> ffmpeg_libraries{"libavutil.61.dylib", "libavcodec.63.dylib"};
constexpr const char* demuxer_library = "libavformat.63.dylib";
#else
constexpr std::array<const char*, 2> ffmpeg_libraries{"avutil-61.dll", "avcodec-63.dll"};
constexpr const char* demuxer_library = "avformat-63.dll";  // for keyframe previews (software_keyframe_luma)
#endif

}  // namespace vml::frames_parts

// The decoder libraries as the app calls them, and the decoding's log: what
// decoder_library.cpp, which loads and closes the libraries, shares with the
// files that decode with them. Private to vml_core: in a namespace of its own,
// so that no name here meets another file's own helper of the same name.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "decoder_abi.h"
#include "vml/app_log.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/packet_listing.h"
#include "vml/platform/library.h"

namespace vml::frames_parts {

// How long a decoder library may take to close a decoder. It normally takes
// milliseconds, but AMD's can fail to return: on a Radeon 780M, closing a
// decoder while Vulkan is in use in the same process can stop part-way.
constexpr std::chrono::seconds close_timeout(10);

// The decoding's log, one for all the files of gpu_frames (its name a constant: no state).
inline const app_log::Logger logger("vml.gpu_frames");

// A decoding as the decoder libraries take it (native/decoder_abi.h).
using NativeParams = ::Params;

// A function of `library` that some builds of it lack: nullptr where it has
// none.
template <typename F>
F optional_function(const platform::DynamicLibrary& library, const char* name) {
    return reinterpret_cast<F>(library.find(name));
}

// A decoder library and the functions of it the app calls.
struct DecoderLibrary {
    // The Apple decoder is VideoToolbox's engine in the software decoder's
    // library (native/videotoolbox_frames.h), and the Vulkan one FFmpeg's
    // Vulkan engine there (native/software/vulkan_pictures.h), each opened and
    // asked by names of its own; the rest of its calls are the library's.
    // Throws platform::LibraryError for a function the library has not.
    DecoderLibrary(platform::DynamicLibrary&& opened, std::string_view backend)
        : library(std::move(opened)),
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
          supports(library.function<decltype(supports)>(backend == apple_decoder    ? "nvf_supports_videotoolbox"
                                                        : backend == vulkan_decoder ? "nvf_supports_vulkan"
                                                                                    : "nvf_supports")) {
        if (backend != vvdec_decoder) {
            failure_kind = library.function<decltype(failure_kind)>("nvf_failure_kind");
        }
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
        } else if (decodes_with_vulkan(backend)) {
            // Copied on the GPU: the luma into Vulkan VMAF's memory, the whole picture into Vship's (pinned);
            // the planes into VMAF v1's, where the library has that (FFmpeg's Vulkan decoder's and older builds
            // of vvdec-vulkan's do not: VMAF v1's pictures then go through system memory).
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            copy_planes = optional_function<decltype(copy_planes)>(library, "nvf_copy_planes");
        }
        if (gpu_decoder(backend).takes_other_chroma) {
            const bool apple = backend == apple_decoder;
            open_stream = optional_function<decltype(open_stream)>(
                library, apple ? "nvf_open_videotoolbox_stream" : "nvf_open_stream");
            supports_stream = optional_function<decltype(supports_stream)>(
                library, apple ? "nvf_supports_videotoolbox_stream" : "nvf_supports_stream");
        }
        open_keeping_chroma =
            optional_function<decltype(open_keeping_chroma)>(library, "nvf_open_keeping_chroma");
        copy_own_planes = optional_function<decltype(copy_own_planes)>(library, "nvf_copy_own_planes");
        download_own_chroma = optional_function<decltype(download_own_chroma)>(library, "nvf_download_own_chroma");
        // AMD's: copies the engine waits for, rather than this thread; and a slot's
        // picture in place (Windows' decoder).
        timeline = optional_function<decltype(timeline)>(library, "nvf_timeline");
        copy_luma_async = optional_function<decltype(copy_luma_async)>(library, "nvf_copy_luma_async");
        copy_planes_async = optional_function<decltype(copy_planes_async)>(library, "nvf_copy_planes_async");
        slot_texture = optional_function<decltype(slot_texture)>(library, "nvf_slot_texture");
        supports_or_unknown = optional_function<decltype(supports_or_unknown)>(library, "nvf_supports_or_unknown");
        if (backend == software_decoder || backend == apple_decoder || backend == vulkan_decoder) {
            set_libraries = library.function<decltype(set_libraries)>("nvf_set_libraries");
            libraries_error = library.function<decltype(libraries_error)>("nvf_libraries_error");
            slot_planes = library.function<decltype(slot_planes)>("nvf_slot_planes");
            open_stream = optional_function<decltype(open_stream)>(
                library, backend == apple_decoder    ? "nvf_open_videotoolbox_stream"
                         : backend == vulkan_decoder ? "nvf_open_vulkan_stream"
                                                     : "nvf_open_stream");
            set_demuxer = optional_function<decltype(set_demuxer)>(library, "nvf_set_demuxer");
            keyframe_luma = optional_function<decltype(keyframe_luma)>(library, "nvf_keyframe_luma");
            previews_luma = optional_function<decltype(previews_luma)>(library, "nvf_previews_luma");
            sampled_keyframes = optional_function<decltype(sampled_keyframes)>(library, "nvf_sampled_keyframes");
            list_packets = optional_function<decltype(list_packets)>(library, "nvf_list_packets");
        }
        if (backend == intel_decoder || amd) {
            scale_note = library.function<decltype(scale_note)>("nvf_scale_note");
        }
    }

    // The library, and its functions as native/decoder_abi.h declares them: nullptr where it has none.
    platform::DynamicLibrary library;
    decltype(&::nvf_open) open;
    decltype(&::nvf_push) push;
    decltype(&::nvf_finish) finish;
    decltype(&::nvf_pop) pop;
    decltype(&::nvf_download) download;
    decltype(&::nvf_copy_luma) copy_luma;
    decltype(&::nvf_release) release;
    decltype(&::nvf_abort) abort;
    decltype(&::nvf_close) close;
    decltype(&::nvf_error) error;
    decltype(&::nvf_supports) supports;
    // Not vvdec-vulkan's: each failure of it is for VVdeC on the CPU to decode, a picture of another size too.
    decltype(&::nvf_failure_kind) failure_kind = nullptr;
    // NVIDIA's and AMD's, whose pictures can stay on the GPU: GPU memory
    // another API allocated, as memory copy_luma writes into (NVIDIA's
    // through CUDA, AMD's through a Vulkan device of its own, which must be
    // the exporter's GPU and driver); memory of this process page-locked for
    // its copies; a picture's planes copied each to its own place, in this
    // process's memory or in imported GPU memory.
    decltype(&::nvf_import) import_memory = nullptr;
    decltype(&::nvf_import_vulkan) import_vulkan = nullptr;
    decltype(&::nvf_unimport) unimport = nullptr;
    decltype(&::nvf_pin) pin = nullptr;
    decltype(&::nvf_unpin) unpin = nullptr;
    decltype(&::nvf_download_planes) download_planes = nullptr;
    decltype(&::nvf_copy_planes) copy_planes = nullptr;
    // With the own chroma of a 4:2:2 or 4:4:4 video (DecodePlan::keeps_own_chroma), where the library has them:
    // NVIDIA's on the GPU, of a decoder opened for it; NVIDIA's, Intel's and the software decoder's into system memory.
    decltype(&::nvf_open_keeping_chroma) open_keeping_chroma = nullptr;
    decltype(&::nvf_copy_own_planes) copy_own_planes = nullptr;
    decltype(&::nvf_download_own_chroma) download_own_chroma = nullptr;
    // AMD's: the timeline semaphore its copies signal, and the copies that
    // give the value it reaches once they are done instead of waiting; a
    // slot's picture in place, as a texture (Windows' decoder only).
    decltype(&::nvf_timeline) timeline = nullptr;
    decltype(&::nvf_copy_luma_async) copy_luma_async = nullptr;
    decltype(&::nvf_copy_planes_async) copy_planes_async = nullptr;
    decltype(&::nvf_slot_texture) slot_texture = nullptr;
    // NVIDIA's: supports, with a no of the decoder's told from a failure to
    // ask it (-1). Not in older builds.
    decltype(&::nvf_supports_or_unknown) supports_or_unknown = nullptr;
    // NVIDIA's and Intel's: the same for a video that is not 4:2:0. Not in older builds.
    decltype(&::nvf_supports_stream) supports_stream = nullptr;
    // The software decoder's: the libraries it decodes with (their handles),
    // and why it cannot use one of them; a slot's picture in place, in
    // system memory. NVIDIA's and Intel's too: a video that is not 4:2:0
    // opened (not in older builds).
    decltype(&::nvf_set_libraries) set_libraries = nullptr;
    decltype(&::nvf_libraries_error) libraries_error = nullptr;
    decltype(&::nvf_slot_planes) slot_planes = nullptr;
    decltype(&::nvf_open_stream) open_stream = nullptr;
    // Its black-bar keyframe previews (software_keyframe_luma): libavformat
    // handed over too, and a keyframe's luma decoded; a preview's own frames'
    // lumas (software_previews_luma); a film's keyframes at many times
    // (software_sampled_keyframes); a video's packets as ffprobe lists them
    // (software_list_packets). Not in older builds.
    decltype(&::nvf_set_demuxer) set_demuxer = nullptr;
    decltype(&::nvf_keyframe_luma) keyframe_luma = nullptr;
    decltype(&::nvf_previews_luma) previews_luma = nullptr;
    decltype(&::nvf_sampled_keyframes) sampled_keyframes = nullptr;
    decltype(&::nvf_list_packets) list_packets = nullptr;
    // Intel's and AMD's, which scale the pictures on the GPU when they can:
    // why they were scaled on the CPU instead.
    decltype(&::nvf_scale_note) scale_note = nullptr;
};

// decoder_library.cpp: text a library wrote into a buffer of ours
// (buffer_text); whether the software decoder is turned off
// (software_decode_off); a decoder library's file (library_path); a
// decoder library loaded once, for the life of the process (load_decoder);
// a decoder library kept loaded, with the libraries it was handed, to the
// process's very end, for a thread left running in it: not unloaded as the
// program's statics end (keep_decoder_loaded); a decoder opened with a
// library as `params` and, for a video that is not 4:2:0, `format` say (with
// `keeps_own_chroma`, DecodePlan's, where the library must know it), or
// nullptr with what the library said in `said` (open_decoder); a decoder
// closed on a thread of its own, waited for only so long (close_decoder).
std::string buffer_text(const char* buffer, std::size_t size);
bool software_decode_off();
std::filesystem::path library_path(std::string_view backend);
const DecoderLibrary& load_decoder(std::string_view backend);
void keep_decoder_loaded(const DecoderLibrary& library);
void* open_decoder(const DecoderLibrary& library, const Params& params, const std::optional<StreamFormat>& format,
                   bool keeps_own_chroma, std::string& said);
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

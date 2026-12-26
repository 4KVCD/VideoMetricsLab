// Internal decoder-library bindings and shared logger used by decoder_library.cpp and gpu_frames.cpp.
// Kept in a private namespace to avoid collisions with local helpers in other vml_core translation units.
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

// Maximum wait for a decoder close call. Normally takes milliseconds, but AMD's
// decoder can hang on close when Vulkan is active in the same process (observed on Radeon 780M).
constexpr std::chrono::seconds close_timeout(10);

// Shared logger for all gpu_frames translation units.
inline const app_log::Logger logger("vml.gpu_frames");

// Native decoder parameter struct (native/decoder_abi.h).
using NativeParams = ::Params;

// Looks up an optional symbol in `library`, returning nullptr if absent.
template <typename F>
F optional_function(const platform::DynamicLibrary& library, const char* name) {
    return reinterpret_cast<F>(library.find(name));
}

// Loaded native decoder library and its resolved C ABI function pointers.
struct DecoderLibrary {
    // VideoToolbox (native/videotoolbox_frames.h) and FFmpeg Vulkan (native/software/vulkan_pictures.h)
    // live inside the software decoder library with backend-specific open/supports entry points.
    // Throws platform::LibraryError if any required symbol is missing.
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
        if (backend == nvidia_decoder || amd) {  // Zero-copy GPU handover backends.
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            download_planes = library.function<decltype(download_planes)>("nvf_download_planes");
            copy_planes = library.function<decltype(copy_planes)>("nvf_copy_planes");
            // CUDA imports any external handle; AMD Vulkan requires matching device and driver UUIDs.
            if (amd) {
                import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            } else {
                import_memory = library.function<decltype(import_memory)>("nvf_import");
                open_slots = optional_function<decltype(open_slots)>(library, "nvf_open_slots");
                output_slots = optional_function<decltype(output_slots)>(library, "nvf_output_slots");
            }
        } else if (decodes_with_vulkan(backend)) {
            // Vulkan decoders copy luma into Vulkan VMAF memory and full frames into pinned Vship memory;
            // copy_planes is optional (absent in FFmpeg Vulkan and older vvdec-vulkan builds).
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            copy_planes = optional_function<decltype(copy_planes)>(library, "nvf_copy_planes");
        }
        if (gpu_decoder(backend).takes_other_chroma) {
            const bool apple = backend == apple_decoder;
            open_stream = library.function<decltype(open_stream)>(
                apple ? "nvf_open_videotoolbox_stream" : "nvf_open_stream");
            supports_stream = library.function<decltype(supports_stream)>(
                apple ? "nvf_supports_videotoolbox_stream" : "nvf_supports_stream");
        }
        if (backend == nvidia_decoder) {
            supports_or_unknown = library.function<decltype(supports_or_unknown)>("nvf_supports_or_unknown");
        }
        if (backend != apple_decoder && backend != vulkan_decoder) {
            // The Apple and Vulkan decoders share the software decoder's library, whose function opens the latter.
            open_keeping_chroma =
                optional_function<decltype(open_keeping_chroma)>(library, "nvf_open_keeping_chroma");
        }
        copy_own_planes = optional_function<decltype(copy_own_planes)>(library, "nvf_copy_own_planes");
        download_own_chroma = optional_function<decltype(download_own_chroma)>(library, "nvf_download_own_chroma");
        // Optional async-copy timeline semaphore (AMD) and in-place texture access (Media Foundation).
        timeline = optional_function<decltype(timeline)>(library, "nvf_timeline");
        copy_luma_async = optional_function<decltype(copy_luma_async)>(library, "nvf_copy_luma_async");
        copy_planes_async = optional_function<decltype(copy_planes_async)>(library, "nvf_copy_planes_async");
        slot_texture = optional_function<decltype(slot_texture)>(library, "nvf_slot_texture");
        if (backend == software_decoder || backend == apple_decoder || backend == vulkan_decoder) {
            set_libraries = library.function<decltype(set_libraries)>("nvf_set_libraries");
            libraries_error = library.function<decltype(libraries_error)>("nvf_libraries_error");
            slot_planes = library.function<decltype(slot_planes)>("nvf_slot_planes");
            push_packet = library.function<decltype(push_packet)>("nvf_push_packet");
            open_stream = library.function<decltype(open_stream)>(
                backend == apple_decoder    ? "nvf_open_videotoolbox_stream"
                : backend == vulkan_decoder ? "nvf_open_vulkan_stream"
                                            : "nvf_open_stream");
            set_demuxer = library.function<decltype(set_demuxer)>("nvf_set_demuxer");
            keyframe_luma = library.function<decltype(keyframe_luma)>("nvf_keyframe_luma");
            previews_luma = library.function<decltype(previews_luma)>("nvf_previews_luma");
            sampled_keyframes = library.function<decltype(sampled_keyframes)>("nvf_sampled_keyframes");
            list_packets = library.function<decltype(list_packets)>("nvf_list_packets");
        }
        if (backend == intel_decoder || amd) {
            scale_note = library.function<decltype(scale_note)>("nvf_scale_note");
        }
    }

    // Dynamic library handle and C ABI symbols (native/decoder_abi.h); optional symbols are nullptr when absent.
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
    // Omitted for vvdec-vulkan: every vvdec-vulkan failure falls back to CPU VVdeC.
    decltype(&::nvf_failure_kind) failure_kind = nullptr;
    // GPU handover, host memory pinning, and per-plane copy/download hooks (NVIDIA, AMD, Vulkan).
    decltype(&::nvf_import) import_memory = nullptr;
    decltype(&::nvf_import_vulkan) import_vulkan = nullptr;
    decltype(&::nvf_unimport) unimport = nullptr;
    decltype(&::nvf_pin) pin = nullptr;
    decltype(&::nvf_unpin) unpin = nullptr;
    decltype(&::nvf_download_planes) download_planes = nullptr;
    decltype(&::nvf_open_slots) open_slots = nullptr;
    decltype(&::nvf_output_slots) output_slots = nullptr;
    decltype(&::nvf_copy_planes) copy_planes = nullptr;
    // Optional 4:2:2 / 4:4:4 native-chroma open, GPU copy, and host download hooks (DecodePlan::keeps_own_chroma).
    decltype(&::nvf_open_keeping_chroma) open_keeping_chroma = nullptr;
    decltype(&::nvf_copy_own_planes) copy_own_planes = nullptr;
    decltype(&::nvf_download_own_chroma) download_own_chroma = nullptr;
    // Optional async GPU copies signaled via a timeline semaphore (AMD) and direct slot textures (Media Foundation).
    decltype(&::nvf_timeline) timeline = nullptr;
    decltype(&::nvf_copy_luma_async) copy_luma_async = nullptr;
    decltype(&::nvf_copy_planes_async) copy_planes_async = nullptr;
    decltype(&::nvf_slot_texture) slot_texture = nullptr;
    // NVIDIA: distinguishes unsupported (0) from probe failure (-1); absent in older builds.
    decltype(&::nvf_supports_or_unknown) supports_or_unknown = nullptr;
    // NVIDIA/Intel/Apple: capability check for non-4:2:0 streams; absent in older builds.
    decltype(&::nvf_supports_stream) supports_stream = nullptr;
    // Software decoder library setup and direct slot-plane access; open_stream also used by non-4:2:0 GPU decoders.
    decltype(&::nvf_set_libraries) set_libraries = nullptr;
    decltype(&::nvf_libraries_error) libraries_error = nullptr;
    decltype(&::nvf_slot_planes) slot_planes = nullptr;
    decltype(&::nvf_push_packet) push_packet = nullptr;
    decltype(&::nvf_open_stream) open_stream = nullptr;
    // Optional libavformat-backed keyframe preview and packet listing hooks (software decoder library).
    decltype(&::nvf_set_demuxer) set_demuxer = nullptr;
    decltype(&::nvf_keyframe_luma) keyframe_luma = nullptr;
    decltype(&::nvf_previews_luma) previews_luma = nullptr;
    decltype(&::nvf_sampled_keyframes) sampled_keyframes = nullptr;
    decltype(&::nvf_list_packets) list_packets = nullptr;
    // Intel/AMD: reports why scaling fell back to the CPU instead of running on the GPU.
    decltype(&::nvf_scale_note) scale_note = nullptr;
};

// Helpers implemented in decoder_library.cpp for loading, pinning, opening, and timed closing of decoder libraries.
std::string buffer_text(const char* buffer, std::size_t size);
bool software_decode_off();
std::filesystem::path library_path(std::string_view backend);
const DecoderLibrary& load_decoder(std::string_view backend);
void keep_decoder_loaded(const DecoderLibrary& library);
void* open_decoder(const DecoderLibrary& library, const Params& params, const std::optional<StreamFormat>& format,
                   bool keeps_own_chroma, std::string& said);
bool close_decoder(const DecoderLibrary& library, void* handle);

// Bundled software-decoder shared libraries: LGPL libavutil/libavcodec (build_ffmpeg_decoders.*),
// dav1d for AV1 (build_dav1d.*), and splot for AV2 (build_splot.*).
// Without dav1d, FFmpeg handles software AV1; without splot, AV2 cannot be decoded.
std::filesystem::path software_folder();
#ifdef __APPLE__
constexpr std::array<const char*, 2> ffmpeg_libraries{"libavutil.61.dylib", "libavcodec.63.dylib"};
constexpr const char* demuxer_library = "libavformat.63.dylib";
#else
constexpr std::array<const char*, 2> ffmpeg_libraries{"avutil-61.dll", "avcodec-63.dll"};
constexpr const char* demuxer_library = "avformat-63.dll";  // Used for keyframe previews (software_keyframe_luma).
#endif

}  // namespace vml::frames_parts

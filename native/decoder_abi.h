// Shared C ABI contract between the native frame-decoder DLLs (`native/*_frames.cpp`) and the app (`cpp/core`).
//
// Because the DLLs and app may be compiled with different toolchains (MinGW g++ vs MSVC on Windows) and
// loaded dynamically, this header uses only plain C++17 / C types in the global namespace with no OS headers.
// Bump `NVF_PARAMS_VERSION` whenever `Params`, existing signatures, or enum semantics change (adding new
// exported functions does not require a bump because the app resolves them dynamically).
#pragma once

#include <cstddef>

#include "packet_facts.h"

// Return codes for `nvf_pop` and whole-file readers (other functions return 0 or a negative error code).
enum Status { NVF_FRAME = 1, NVF_END = 0, NVF_ERROR = -1, NVF_ABORTED = -2, NVF_TIMEOUT = 2 };

// Machine-readable failure classification (`nvf_failure_kind`) guiding fallback strategy; `nvf_error`
// provides human-readable text. Unknown values are treated as `FAILURE_OTHER`.
enum FailureKind {
    FAILURE_OTHER = 0,          // Decoder/GPU error or corrupt stream; GPU decoder is not reused in this run.
    FAILURE_SIZE_CHANGES = 1,   // Frame dimensions differ from opened size; fall back to software per-frame scaling (`size_changes.h`).
    FAILURE_FILE_UNSUITED = 2,  // Unsupported stream for this decoder; fall back to FFmpeg while keeping decoder trusted.
    FAILURE_FORMAT_CHANGES = 3, // Mid-stream format/bit-depth change at constant size; fall back to software
                                // (FFmpeg's NVIDIA AV1 hwaccel silently produces wrong frames on bit-depth switches).
};

// Codec IDs matching NVIDIA's `cudaVideoCodec` numbering, plus app-defined IDs (>= 100) for VVC, FFV1, AV2, ProRes, DNx and WMV3.
enum Codec {
    CODEC_MPEG2 = 1, CODEC_VC1 = 3, CODEC_H264 = 4, CODEC_HEVC = 8, CODEC_VP9 = 10, CODEC_AV1 = 11,
    CODEC_VVC = 100, CODEC_FFV1 = 101, CODEC_AV2 = 102, CODEC_PRORES = 103, CODEC_DNXHD = 104, CODEC_WMV3 = 105
};

// Chroma subsampling layout: 4:2:0, 4:2:2, or 4:4:4.
enum ChromaFormat { CHROMA_420 = 0, CHROMA_422 = 1, CHROMA_444 = 2 };

// Extra stream metadata for non-4:2:0 streams (`nvf_open_stream` and GPU equivalents).
struct StreamFormat {
    int chroma;          // Input `ChromaFormat`.
    int out_chroma;      // Output `ChromaFormat` (either `chroma` or `CHROMA_420` downsampled via swscale bicubic after crop).
    unsigned codec_tag;  // ProRes FourCC profile tag (e.g. "apch", little-endian like FFmpeg's `codec_tag`), or 0.
};

struct Params {
    int device;          // GPU index: CUDA ordinal (NVIDIA), DXGI adapter index (AMD; -1 = first AMD GPU), or Vulkan ordinal.
    int codec;           // `Codec` enum value.
    int bit_depth;       // Expected stream bit depth (8 or 10; 12 with `shift` 4, software and VideoToolbox only).
    int width, height;   // Expected displayed dimensions.
    int crop_x, crop_y;  // Even crop origin.
    int crop_w, crop_h;  // Cropped output dimensions (before scaling).
    int shift;           // Right shift for 16-bit samples: 0 (high bits / P016) or 6 (low 10 bits / yuv420p10le); 4 = low 12 bits.
    int luma_only;       // Non-zero to produce only the Y plane.
    int pool;            // Number of decoded frame slots buffered ahead.
    const unsigned char *extradata;  // Optional codec config (AV1 sequence header OBUs, FFV1 or VC-1 extradata).
    int extradata_size;
    int out_w, out_h;    // Scaled output dimensions (0 = unscaled).
    int scaler;          // `Scaler` enum (`scale/scale_filter.h`).
    int widen;           // 8-bit -> 10-bit widening: 0 = none, 1 = shift left 2, 2 = repeat top 2 bits (full-range luma).
    int cpu_scaling;     // Intel/AMD debug flag: 0 = auto (normal), 1 = force CPU scaling, 2 = corrupt first GPU frame (tests).
    int handover;        // AMD only: keep unscaled frames on GPU for `nvf_copy_luma`/`nvf_download_planes`/`nvf_import_vulkan`.
    int film_grain;      // Film grain policy: 1 = apply, 0 = omit, -1 = decoder default (unknown).
    int film_grain_kinds;  // `GrainKind` bitmask (`grain/grain_decoding.h`).
    int via_w, via_h;    // Two-step resolution-test intermediate size (NVIDIA and `software_frames` only; 0 = single step).
    int rounding;        // `Rounding` enum (`scale/scale_filter.h`) matching the active FFmpeg build's swscale rounding.
};

// ABI version checked via `nvf_params_version()`; bump whenever `Params` layout or ABI semantics change.
// History: 3 = splot + CODEC_AV2, 4 = via_w/via_h, 5 = c_rounding, 6 = rounding (x86/C/arm64).
constexpr int NVF_PARAMS_VERSION = 6;
static_assert(sizeof(Params) == 104 && offsetof(Params, device) == 0 && offsetof(Params, codec) == 4 &&
              offsetof(Params, bit_depth) == 8 && offsetof(Params, width) == 12 && offsetof(Params, height) == 16 &&
              offsetof(Params, crop_x) == 20 && offsetof(Params, crop_y) == 24 && offsetof(Params, crop_w) == 28 &&
              offsetof(Params, crop_h) == 32 && offsetof(Params, shift) == 36 && offsetof(Params, luma_only) == 40 &&
              offsetof(Params, pool) == 44 && offsetof(Params, extradata) == 48 &&
              offsetof(Params, extradata_size) == 56 && offsetof(Params, out_w) == 60 &&
              offsetof(Params, out_h) == 64 && offsetof(Params, scaler) == 68 && offsetof(Params, widen) == 72 &&
              offsetof(Params, cpu_scaling) == 76 && offsetof(Params, handover) == 80 &&
              offsetof(Params, film_grain) == 84 && offsetof(Params, film_grain_kinds) == 88 &&
              offsetof(Params, via_w) == 92 && offsetof(Params, via_h) == 96 && offsetof(Params, rounding) == 100,
              "Params is laid out otherwise: give NVF_PARAMS_VERSION a new number, then change these lines");

// Shared fallback message when a downscale ratio exceeds single-pass swscale filter limits (`decode_plan.cpp` and DLLs).
constexpr const char *LEFT_TO_FFMPEG_DOWNSCALE =
    "so large a downscale is left to FFmpeg, which makes it in two steps";

// Callbacks passed to whole-file reader APIs:
// - `StopCall`: returns non-zero to abort.
// - `LumaTarget`: returns destination buffer for an 8-bit luma plane, or nullptr if format is unsupported.
// - `KeyframeSink`: receives a borrowed luma plane (low-bit 16-bit words for >8-bit) and timestamp in microseconds.
// - `PacketSink`: receives a batch of `PacketFacts`; returns non-zero to stop.
using StopCall = int (*)(void *context);
using LumaTarget = unsigned char *(*)(void *context, int width, int height, const char *pix_fmt);
using KeyframeSink = void (*)(void *context, long long at_us, const unsigned char *luma, long long pitch, int width,
                              int height, int bit_depth);
using PacketSink = int (*)(void *context, const PacketFacts *packets, int count);

struct AVPacket;  // FFmpeg's (`nvf_push_packet`).

// Exported C ABI declarations shared with `DecoderLibrary` (`gpu_frames_parts.h`) for compile-time signature checking.
// Output string buffers are truncated to fit `size` bytes (null-terminated).
extern "C" {

// Core decoder lifecycle (implemented by every decoder library).
int nvf_params_version();
int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size);
void *nvf_open(const Params *params, char *error, int error_size);
int nvf_push(void *decoder, const unsigned char *data, int size, long long pts);
int nvf_finish(void *decoder);
int nvf_pop(void *decoder, int timeout_ms, int *slot, long long *pts);
int nvf_download(void *decoder, int slot, void *host);
void nvf_release(void *decoder, int slot);
void nvf_abort(void *decoder);
void nvf_close(void *decoder);
int nvf_error(void *decoder, char *out, int size);

// Returns the `FailureKind` for the current error (implemented by all libraries except vvdec-vulkan).
int nvf_failure_kind(void *decoder);

// NVIDIA: like `nvf_supports`, distinguishing unsupported (0) from probe failure (-1).
int nvf_supports_or_unknown(int device, int codec, int bit_depth, int width, int height, char *error,
                            int error_size);

// GPU hand-over and pinned-memory transfers (NVIDIA, AMD, vvdec-vulkan, and FFmpeg Vulkan).
// Optional NVIDIA hook before the first packet. Addresses belong to the consumer
// until the feeder has stopped. Each must hold one complete output picture.
void *nvf_open_slots(const Params *params, char *error, int error_size);
int nvf_output_slots(void *decoder, unsigned long long first, unsigned long long second, unsigned long long bytes);
int nvf_copy_luma(void *decoder, int slot, unsigned long long address, long long pitch);
int nvf_copy_planes(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches);
int nvf_pin(void *decoder, void *host, unsigned long long bytes);
int nvf_unpin(void *decoder, void *host);
void nvf_unimport(void *decoder, void *memory);
int nvf_download_planes(void *decoder, int slot, void *const *planes, const long long *pitches);  // All except vvdec-vulkan.
int nvf_import(void *decoder, void *win32_handle, unsigned long long bytes, int dedicated,
               unsigned long long *address, void **memory);  // NVIDIA (CUDA external memory).
int nvf_import_vulkan(void *decoder, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                      const unsigned char *device_uuid, const unsigned char *driver_uuid,
                      unsigned long long *address, void **memory);  // Non-NVIDIA Vulkan hand-over.

// Timeline-semaphore async copies (non-NVIDIA): `*value` receives the signalled semaphore counter (0 if synchronous).
int nvf_timeline(void *decoder, void **win32_handle);
int nvf_copy_luma_async(void *decoder, int slot, unsigned long long address, long long pitch,
                        unsigned long long *value);
int nvf_copy_planes_async(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches,
                          unsigned long long *value);

// Media Foundation decoder (`mf_frames.cpp`): exposes a slot's D3D11 texture and crop origin.
int nvf_slot_texture(void *decoder, int slot, void **texture, unsigned *width, unsigned *height, int *x, int *y);

// Intel and AMD: reports why scaling fell back to CPU, if applicable.
int nvf_scale_note(void *decoder, char *out, int size);

// Non-4:2:0 stream entry points (software, NVIDIA, Intel, and VideoToolbox).
void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_stream(int device, int codec, int bit_depth, int chroma, int width, int height, char *error,
                        int error_size);
int nvf_supports_videotoolbox_stream(int device, int codec, int bit_depth, int chroma, int width, int height,
                                     char *error, int error_size);

// Native 4:2:2/4:4:4 chroma retention (unscaled): keeps original chroma alongside 4:2:0 output for metrics that need it.
void *nvf_open_keeping_chroma(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_copy_own_planes(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches);
int nvf_download_own_chroma(void *decoder, int slot, void *u, void *v);

// Software decoder library (`software_frames.cpp`): library binding, zero-copy plane views, and whole-file helpers.
int nvf_set_libraries(void *avutil, void *avcodec, void *dav1d, void *splot);
int nvf_libraries_error(char *out, int size);
int nvf_set_demuxer(void *avutil, void *avcodec, void *avformat, char *error, int error_size);
int nvf_slot_planes(void *decoder, int slot, const void **planes, long long *pitches);
// As `nvf_push`, but takes a reference to a packet read with the same libavcodec instead of copying its data.
int nvf_push_packet(void *decoder, const AVPacket *packet, long long pts);
int nvf_keyframe_luma(const char *path, long long start_us, StopCall stop, LumaTarget target, void *context,
                      char *error, int error_size);
int nvf_sampled_keyframes(const char *path, const long long *times_us, int count, StopCall stop, KeyframeSink sink,
                          void *context, char *error, int error_size);
int nvf_previews_luma(const char *path, const long long *starts_us, int previews, int count, int threads,
                      StopCall stop, LumaTarget target, void *context, int *pictures, char *error, int error_size);
int nvf_list_packets(const char *path, const char *format_name, const PacketQuery *query, StopCall stop,
                     PacketSink sink, void *context, char *error, int error_size);

// macOS VideoToolbox entry points (exported by `software_frames`).
void *nvf_open_videotoolbox(const Params *params, char *error, int error_size);
void *nvf_open_videotoolbox_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_videotoolbox(int device, int codec, int bit_depth, int width, int height, char *error,
                              int error_size);

// Windows FFmpeg Vulkan ProRes 4:2:2 entry points (exported by `software_frames`; `device` is Vulkan GPU ordinal).
void *nvf_open_vulkan_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_vulkan(int device, int codec, int bit_depth, int width, int height, char *error, int error_size);

}  // extern "C"

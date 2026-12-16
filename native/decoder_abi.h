// What the frame decoder libraries (native/*_frames.cpp) and the app (cpp/core) agree on: the structures,
// numbers and functions of their C API, included by both sides and written nowhere else.
//
// The two are built by different compilers (on Windows MinGW's g++ the libraries, MSVC the app), and the app
// loads a library as it runs: plain C++17 and C types only, no operating system's header, and nothing only one
// side needs (the libraries': gpu_frames.h; the app's: gpu_frames_parts.h). In the global namespace, as the
// other headers of native/ the app includes: a namespace changes the names the linker orders the functions by.
//
// A change of Params, of a function's arguments or of what a number means: a new NVF_PARAMS_VERSION, so every
// library is built again. A new function needs none: the app asks whether a library has it.
#pragma once

#include <cstddef>

#include "packet_facts.h"

// What nvf_pop and the readings of a whole file answer. The other functions: 0, or a negative one of these.
enum Status { NVF_FRAME = 1, NVF_END = 0, NVF_ERROR = -1, NVF_ABORTED = -2, NVF_TIMEOUT = 2 };

// What a failure says (nvf_failure_kind), by which the app chooses what decodes the video instead. Its text
// (nvf_error) is for people. The app takes a number it does not know for FAILURE_OTHER.
enum FailureKind {
    FAILURE_OTHER = 0,          // the decoder or the GPU failed, or found the video damaged: a GPU's decoder is
                                // not trusted again in the run
    FAILURE_SIZE_CHANGES = 1,   // its pictures are not the size, or not all the size, the video was opened with:
                                // the app decodes it in software and scales each picture (size_changes.h)
    FAILURE_FILE_UNSUITED = 2,  // a video this decoder does not take: FFmpeg decodes it, the decoder stays trusted
    FAILURE_FORMAT_CHANGES = 3, // its pictures change partway through at one size (their bit depth, say): the app
                                // decodes it in software. Not FFmpeg's GPU decoding: NVIDIA's of AV1 goes on at the
                                // first bit depth, its pictures wrong from there, without a word
};

// The codecs, by NVIDIA's numbers (cudaVideoCodec), for every library; VVC, FFV1, AV2 and ProRes, which
// NVIDIA's decoder does not have, by the app's own.
enum Codec {
    CODEC_MPEG2 = 1, CODEC_H264 = 4, CODEC_HEVC = 8, CODEC_VP9 = 10, CODEC_AV1 = 11, CODEC_VVC = 100, CODEC_FFV1 = 101,
    CODEC_AV2 = 102, CODEC_PRORES = 103
};

// A picture's chroma planes: half the luma's columns and rows (4:2:0), half its columns (4:2:2), or as many of both
// (4:4:4).
enum ChromaFormat { CHROMA_420 = 0, CHROMA_422 = 1, CHROMA_444 = 2 };

// What Params does not say of a video that is not 4:2:0 (nvf_open_stream and the GPU's, nvf_open_..._stream).
struct StreamFormat {
    int chroma;          // ChromaFormat: the stream's
    int out_chroma;      // ChromaFormat of the pictures handed back: the stream's, or 4:2:0, made as FFmpeg's
                         // format filter makes it (bicubic whatever scales the pictures, after the crop)
    unsigned codec_tag;  // ProRes: the container's name for its profile ("apch", the first letter in the
                         // lowest byte, as FFmpeg's codec_tag), 0 where not known
};

struct Params {
    int device;          // GPU: CUDA device ordinal (NVIDIA); DirectX's adapter number (AMD: amd_device.h,
                         // -1 for the first AMD GPU); unused elsewhere
    int codec;           // Codec
    int bit_depth;       // 8 or 10: what the stream must have
    int width, height;   // the displayed size the stream must have
    int crop_x, crop_y;  // even
    int crop_w, crop_h;  // the size of the pictures handed back
    int shift;           // right shift of 16-bit samples: 0 or 6
    int luma_only;       // only the Y plane is produced
    int pool;            // pictures decoded ahead
    const unsigned char *extradata;  // AV1: the sequence header OBUs; FFV1: its configuration (may be null)
    int extradata_size;
    int out_w, out_h;    // the crop scaled to this size (0: not scaled)
    int scaler;          // Scaler (scale/scale_filter.h)
    int widen;           // 8-bit pictures handed back as 10-bit: 1 shifted, 2 with
                         // the luma's top bits repeated (full range), as FFmpeg widens
    int cpu_scaling;     // Intel, AMD: 1 scaled on the CPU even where the GPU can (to
                         // check one against the other); 2 for the tests: the GPU's
                         // first picture is spoiled, as a driver's wrong one would be.
                         // The app gives 0
    int handover;        // AMD: the pictures stay on the GPU, for nvf_copy_luma,
                         // nvf_download_planes and nvf_import_vulkan (amd/slots.h); not
                         // scaled. NVIDIA's always do; unused elsewhere
    int film_grain;      // the stream's film grain: 1 added, 0 left out, -1 as the decoder adds
                         // it by itself (the grain not known)
    int film_grain_kinds;  // what grain the stream describes: GrainKind bits (grain/grain_decoding.h)
    int via_w, via_h;    // NVIDIA, software_frames: the crop scaled to this size first, then that to out_w x
                         // out_h, as a resolution test's two scale filters do (0: one step); refused elsewhere
    int rounding;        // Rounding (scale/scale_filter.h): scaled pictures rounded as the FFmpeg the app runs
                         // rounds them
};

// The Params layout and the calls a library was built with (nvf_params_version). The app refuses a library of
// another: it would read the fields given as other ones (one built before the film grain fields would leave
// them unread). 3: nvf_set_libraries takes dav2d (now splot), and CODEC_AV2. 4: via_w and via_h. 5: c_rounding.
// 6: rounding (c_rounding, and arm64's).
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

// Why a scaled video is left to FFmpeg, where swscale makes so large a downscale in two steps: the app's refusal
// before a decoder is opened (decode_plan.cpp) and the libraries' own.
constexpr const char *LEFT_TO_FFMPEG_DOWNSCALE =
    "so large a downscale is left to FFmpeg, which makes it in two steps";

// What the app gives a reading of a whole file: whether to stop (nonzero), asked between steps and as
// libavformat waits; where a picture's luma goes, given its size and pixel format's name (null: the format is
// left to ffmpeg.exe); what takes a keyframe's time and luma (samples above 8 bits in 16-bit words, the value in
// the low bits), lent for the call; what takes a batch of packets (nonzero: stop).
using StopCall = int (*)(void *context);
using LumaTarget = unsigned char *(*)(void *context, int width, int height, const char *pix_fmt);
using KeyframeSink = void (*)(void *context, long long at_us, const unsigned char *luma, long long pitch, int width,
                              int height, int bit_depth);
using PacketSink = int (*)(void *context, const PacketFacts *packets, int count);

// The functions, each described where the libraries define it. Declared here so that a definition with other
// arguments does not compile, and so that the app binds each by its type (gpu_frames_parts.h's DecoderLibrary).
// A text goes into the caller's buffer of `size` bytes, cut to fit.
extern "C" {

// Every library's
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

// Every library's but vvdec-vulkan's, whose failures are all FAILURE_OTHER: the FailureKind of the failure whose
// text nvf_error gives.
int nvf_failure_kind(void *decoder);

// NVIDIA's: nvf_supports, with a no of the GPU's decoder (0) told from a failure to ask it (-1)
int nvf_supports_or_unknown(int device, int codec, int bit_depth, int width, int height, char *error,
                            int error_size);

// Those whose pictures can stay on the GPU (NVIDIA's, AMD's, vvdec-vulkan's, FFmpeg's Vulkan decoder's): copied there
// into memory another API allocated, and this process's memory pinned for their copies
int nvf_copy_luma(void *decoder, int slot, unsigned long long address, long long pitch);
int nvf_copy_planes(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches);
int nvf_pin(void *decoder, void *host, unsigned long long bytes);
int nvf_unpin(void *decoder, void *host);
void nvf_unimport(void *decoder, void *memory);
int nvf_download_planes(void *decoder, int slot, void *const *planes, const long long *pitches);  // not vvdec-vulkan's
int nvf_import(void *decoder, void *win32_handle, unsigned long long bytes, int dedicated,
               unsigned long long *address, void **memory);  // NVIDIA's
int nvf_import_vulkan(void *decoder, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                      const unsigned char *device_uuid, const unsigned char *driver_uuid,
                      unsigned long long *address, void **memory);  // all but NVIDIA's

// All but NVIDIA's: copies not waited for (*value: what the timeline semaphore reaches once one is done)
int nvf_timeline(void *decoder, void **win32_handle);
int nvf_copy_luma_async(void *decoder, int slot, unsigned long long address, long long pitch,
                        unsigned long long *value);
int nvf_copy_planes_async(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches,
                          unsigned long long *value);

// Windows' own decoder (AMD): a slot's picture where it is, as a texture
int nvf_slot_texture(void *decoder, int slot, void **texture, unsigned *width, unsigned *height, int *x, int *y);

// Intel's and AMD's: why the pictures were scaled on the CPU
int nvf_scale_note(void *decoder, char *out, int size);

// The software decoder's, NVIDIA's and Intel's: nvf_open for a video of another chroma format than 4:2:0
// (StreamFormat); NVIDIA's and Intel's: nvf_supports for one (`chroma`: ChromaFormat), -1 where it could not be asked
void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_stream(int device, int codec, int bit_depth, int chroma, int width, int height, char *error,
                        int error_size);
int nvf_supports_videotoolbox_stream(int device, int codec, int bit_depth, int chroma, int width, int height,
                                     char *error, int error_size);

// A slot's picture with the stream's own chroma, 4:2:2 or 4:4:4, whatever chroma is handed back; not of a scaled video.
// NVIDIA's keeps it in the slot for a decoder opened with nvf_open_keeping_chroma (nvf_open_stream else), and copies it
// on the GPU as nvf_copy_planes does; NVIDIA's, Intel's and the software decoder's write U and V, their rows packed,
// into system memory
void *nvf_open_keeping_chroma(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_copy_own_planes(void *decoder, int slot, const unsigned long long *addresses, const long long *pitches);
int nvf_download_own_chroma(void *decoder, int slot, void *u, void *v);

// The software decoder's: the libraries it decodes with, a slot's picture where it is, files read here
int nvf_set_libraries(void *avutil, void *avcodec, void *dav1d, void *splot);
int nvf_libraries_error(char *out, int size);
int nvf_set_demuxer(void *avutil, void *avcodec, void *avformat, char *error, int error_size);
int nvf_slot_planes(void *decoder, int slot, const void **planes, long long *pitches);
int nvf_keyframe_luma(const char *path, long long start_us, StopCall stop, LumaTarget target, void *context,
                      char *error, int error_size);
int nvf_sampled_keyframes(const char *path, const long long *times_us, int count, StopCall stop, KeyframeSink sink,
                          void *context, char *error, int error_size);
int nvf_previews_luma(const char *path, const long long *starts_us, int previews, int count, int threads,
                      StopCall stop, LumaTarget target, void *context, int *pictures, char *error, int error_size);
int nvf_list_packets(const char *path, const char *format_name, const PacketQuery *query, StopCall stop,
                     PacketSink sink, void *context, char *error, int error_size);

// VideoToolbox's own, in the software decoder's library on a Mac; its other calls are that library's
void *nvf_open_videotoolbox(const Params *params, char *error, int error_size);
void *nvf_open_videotoolbox_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_videotoolbox(int device, int codec, int bit_depth, int width, int height, char *error,
                              int error_size);

// The same of FFmpeg's Vulkan decoder of 4:2:2 ProRes, on Windows (`device`, Params::device: Vulkan's number of the
// GPU)
void *nvf_open_vulkan_stream(const Params *params, const StreamFormat *format, char *error, int error_size);
int nvf_supports_vulkan(int device, int codec, int bit_depth, int width, int height, char *error, int error_size);

}  // extern "C"

// nvdec_frames: decodes a video on an NVIDIA GPU (NVDEC) and hands back its
// pictures in GPU memory, cropped and laid out as the GPU metrics read them,
// without a copy through system memory or a CPU conversion.
//
// The app feeds it the compressed packets (FFmpeg copies the stream out of
// its container: cpp/core/src/gpu_frames.cpp) with their timestamps. NVIDIA's
// parser (nvcuvid) finds the pictures in them, the decoder decodes them, and
// each picture, in display order, is converted by a small kernel from the
// decoder's surface (NV12/P016; NV16/P216 for 4:2:2, three planes for 4:4:4)
// into a slot of a pool in GPU memory: the luma, then the U and V planes, each
// packed (pitch = width). From there a slot is copied, by the GPU's copy
// engines, into a page-locked buffer of Vship's (nvf_download) or into a
// libvmaf picture on the GPU (nvf_copy_luma).
//
// The conversions are exact: the samples are moved, never computed, except
// for a right shift by 6 that turns P016's 10-bit samples (in the top bits)
// into the low-bit layout of yuv420p10le, which is what FFmpeg's own
// conversion does (checked frame by frame against FFmpeg). A picture scaled
// here is FFmpeg's scale filter's to the sample too (scale/scale_filter.h), and
// so is 4:2:0 chroma made of 4:2:2 or 4:4:4 (make_420_chroma).
//
// Everything runs in the device's primary CUDA context: Vship (CUDA runtime)
// and libvmaf use that one too, so their memory and this pool are one address
// space. nvcuda.dll and nvcuvid.dll come with the NVIDIA driver and are
// loaded at run time; this library links neither. The kernels
// (nvdec_kernels_ptx.h) are PTX for sm_30 at PTX ISA 6.0, which every driver
// since CUDA 9 compiles for whatever GPU it runs on. The CUDA toolkit's
// compiler targets only Turing and newer GPUs, while NVDEC goes back much
// further.
//
// Threads: nvf_push (and nvf_finish) from one thread, which also runs the
// parser's callbacks and so the conversions; nvf_pop / nvf_download /
// nvf_copy_luma / nvf_release from another; nvf_abort from any.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <vector>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "frame_queue.h"
#include "gpu_frames.h"
#include "nvdec_kernels_ptx.h"
#include "scale/scale_filter.h"

namespace {

// ------------------------------------------------------------------ driver

struct Driver {
    HMODULE cuda = nullptr, cuvid = nullptr;
    tcuInit *cuInit;
    tcuDeviceGetCount *cuDeviceGetCount;
    tcuDeviceGet *cuDeviceGet;
    tcuDevicePrimaryCtxRetain *cuDevicePrimaryCtxRetain;
    tcuDevicePrimaryCtxRelease *cuDevicePrimaryCtxRelease;
    tcuDevicePrimaryCtxSetFlags *cuDevicePrimaryCtxSetFlags;
    tcuCtxPushCurrent_v2 *cuCtxPushCurrent;
    tcuCtxPopCurrent_v2 *cuCtxPopCurrent;
    tcuMemAlloc_v2 *cuMemAlloc;
    tcuMemFree_v2 *cuMemFree;
    tcuMemcpy2DAsync_v2 *cuMemcpy2DAsync;
    tcuMemcpyDtoHAsync_v2 *cuMemcpyDtoHAsync;
    tcuMemcpyHtoD_v2 *cuMemcpyHtoD;
    tcuStreamCreate *cuStreamCreate;
    tcuStreamDestroy_v2 *cuStreamDestroy;
    tcuEventCreate *cuEventCreate;
    tcuEventDestroy_v2 *cuEventDestroy;
    tcuEventRecord *cuEventRecord;
    tcuEventSynchronize *cuEventSynchronize;
    tcuModuleLoadData *cuModuleLoadData;
    tcuModuleUnload *cuModuleUnload;
    tcuModuleGetFunction *cuModuleGetFunction;
    tcuLaunchKernel *cuLaunchKernel;
    tcuGetErrorName *cuGetErrorName;
    tcuvidGetDecoderCaps *cuvidGetDecoderCaps;
    tcuvidCreateDecoder *cuvidCreateDecoder;
    tcuvidDestroyDecoder *cuvidDestroyDecoder;
    tcuvidDecodePicture *cuvidDecodePicture;
    tcuvidGetDecodeStatus *cuvidGetDecodeStatus;
    tcuvidMapVideoFrame64 *cuvidMapVideoFrame;
    tcuvidUnmapVideoFrame64 *cuvidUnmapVideoFrame;
    tcuvidCtxLockCreate *cuvidCtxLockCreate;
    tcuvidCtxLockDestroy *cuvidCtxLockDestroy;
    tcuvidCreateVideoParser *cuvidCreateVideoParser;
    tcuvidParseVideoData *cuvidParseVideoData;
    tcuvidDestroyVideoParser *cuvidDestroyVideoParser;
    // For handing pictures over without a CPU copy (nvf_pin, nvf_import);
    // null in a driver without them, and those calls then say so.
    tcuImportExternalMemory *cuImportExternalMemory = nullptr;
    tcuDestroyExternalMemory *cuDestroyExternalMemory = nullptr;
    tcuExternalMemoryGetMappedBuffer *cuExternalMemoryGetMappedBuffer = nullptr;
    CUresult (CUDAAPI *cuMemHostRegister)(void *, size_t, unsigned int) = nullptr;
    CUresult (CUDAAPI *cuMemHostUnregister)(void *) = nullptr;
};

Driver g_driver;
std::mutex g_driver_lock;
bool g_driver_loaded = false;
std::string g_driver_error;

template <typename T>
bool load_symbol(HMODULE module, T *&target, const char *name) {
    target = reinterpret_cast<T *>(reinterpret_cast<void *>(GetProcAddress(module, name)));
    if (!target) g_driver_error = std::string("the NVIDIA driver has no ") + name;
    return target != nullptr;
}

bool load_driver() {
    std::lock_guard<std::mutex> lock(g_driver_lock);
    if (g_driver_loaded) return true;
    if (!g_driver_error.empty()) return false;
    Driver &d = g_driver;
    d.cuda = LoadLibraryW(L"nvcuda.dll");
    if (!d.cuda) { g_driver_error = "nvcuda.dll (the NVIDIA driver's CUDA library) is not installed"; return false; }
    d.cuvid = LoadLibraryW(L"nvcuvid.dll");
    if (!d.cuvid) { g_driver_error = "nvcuvid.dll (the NVIDIA driver's video decoder library) is not installed"; return false; }
    bool ok = load_symbol(d.cuda, d.cuInit, "cuInit")
        && load_symbol(d.cuda, d.cuDeviceGetCount, "cuDeviceGetCount")
        && load_symbol(d.cuda, d.cuDeviceGet, "cuDeviceGet")
        && load_symbol(d.cuda, d.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")
        && load_symbol(d.cuda, d.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2")
        && load_symbol(d.cuda, d.cuDevicePrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2")
        && load_symbol(d.cuda, d.cuCtxPushCurrent, "cuCtxPushCurrent_v2")
        && load_symbol(d.cuda, d.cuCtxPopCurrent, "cuCtxPopCurrent_v2")
        && load_symbol(d.cuda, d.cuMemAlloc, "cuMemAlloc_v2")
        && load_symbol(d.cuda, d.cuMemFree, "cuMemFree_v2")
        && load_symbol(d.cuda, d.cuMemcpy2DAsync, "cuMemcpy2DAsync_v2")
        && load_symbol(d.cuda, d.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2")
        && load_symbol(d.cuda, d.cuMemcpyHtoD, "cuMemcpyHtoD_v2")
        && load_symbol(d.cuda, d.cuStreamCreate, "cuStreamCreate")
        && load_symbol(d.cuda, d.cuStreamDestroy, "cuStreamDestroy_v2")
        && load_symbol(d.cuda, d.cuEventCreate, "cuEventCreate")
        && load_symbol(d.cuda, d.cuEventDestroy, "cuEventDestroy_v2")
        && load_symbol(d.cuda, d.cuEventRecord, "cuEventRecord")
        && load_symbol(d.cuda, d.cuEventSynchronize, "cuEventSynchronize")
        && load_symbol(d.cuda, d.cuModuleLoadData, "cuModuleLoadData")
        && load_symbol(d.cuda, d.cuModuleUnload, "cuModuleUnload")
        && load_symbol(d.cuda, d.cuModuleGetFunction, "cuModuleGetFunction")
        && load_symbol(d.cuda, d.cuLaunchKernel, "cuLaunchKernel")
        && load_symbol(d.cuda, d.cuGetErrorName, "cuGetErrorName")
        && load_symbol(d.cuvid, d.cuvidGetDecoderCaps, "cuvidGetDecoderCaps")
        && load_symbol(d.cuvid, d.cuvidCreateDecoder, "cuvidCreateDecoder")
        && load_symbol(d.cuvid, d.cuvidDestroyDecoder, "cuvidDestroyDecoder")
        && load_symbol(d.cuvid, d.cuvidDecodePicture, "cuvidDecodePicture")
        && load_symbol(d.cuvid, d.cuvidGetDecodeStatus, "cuvidGetDecodeStatus")
        && load_symbol(d.cuvid, d.cuvidMapVideoFrame, "cuvidMapVideoFrame64")
        && load_symbol(d.cuvid, d.cuvidUnmapVideoFrame, "cuvidUnmapVideoFrame64")
        && load_symbol(d.cuvid, d.cuvidCtxLockCreate, "cuvidCtxLockCreate")
        && load_symbol(d.cuvid, d.cuvidCtxLockDestroy, "cuvidCtxLockDestroy")
        && load_symbol(d.cuvid, d.cuvidCreateVideoParser, "cuvidCreateVideoParser")
        && load_symbol(d.cuvid, d.cuvidParseVideoData, "cuvidParseVideoData")
        && load_symbol(d.cuvid, d.cuvidDestroyVideoParser, "cuvidDestroyVideoParser");
    if (!ok) return false;
    auto optional = [&](const char *name) { return reinterpret_cast<void *>(GetProcAddress(d.cuda, name)); };
    d.cuImportExternalMemory = reinterpret_cast<tcuImportExternalMemory *>(optional("cuImportExternalMemory"));
    d.cuDestroyExternalMemory = reinterpret_cast<tcuDestroyExternalMemory *>(optional("cuDestroyExternalMemory"));
    d.cuExternalMemoryGetMappedBuffer =
        reinterpret_cast<tcuExternalMemoryGetMappedBuffer *>(optional("cuExternalMemoryGetMappedBuffer"));
    d.cuMemHostRegister =
        reinterpret_cast<CUresult (CUDAAPI *)(void *, size_t, unsigned int)>(optional("cuMemHostRegister_v2"));
    d.cuMemHostUnregister = reinterpret_cast<CUresult (CUDAAPI *)(void *)>(optional("cuMemHostUnregister"));
    CUresult result = d.cuInit(0);
    if (result != CUDA_SUCCESS) {
        g_driver_error = "CUDA could not start (cuInit error " + std::to_string(static_cast<int>(result)) + ")";
        return false;
    }
    g_driver_loaded = true;
    return true;
}

std::string cuda_error(CUresult result) {
    const char *name = nullptr;
    if (g_driver.cuGetErrorName) g_driver.cuGetErrorName(result, &name);
    return name ? std::string(name) : "CUDA error " + std::to_string(static_cast<int>(result));
}

// ------------------------------------------------------- the kept context
//
// A GPU's primary CUDA context lives while something holds it, and building
// it takes 55-90 ms (RTX 5090). Each video's pass asked nvf_supports for both
// videos, then opened the decoders, and each step built the context afresh:
// three times per video. Once the GPU's decoder has said yes, this process
// holds one reference of its own (only a count: the decoders retain their own
// handle), so the checks and decoders after it find the context running. The
// process's exit frees it. A decoder that fails, or fails to open, lets it go:
// a CUDA error can poison the context, and a retry in this process must get a
// new one.

std::mutex g_kept_lock;
std::vector<CUdevice> g_kept;  // the devices whose context this process holds

void keep_context(CUdevice device) {
    std::lock_guard<std::mutex> lock(g_kept_lock);
    if (std::find(g_kept.begin(), g_kept.end(), device) != g_kept.end()) return;
    CUcontext ignored;
    if (g_driver.cuDevicePrimaryCtxRetain(&ignored, device) == CUDA_SUCCESS) g_kept.push_back(device);
}

void let_context_go(CUdevice device) {
    std::lock_guard<std::mutex> lock(g_kept_lock);
    const auto found = std::find(g_kept.begin(), g_kept.end(), device);
    if (found == g_kept.end()) return;
    g_kept.erase(found);
    g_driver.cuDevicePrimaryCtxRelease(device);
}

constexpr unsigned kBlockX = 32, kBlockY = 8;
constexpr unsigned kOutputEventFlags = CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING;

// ----------------------------------------------------------------- decoder

struct Decoder : FrameQueue {
    Params params{};
    StreamFormat format{};  // the video's chroma and that of the pictures handed back: 4:2:0 but for nvf_open_stream
    bool keeps_own = false;  // nvf_open_keeping_chroma: the stream's own U and V behind each picture in its slot
    Info info{};
    std::vector<unsigned char> extradata;
    CUdevice device = 0;
    CUcontext context = nullptr;
    bool retained = false;
    CUstream decode_stream = nullptr, output_stream = nullptr;
    // The copies into system memory (nvf_download, nvf_download_planes), apart
    // from output_stream's copies on the GPU: the CPU's metrics download a pair
    // while the GPU's scorers copy it, and on one stream in order each waited
    // for the other's (an RTX 5090's 4K 10-bit pair with chroma: 1.3 ms of
    // downloads took 3.0).
    CUstream download_stream = nullptr;
    CUevent decode_event = nullptr;
    // Events the copies out of the slots wait on, one per copy under way: the
    // scorers copy from several threads at once (on output_stream or
    // download_stream, each in order). Guarded by mutex.
    std::vector<CUevent> spare_events;
    CUmodule module = nullptr;
    CUfunction plane8 = nullptr, plane16 = nullptr, hpass = nullptr, vpass = nullptr, widen8 = nullptr;
    // Scaling: each filter's tables in GPU memory, and the rows between the
    // passes. Two steps (two_steps) scale the crop to via_w x via_h with the
    // first step's filters, and that picture to the output with the second's.
    struct DeviceFilter {
        CUdeviceptr starts = 0, weights = 0;
        unsigned taps = 0;
    };
    struct StepFilters {
        DeviceFilter luma_h, luma_v, chroma_h, chroma_v;
    } steps[2];
    DeviceFilter halver_h, halver_v;  // make_420_chroma's
    CUdeviceptr scratch = 0;
    CUdeviceptr via = 0;   // two steps: the picture between them, laid out as the pictures handed back
    CUdeviceptr made = 0;  // the 4:2:0 chroma made of a picture that is then scaled
    int out_w = 0, out_h = 0;
    CUvideoctxlock lock = nullptr;
    CUvideoparser parser = nullptr;
    CUvideodecoder decoder = nullptr;
    CUdeviceptr pool = 0;
    size_t frame_bytes = 0;  // a picture handed back
    size_t slot_bytes = 0;   // it, and the stream's own U and V behind it where they are kept
    int bytes_per_sample = 1;
    int surface_height = 0;

    std::deque<int> free_slots;

    // Whether 4:2:0 chroma is made of the video's 4:2:2 or 4:4:4.
    bool makes_chroma() const { return !params.luma_only && format.out_chroma != format.chroma; }
    int planes() const { return params.luma_only ? 1 : 3; }
    // A plane (0 luma, 1 U, 2 V) of the pictures handed back: its samples, its bytes, and where it starts in a slot.
    int plane_width(int plane) const { return plane ? chroma_columns(out_w, format.out_chroma) : out_w; }
    int plane_height(int plane) const { return plane ? chroma_rows(out_h, format.out_chroma) : out_h; }
    size_t plane_bytes(int plane) const {
        return static_cast<size_t>(plane_width(plane)) * plane_height(plane) * (wide_out(params) ? 2 : 1);
    }
    size_t plane_offset(int plane) const { return plane ? plane_bytes(0) + (plane - 1) * plane_bytes(1) : 0; }
    CUdeviceptr slot_address(int slot) const { return pool + static_cast<size_t>(slot) * slot_bytes; }

    // The stream's own U and V (keeps_own): their samples, and where each starts in a slot.
    int own_width() const { return chroma_columns(params.crop_w, format.chroma); }
    int own_height() const { return chroma_rows(params.crop_h, format.chroma); }
    size_t own_plane_bytes() const {
        return static_cast<size_t>(own_width()) * own_height() * (wide_out(params) ? 2 : 1);
    }
    size_t own_offset(int plane) const { return frame_bytes + (plane - 1) * own_plane_bytes(); }

    bool check(CUresult result, const char *what) {
        if (result == CUDA_SUCCESS) return true;
        fail(std::string(what) + " failed: " + cuda_error(result));
        return false;
    }

    // Waits for what was queued on `stream` (output_stream or download_stream)
    // so far, the caller's copy, with an event of its own. The decoder's
    // context is current.
    bool wait_for_output(CUstream stream, const char *what);
};

// Pushes the decoder's context on the calling thread for one scope.
struct ContextScope {
    bool pushed;
    explicit ContextScope(Decoder *d) : pushed(g_driver.cuCtxPushCurrent(d->context) == CUDA_SUCCESS) {}
    ~ContextScope() {
        if (pushed) {
            CUcontext ignored;
            g_driver.cuCtxPopCurrent(&ignored);
        }
    }
};

// What is wrong with a new sequence header once the decoder is made: the
// same format carries on; any change of size or depth mid-stream is
// software decoding's to handle. The size shown counts too: a new crop with the
// same coded size changes the pictures FFmpeg gives, though not the
// decoder's; and what the first sequence was checked for (unsupported:
// progressive, chroma as deep as luma).
//
// A new size shown is said as such: the video is then decoded in software
// and each frame scaled (size_changes.h). FFmpeg's own GPU decoding of AV1
// keeps the first size's pictures after it, or the first bit depth's, and
// gives the new ones' laid out wrong in them, without a word. Nothing where the format is the
// first's. On the parser's thread, which alone writes the format's facts
// in d->info (record_format).
std::optional<Failure> sequence_change(const Decoder &d, const CUVIDEOFORMAT &format, int depth) {
    const int shown_width = format.display_area.right - format.display_area.left;
    const int shown_height = format.display_area.bottom - format.display_area.top;
    const int first_width = d.info.display_right - d.info.display_left;
    const int first_height = d.info.display_bottom - d.info.display_top;
    if (shown_width != first_width || shown_height != first_height) {
        char text[160];
        snprintf(text, sizeof text, "the video's picture size changes partway through (%dx%d -> %dx%d)",
                 first_width, first_height, shown_width, shown_height);
        return Failure{FAILURE_SIZE_CHANGES, text};
    }
    if (static_cast<int>(format.coded_width) != d.info.coded_width
        || static_cast<int>(format.coded_height) != d.info.coded_height
        || depth != d.info.bit_depth || format.chroma_format != d.info.chroma_format
        || format.bit_depth_chroma_minus8 != format.bit_depth_luma_minus8
        || static_cast<int>(format.progressive_sequence) != static_cast<int>(d.info.progressive)
        || format.display_area.left != d.info.display_left || format.display_area.top != d.info.display_top
        || format.display_area.right != d.info.display_right
        || format.display_area.bottom != d.info.display_bottom) {
        return Failure{FAILURE_FORMAT_CHANGES, "the video's format changes partway through"};
    }
    return std::nullopt;
}

// The first sequence's format into d->info (sequence_change).
void record_format(Decoder *d, const CUVIDEOFORMAT &format, int depth) {
    std::lock_guard<std::mutex> guard(d->mutex);
    d->info.coded_width = format.coded_width;
    d->info.coded_height = format.coded_height;
    d->info.display_left = format.display_area.left;
    d->info.display_top = format.display_area.top;
    d->info.display_right = format.display_area.right;
    d->info.display_bottom = format.display_area.bottom;
    d->info.bit_depth = depth;
    d->info.chroma_format = format.chroma_format;
    d->info.progressive = format.progressive_sequence;
}

// NVIDIA's number of a ChromaFormat.
cudaVideoChromaFormat chroma_format(int chroma) {
    return chroma == CHROMA_444   ? cudaVideoChromaFormat_444
           : chroma == CHROMA_422 ? cudaVideoChromaFormat_422
                                  : cudaVideoChromaFormat_420;
}

// Why a video of `format` is not decoded here for `d`'s parameters, or nothing.
std::optional<Failure> unsupported(const CUVIDEOFORMAT &format, int depth, const Decoder &d) {
    const Params &params = d.params;
    char text[256];
    if (format.chroma_format != chroma_format(d.format.chroma))
        return Failure{FAILURE_FILE_UNSUITED, "the video's chroma is not laid out as its file says"};
    if (depth != params.bit_depth || format.bit_depth_chroma_minus8 != format.bit_depth_luma_minus8) {
        snprintf(text, sizeof text, "the video decodes at %d bits, not %d", depth, params.bit_depth);
        return Failure{FAILURE_FILE_UNSUITED, text};
    }
    if (!format.progressive_sequence) return Failure{FAILURE_FILE_UNSUITED, "the video is interlaced"};
    // The pictures FFmpeg hands on are the display area. Only its right and
    // bottom edges are cut here; a display area offset from the top left is
    // left to the FFmpeg path, as are odd coded sizes (NVDEC scales to an
    // even target size).
    if (format.display_area.left != 0 || format.display_area.top != 0
        || format.display_area.right != params.width || format.display_area.bottom != params.height
        || (format.coded_width & 1) || (format.coded_height & 1)) {
        snprintf(text, sizeof text, "the decoder's picture (%ux%u, showing %d,%d-%d,%d) is not the %dx%d video",
                 format.coded_width, format.coded_height, format.display_area.left, format.display_area.top,
                 format.display_area.right, format.display_area.bottom, params.width, params.height);
        return Failure{FAILURE_SIZE_CHANGES, text};
    }
    return std::nullopt;
}

// The decoder's pictures: 16-bit samples for a video deeper than 8 bits.
cudaVideoSurfaceFormat surface_format(int depth, int chroma) {
    if (chroma == CHROMA_444) return depth > 8 ? cudaVideoSurfaceFormat_YUV444_16Bit : cudaVideoSurfaceFormat_YUV444;
    if (chroma == CHROMA_422) return depth > 8 ? cudaVideoSurfaceFormat_P216 : cudaVideoSurfaceFormat_NV16;
    return depth > 8 ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;
}

// Whether this GPU's decoder takes the video, as it says it does. False
// where d failed (why).
bool fits_decoder_caps(Decoder *d, const CUVIDEOFORMAT &format, int depth) {
    CUVIDDECODECAPS caps{};
    caps.eCodecType = format.codec;
    caps.eChromaFormat = format.chroma_format;
    caps.nBitDepthMinus8 = format.bit_depth_luma_minus8;
    if (!d->check(g_driver.cuvidGetDecoderCaps(&caps), "Asking the GPU's decoder what it supports")) return false;
    if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1 << surface_format(depth, d->format.chroma)))
        || format.coded_width > caps.nMaxWidth || format.coded_height > caps.nMaxHeight
        || (format.coded_width >> 4) * (format.coded_height >> 4) > caps.nMaxMBCount
        || format.coded_width < caps.nMinWidth || format.coded_height < caps.nMinHeight) {
        char text[256];
        snprintf(text, sizeof text, "this GPU's decoder cannot decode this video (%ux%u, %d-bit)",
                 format.coded_width, format.coded_height, depth);
        d->fail({FAILURE_FILE_UNSUITED, text});
        return false;
    }
    return true;
}

// Makes the decoder of the whole coded picture, at its own size (no
// scaling), with enough surfaces for the stream's references, the parser's
// display delay and the picture being converted. Their number, or 0 where
// d failed (why).
int create_decoder(Decoder *d, const CUVIDEOFORMAT &format, int depth) {
    int surfaces = format.min_num_decode_surfaces + 4 + 1;
    if (surfaces < 8) surfaces = 8;
    CUVIDDECODECREATEINFO create{};
    create.ulWidth = format.coded_width;
    create.ulHeight = format.coded_height;
    create.ulNumDecodeSurfaces = surfaces;
    create.CodecType = format.codec;
    create.ChromaFormat = format.chroma_format;
    create.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    create.bitDepthMinus8 = format.bit_depth_luma_minus8;
    create.ulMaxWidth = format.coded_width;
    create.ulMaxHeight = format.coded_height;
    create.display_area.left = 0;
    create.display_area.top = 0;
    create.display_area.right = static_cast<short>(format.coded_width);
    create.display_area.bottom = static_cast<short>(format.coded_height);
    create.OutputFormat = surface_format(depth, d->format.chroma);
    create.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    create.ulTargetWidth = format.coded_width;
    create.ulTargetHeight = format.coded_height;
    create.ulNumOutputSurfaces = 2;
    create.vidLock = d->lock;
    if (!d->check(g_driver.cuvidCreateDecoder(&d->decoder, &create), "Starting the GPU's decoder")) {
        d->decoder = nullptr;
        return 0;
    }
    d->surface_height = (static_cast<int>(format.coded_height) + 1) & ~1;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->info.decode_surfaces = surfaces;
    return surfaces;
}

// The parser's sequence callback: the decoder made at the first sequence
// header, a later one checked against it. The number of decode surfaces,
// or 0 where d failed (why).
int CUDAAPI on_sequence(void *user, CUVIDEOFORMAT *format) {
    Decoder *d = static_cast<Decoder *>(user);
    const int depth = format->bit_depth_luma_minus8 + 8;
    if (d->decoder) {
        if (const std::optional<Failure> change = sequence_change(*d, *format, depth)) {
            d->fail(*change);
            return 0;
        }
        return d->info.decode_surfaces;
    }
    record_format(d, *format, depth);  // also for a video then refused
    if (const std::optional<Failure> why = unsupported(*format, depth, *d)) {
        d->fail(*why);
        return 0;
    }
    if (!fits_decoder_caps(d, *format, depth)) return 0;
    return create_decoder(d, *format, depth);
}

int CUDAAPI on_decode(void *user, CUVIDPICPARAMS *picture) {
    Decoder *d = static_cast<Decoder *>(user);
    if (!d->decoder || d->stopped()) return 0;
    // The parser asks for AV1's film grain as the stream gives it; left out,
    // the picture shown is the one decoded.
    if (d->params.codec == CODEC_AV1 && d->params.film_grain == 0) picture->CodecSpecific.av1.apply_grain = 0;
    if (!d->check(g_driver.cuvidDecodePicture(d->decoder, picture), "Decoding a picture")) return 0;
    return 1;
}

bool launch(Decoder *d, CUfunction kernel, CUdeviceptr src, unsigned src_pitch, unsigned src_step,
            CUdeviceptr dst, unsigned dst_pitch, unsigned width, unsigned height, unsigned shift) {
    void *args[] = {&src, &src_pitch, &src_step, &dst, &dst_pitch, &width, &height, &shift};
    return d->check(g_driver.cuLaunchKernel(kernel, (width + kBlockX - 1) / kBlockX, (height + kBlockY - 1) / kBlockY, 1,
                                            kBlockX, kBlockY, 1, 0, d->decode_stream, args, nullptr),
                    "Converting a picture");
}

// Where a plane is read (w x h samples): the bytes between rows (`pitch`) and
// between samples (`step`), and its samples: 16-bit (`wide`) ones shifted right
// by `shift` to their value; 8-bit ones widened first as `widen` says
// (scale_filter.h's Widen).
struct PlaneInput {
    CUdeviceptr address = 0;
    unsigned pitch = 0, step = 0;
    unsigned wide = 0, shift = 0;
    unsigned widen = WIDEN_NONE;
    unsigned w = 0, h = 0;
};

struct PictureInput {
    PlaneInput plane[3];  // Y, U, V
};

// The crop's planes in the decoder's picture at `surface`, rows `pitch` bytes
// apart: the luma, then U and V interleaved (4:2:0, 4:2:2) or each in a plane
// of its own (4:4:4). 10-bit samples are in the top bits of 16.
PictureInput decoded_picture(const Decoder *d, CUdeviceptr surface, unsigned pitch) {
    const Params &p = d->params;
    const int chroma = d->format.chroma;
    const unsigned bps = d->bytes_per_sample;
    const size_t surface_plane = static_cast<size_t>(pitch) * d->surface_height;
    PictureInput in;
    for (int c = 0; c < 3; c++) {
        PlaneInput &plane = in.plane[c];
        const bool interleaved = c > 0 && chroma != CHROMA_444;
        const int x = c ? chroma_columns(p.crop_x, chroma) : p.crop_x;
        const int y = c ? chroma_rows(p.crop_y, chroma) : p.crop_y;
        plane.pitch = pitch;
        plane.step = interleaved ? 2 * bps : bps;
        plane.address = surface + (interleaved ? surface_plane + (c - 1) * bps : c * surface_plane)
                        + static_cast<size_t>(y) * pitch + static_cast<size_t>(x) * plane.step;
        plane.wide = bps > 1;
        plane.shift = bps > 1 ? 6 : 0;
        plane.widen = plane_widen(p, c > 0);
        plane.w = c ? chroma_columns(p.crop_w, chroma) : p.crop_w;
        plane.h = c ? chroma_rows(p.crop_h, chroma) : p.crop_h;
    }
    return in;
}

// A plane this decoder made at `address`: packed, as deep as the pictures
// handed back, samples in the low bits.
PlaneInput made_plane(const Params &p, CUdeviceptr address, unsigned w, unsigned h) {
    PlaneInput plane;
    plane.address = address;
    plane.wide = wide_out(p);
    plane.step = plane.wide ? 2 : 1;
    plane.pitch = w * plane.step;
    plane.w = w;
    plane.h = h;
    return plane;
}

// One plane through the two scaling passes to `dst` (ow x oh, packed, 16-bit
// samples shifted left by `out_shift`), `simd` the plane's simd_rows.
bool scale(Decoder *d, const PlaneInput &in, CUdeviceptr dst, unsigned ow, unsigned oh, unsigned out_shift,
           const Decoder::DeviceFilter &fh, const Decoder::DeviceFilter &fv, int simd) {
    PlaneInput src = in;  // the kernels' arguments are given by address
    unsigned out_wide = wide_out(d->params);
    unsigned row_shift = out_wide ? 9 : 7;  // to swscale's 15-bit intermediate
    unsigned scratch_pitch = ow * 2, out_pitch = ow * (out_wide ? 2 : 1);
    CUdeviceptr scratch = d->scratch;
    void *h_args[] = {&src.address, &src.pitch, &src.step, &src.wide, &src.shift, &src.w, &scratch, &scratch_pitch, &ow,
                      &src.h, const_cast<CUdeviceptr *>(&fh.starts), const_cast<CUdeviceptr *>(&fh.weights),
                      const_cast<unsigned *>(&fh.taps), &src.widen, &row_shift};
    void *v_args[] = {&scratch, &scratch_pitch, &src.h, &dst, &out_pitch, &out_wide, &out_shift, &simd, &ow, &oh,
                      const_cast<CUdeviceptr *>(&fv.starts), const_cast<CUdeviceptr *>(&fv.weights),
                      const_cast<unsigned *>(&fv.taps)};
    const Driver &cu = g_driver;
    return d->check(cu.cuLaunchKernel(d->hpass, (ow + kBlockX - 1) / kBlockX, (src.h + kBlockY - 1) / kBlockY, 1,
                                      kBlockX, kBlockY, 1, 0, d->decode_stream, h_args, nullptr), "Scaling a picture")
           && d->check(cu.cuLaunchKernel(d->vpass, (ow + kBlockX - 1) / kBlockX, (oh + kBlockY - 1) / kBlockY, 1,
                                         kBlockX, kBlockY, 1, 0, d->decode_stream, v_args, nullptr),
                       "Scaling a picture");
}

// How far the samples handed back are shifted left: P016's layout where
// Params::shift is 0.
unsigned out_shift_of(const Params &p) { return p.bit_depth > 8 && p.shift == 0 ? 6 : 0; }

// A picture (`in`) scaled with one step's filters to `dst` (ow x oh, planes
// packed as the pictures handed back), 16-bit samples shifted left by
// `out_shift`. Widened 8-bit pictures are widened before they are scaled, as
// FFmpeg's format filter widens them in front of its scale filter. Chroma kept
// 4:2:2 or 4:4:4 is rounded as the luma, with whose rows it is made.
bool scale_step(Decoder *d, const Decoder::StepFilters &f, const PictureInput &in, CUdeviceptr dst, unsigned ow,
                unsigned oh, unsigned out_shift) {
    const int chroma = d->format.out_chroma;
    const size_t out_bps = wide_out(d->params) ? 2 : 1;
    for (int c = 0; c < d->planes(); c++) {
        const unsigned w = c ? chroma_columns(ow, chroma) : ow, h = c ? chroma_rows(oh, chroma) : oh;
        if (!scale(d, in.plane[c], dst, w, h, out_shift, c ? f.chroma_h : f.luma_h, c ? f.chroma_v : f.luma_v,
                   simd_rows(d->params, oh, c > 0 && chroma == CHROMA_420))) {
            return false;
        }
        dst += static_cast<size_t>(w) * h * out_bps;
    }
    return true;
}

// The picture `in` scaled to `dst`: in one step, or in two through d->via,
// whose samples are kept in the low bits, as FFmpeg's picture between its two
// scale filters.
bool scale_picture(Decoder *d, const PictureInput &in, CUdeviceptr dst) {
    const Params &p = d->params;
    const unsigned out_shift = out_shift_of(p);
    if (!two_steps(p)) return scale_step(d, d->steps[0], in, dst, d->out_w, d->out_h, out_shift);
    const int chroma = d->format.out_chroma;
    const unsigned vcw = chroma_columns(p.via_w, chroma), vch = chroma_rows(p.via_h, chroma);
    const size_t out_bps = wide_out(p) ? 2 : 1;
    const CUdeviceptr u = d->via + static_cast<size_t>(p.via_w) * p.via_h * out_bps;
    const CUdeviceptr v = u + static_cast<size_t>(vcw) * vch * out_bps;
    const PictureInput via{{made_plane(p, d->via, p.via_w, p.via_h), made_plane(p, u, vcw, vch),
                            made_plane(p, v, vcw, vch)}};
    return scale_step(d, d->steps[0], in, d->via, p.via_w, p.via_h, 0)
           && scale_step(d, d->steps[1], via, dst, d->out_w, d->out_h, out_shift);
}

// The 4:2:0 chroma of the 4:2:2 or 4:4:4 crop `in`, U then V, packed at `dst`:
// its rows halved, and 4:4:4's columns, with swscale's bicubic filter, as
// FFmpeg's format filter does after the crop and before any scaling (the
// software decoder's make_420_chroma, to the sample).
bool make_420_chroma(Decoder *d, const PictureInput &in, CUdeviceptr dst, unsigned out_shift) {
    const Params &p = d->params;
    const unsigned w = chroma_columns(p.crop_w, CHROMA_420), h = chroma_rows(p.crop_h, CHROMA_420);
    const size_t plane_bytes = static_cast<size_t>(w) * h * (wide_out(p) ? 2 : 1);
    const int simd = simd_rows(p, p.crop_h, true);
    return scale(d, in.plane[1], dst, w, h, out_shift, d->halver_h, d->halver_v, simd)
           && scale(d, in.plane[2], dst + plane_bytes, w, h, out_shift, d->halver_h, d->halver_v, simd);
}

// A plane of the decoder's picture to `dst`, packed: as it is (its 10-bit
// samples shifted as Params::shift says), or widened to 16-bit samples.
bool copy_plane(Decoder *d, const PlaneInput &in, CUdeviceptr dst) {
    if (in.widen == WIDEN_NONE) {
        return launch(d, in.wide ? d->plane16 : d->plane8, in.address, in.pitch, in.step, dst,
                      in.w * (in.wide ? 2 : 1), in.w, in.h, d->params.shift);
    }
    PlaneInput src = in;
    unsigned dst_pitch = in.w * 2, repeat = in.widen == WIDEN_REPEAT;
    void *args[] = {&src.address, &src.pitch, &src.step, &dst, &dst_pitch, &src.w, &src.h, &repeat};
    return d->check(g_driver.cuLaunchKernel(d->widen8, (in.w + kBlockX - 1) / kBlockX, (in.h + kBlockY - 1) / kBlockY, 1,
                                            kBlockX, kBlockY, 1, 0, d->decode_stream, args, nullptr),
                    "Converting a picture");
}

// The decoder's picture at `surface` converted into the slot at `dst`: cropped,
// its chroma made 4:2:0 where that is asked, scaled where it is.
bool convert_picture(Decoder *d, CUdeviceptr surface, unsigned pitch, CUdeviceptr dst) {
    const Params &p = d->params;
    PictureInput in = decoded_picture(d, surface, pitch);
    if (!is_scaled(p)) {
        const int copied = d->makes_chroma() ? 1 : d->planes();
        for (int c = 0; c < copied; c++) {
            if (!copy_plane(d, in.plane[c], dst + d->plane_offset(c))) return false;
        }
        for (int c = 1; c < 3 && d->keeps_own; c++) {
            if (!copy_plane(d, in.plane[c], dst + d->own_offset(c))) return false;
        }
        return !d->makes_chroma() || make_420_chroma(d, in, dst + d->plane_offset(1), out_shift_of(p));
    }
    if (d->makes_chroma()) {
        if (!make_420_chroma(d, in, d->made, 0)) return false;
        const unsigned w = chroma_columns(p.crop_w, CHROMA_420), h = chroma_rows(p.crop_h, CHROMA_420);
        in.plane[1] = made_plane(p, d->made, w, h);
        in.plane[2] = made_plane(p, d->made + static_cast<size_t>(in.plane[1].pitch) * h, w, h);
    }
    return scale_picture(d, in, dst);
}

int CUDAAPI on_display(void *user, CUVIDPARSERDISPINFO *display) {
    Decoder *d = static_cast<Decoder *>(user);
    const Driver &cu = g_driver;
    if (!d->decoder) return 0;
    int slot;
    {
        std::unique_lock<std::mutex> guard(d->mutex);
        d->changed.wait(guard, [d] { return !d->free_slots.empty() || d->aborted || d->failed; });
        if (d->aborted || d->failed) return 0;
        slot = d->free_slots.front();
        d->free_slots.pop_front();
    }
    auto give_back = [d, slot] {
        std::lock_guard<std::mutex> guard(d->mutex);
        d->free_slots.push_front(slot);
    };

    CUVIDGETDECODESTATUS status{};
    if (cu.cuvidGetDecodeStatus(d->decoder, display->picture_index, &status) == CUDA_SUCCESS
        && (status.decodeStatus == cuvidDecodeStatus_Error || status.decodeStatus == cuvidDecodeStatus_Error_Concealed)) {
        // FFmpeg would conceal the damage its own way: the pictures would
        // not be the ones its decoder makes.
        give_back();
        d->fail("the GPU's decoder found an error in the video");
        return 0;
    }

    CUVIDPROCPARAMS process{};
    process.progressive_frame = display->progressive_frame;
    process.second_field = display->repeat_first_field + 1;
    process.top_field_first = display->top_field_first;
    process.unpaired_field = display->repeat_first_field < 0;
    process.output_stream = d->decode_stream;
    unsigned long long surface = 0;
    unsigned pitch = 0;
    if (!d->check(cu.cuvidMapVideoFrame(d->decoder, display->picture_index, &surface, &pitch, &process),
                  "Reading a decoded picture")) {
        give_back();
        return 0;
    }

    bool ok = convert_picture(d, surface, pitch, d->slot_address(slot));
    // The surface may only be unmapped once the kernels have read it.
    ok = ok && d->check(cu.cuEventRecord(d->decode_event, d->decode_stream), "Converting a picture")
         && d->check(cu.cuEventSynchronize(d->decode_event), "Converting a picture");
    CUresult unmapped = cu.cuvidUnmapVideoFrame(d->decoder, surface);
    if (!ok || !d->check(unmapped, "Releasing a decoded picture")) {
        give_back();
        return 0;
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ready.push_back({slot, display->timestamp});
    d->changed.notify_all();
    return 1;
}

int CUDAAPI on_operating_point(void *, CUVIDOPERATINGPOINTINFO *) {
    return 0;  // operating point 0, its own layers only: what FFmpeg decodes by default
}

void destroy(Decoder *d) {
    const Driver &cu = g_driver;
    if (d->context) {
        ContextScope scope(d);
        if (d->parser) cu.cuvidDestroyVideoParser(d->parser);
        if (d->decoder) cu.cuvidDestroyDecoder(d->decoder);
        if (d->lock) cu.cuvidCtxLockDestroy(d->lock);
        if (d->pool) cu.cuMemFree(d->pool);
        if (d->scratch) cu.cuMemFree(d->scratch);
        if (d->via) cu.cuMemFree(d->via);
        if (d->made) cu.cuMemFree(d->made);
        const auto free_filters = [&cu](std::initializer_list<Decoder::DeviceFilter *> filters) {
            for (const Decoder::DeviceFilter *f : filters) {
                if (f->starts) cu.cuMemFree(f->starts);
                if (f->weights) cu.cuMemFree(f->weights);
            }
        };
        for (Decoder::StepFilters &s : d->steps) free_filters({&s.luma_h, &s.luma_v, &s.chroma_h, &s.chroma_v});
        free_filters({&d->halver_h, &d->halver_v});
        if (d->module) cu.cuModuleUnload(d->module);
        if (d->decode_event) cu.cuEventDestroy(d->decode_event);
        for (CUevent event : d->spare_events) cu.cuEventDestroy(event);
        if (d->decode_stream) cu.cuStreamDestroy(d->decode_stream);
        if (d->output_stream) cu.cuStreamDestroy(d->output_stream);
        if (d->download_stream) cu.cuStreamDestroy(d->download_stream);
    }
    if (d->retained) {
        // Before the decoder's own release, so that this is the last one and the context goes with it.
        bool failed;
        {
            std::lock_guard<std::mutex> guard(d->mutex);
            failed = d->failed;
        }
        if (failed) let_context_go(d->device);
        cu.cuDevicePrimaryCtxRelease(d->device);
    }
    delete d;
}

// ------------------------------------------------- nvf_open, step by step

// The decoder's parameters `p` (its sequence header kept apart) and the
// video's chroma, and the pictures it hands back: their size and bytes.
void describe_output(Decoder *d, const Params &p, const StreamFormat &format, bool keeps_own) {
    d->params = p;
    d->format = format;
    d->keeps_own = keeps_own;
    if (p.extradata && p.extradata_size > 0) d->extradata.assign(p.extradata, p.extradata + p.extradata_size);
    d->params.extradata = nullptr;
    d->bytes_per_sample = p.bit_depth > 8 ? 2 : 1;  // in the decoder's picture
    d->out_w = out_width(p);
    d->out_h = out_height(p);
    d->frame_bytes = frame_bytes(p, format.out_chroma);
    d->slot_bytes = d->frame_bytes + (d->keeps_own ? 2 * d->own_plane_bytes() : 0);
}

// The tables of every filter the decoder's pictures go through, and the rows
// between a filter's two passes (its output width by its input height): the
// largest one's samples.
struct Filters {
    std::vector<std::vector<Filter>> steps;  // scaling's, each step's: luma along and down, then chroma
    std::vector<Filter> halver;              // make_420_chroma's, along and down
    size_t scratch_samples = 0;

    bool any() const { return !steps.empty() || !halver.empty(); }
};

// The filters of the 4:2:0 chroma made, and of a scaled video's steps (one, or
// two through via_w x via_h), from the crop to the output. False (why) where a
// downscale is too large for one step's filters.
bool make_filters(const Decoder &d, Filters &filters, std::string &why) {
    const Params &p = d.params;
    if (d.makes_chroma()) {
        const int w = chroma_columns(p.crop_w, d.format.chroma), h = chroma_rows(p.crop_h, d.format.chroma);
        const int made_w = chroma_columns(p.crop_w, CHROMA_420), made_h = chroma_rows(p.crop_h, CHROMA_420);
        filters.halver = {plane_filter(w, made_w, SCALER_BICUBIC, false), plane_filter(h, made_h, SCALER_BICUBIC, true)};
        filters.scratch_samples = static_cast<size_t>(made_w) * h;
    }
    if (!is_scaled(p)) return true;
    const int chroma = d.format.out_chroma;
    std::vector<std::pair<int, int>> sizes{{p.crop_w, p.crop_h}};
    if (two_steps(p)) sizes.emplace_back(p.via_w, p.via_h);
    sizes.emplace_back(d.out_w, d.out_h);
    for (size_t i = 0; i + 1 < sizes.size(); i++) {
        const auto [w, h] = sizes[i];
        const auto [ow, oh] = sizes[i + 1];
        filters.steps.push_back(
            {plane_filter(w, ow, p.scaler, false), plane_filter(h, oh, p.scaler, true),
             plane_filter(chroma_columns(w, chroma), chroma_columns(ow, chroma), p.scaler, false),
             plane_filter(chroma_rows(h, chroma), chroma_rows(oh, chroma), p.scaler, true)});
        for (const Filter &f : filters.steps.back()) {
            if (!f.taps) {
                why = LEFT_TO_FFMPEG_DOWNSCALE;
                return false;
            }
        }
        filters.scratch_samples = std::max(filters.scratch_samples, static_cast<size_t>(ow) * h);
    }
    return true;
}

// The GPU's primary context, kept (retained) for the decoder. False (why)
// where there is no such GPU or CUDA cannot start on it.
bool start_cuda(Decoder *d, std::string &why) {
    const Driver &cu = g_driver;
    CUresult result = cu.cuDeviceGet(&d->device, d->params.device);
    if (result != CUDA_SUCCESS) {
        why = "no CUDA device " + std::to_string(d->params.device) + ": " + cuda_error(result);
        return false;
    }
    // Waits for the GPU then sleep instead of spinning a CPU core, the
    // driver's own waits inside the decoder calls too. This is refused once
    // the context is running with other flags (Vship may have started it),
    // but the events below are blocking-sync either way.
    cu.cuDevicePrimaryCtxSetFlags(d->device, CU_CTX_SCHED_BLOCKING_SYNC);
    result = cu.cuDevicePrimaryCtxRetain(&d->context, d->device);
    if (result != CUDA_SUCCESS) {
        why = "CUDA could not start on the GPU: " + cuda_error(result);
        return false;
    }
    d->retained = true;
    return true;
}

// The decoder's streams (decoding, the copies on the GPU, the copies into
// system memory), its decode event and a first event for the copies. The
// decoder's context is current.
CUresult create_streams(Decoder *d) {
    const Driver &cu = g_driver;
    CUresult result = cu.cuStreamCreate(&d->decode_stream, CU_STREAM_NON_BLOCKING);
    if (result == CUDA_SUCCESS) result = cu.cuStreamCreate(&d->output_stream, CU_STREAM_NON_BLOCKING);
    if (result == CUDA_SUCCESS) result = cu.cuStreamCreate(&d->download_stream, CU_STREAM_NON_BLOCKING);
    if (result == CUDA_SUCCESS) result = cu.cuEventCreate(&d->decode_event, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING);
    CUevent output_event = nullptr;
    if (result == CUDA_SUCCESS) result = cu.cuEventCreate(&output_event, kOutputEventFlags);
    if (result == CUDA_SUCCESS) d->spare_events.push_back(output_event);
    return result;
}

// The conversion and scaling kernels (kKernels). The decoder's context is
// current.
CUresult load_kernels(Decoder *d) {
    const Driver &cu = g_driver;
    CUresult result = cu.cuModuleLoadData(&d->module, kKernels);
    if (result == CUDA_SUCCESS) result = cu.cuModuleGetFunction(&d->plane8, d->module, "plane8");
    if (result == CUDA_SUCCESS) result = cu.cuModuleGetFunction(&d->plane16, d->module, "plane16");
    if (result == CUDA_SUCCESS) result = cu.cuModuleGetFunction(&d->hpass, d->module, "hpass");
    if (result == CUDA_SUCCESS) result = cu.cuModuleGetFunction(&d->vpass, d->module, "vpass");
    if (result == CUDA_SUCCESS) result = cu.cuModuleGetFunction(&d->widen8, d->module, "widen8");
    return result;
}

// One filter's tables in GPU memory.
CUresult upload_filter(const Filter &f, Decoder::DeviceFilter &on_gpu) {
    const Driver &cu = g_driver;
    on_gpu.taps = static_cast<unsigned>(f.taps);
    CUresult result = cu.cuMemAlloc(&on_gpu.starts, f.starts.size() * sizeof(int32_t));
    if (result == CUDA_SUCCESS) result = cu.cuMemAlloc(&on_gpu.weights, f.weights.size() * sizeof(int16_t));
    if (result == CUDA_SUCCESS)
        result = cu.cuMemcpyHtoD(on_gpu.starts, f.starts.data(), f.starts.size() * sizeof(int32_t));
    if (result == CUDA_SUCCESS)
        result = cu.cuMemcpyHtoD(on_gpu.weights, f.weights.data(), f.weights.size() * sizeof(int16_t));
    return result;
}

// make_filters' tables in GPU memory, the rows between the passes (swscale's
// 15-bit intermediate), in two steps the picture between them, and the chroma
// made of a picture that is then scaled. The decoder's context is current.
CUresult upload_filters(Decoder *d, const Filters &filters) {
    const Driver &cu = g_driver;
    const Params &p = d->params;
    const size_t out_sample = wide_out(p) ? 2 : 1;
    CUresult result = CUDA_SUCCESS;
    const auto upload = [&result](const std::vector<Filter> &from, std::initializer_list<Decoder::DeviceFilter *> to) {
        const Filter *f = from.data();
        for (Decoder::DeviceFilter *on_gpu : to) {
            if (result == CUDA_SUCCESS) result = upload_filter(*f++, *on_gpu);
        }
    };
    for (size_t s = 0; s < filters.steps.size(); s++) {
        Decoder::StepFilters &on_gpu = d->steps[s];
        upload(filters.steps[s], {&on_gpu.luma_h, &on_gpu.luma_v, &on_gpu.chroma_h, &on_gpu.chroma_v});
    }
    if (!filters.halver.empty()) upload(filters.halver, {&d->halver_h, &d->halver_v});
    if (result == CUDA_SUCCESS) result = cu.cuMemAlloc(&d->scratch, filters.scratch_samples * sizeof(int16_t));
    if (result == CUDA_SUCCESS && two_steps(p)) {
        const int chroma = d->format.out_chroma;  // laid out as the pictures handed back
        const size_t luma = static_cast<size_t>(p.via_w) * p.via_h;
        const size_t plane = static_cast<size_t>(chroma_columns(p.via_w, chroma)) * chroma_rows(p.via_h, chroma);
        result = cu.cuMemAlloc(&d->via, (luma + (p.luma_only ? 0 : 2 * plane)) * out_sample);
    }
    if (result == CUDA_SUCCESS && d->makes_chroma() && is_scaled(p)) {
        const size_t plane =
            static_cast<size_t>(chroma_columns(p.crop_w, CHROMA_420)) * chroma_rows(p.crop_h, CHROMA_420);
        result = cu.cuMemAlloc(&d->made, 2 * plane * out_sample);
    }
    return result;
}

// The pool of pictures handed back, all its slots free. The decoder's
// context is current.
CUresult allocate_pool(Decoder *d) {
    const CUresult result = g_driver.cuMemAlloc(&d->pool, d->slot_bytes * d->params.pool);
    if (result == CUDA_SUCCESS) {
        for (int slot = 0; slot < d->params.pool; slot++) d->free_slots.push_back(slot);
    }
    return result;
}

// Everything the decoder needs on the GPU, in its context, each step named
// in the failure's text. False (why) where a step failed.
bool prepare_on_gpu(Decoder *d, const Filters &filters, std::string &why) {
    const char *step = "Starting CUDA";
    CUresult result;
    {
        ContextScope scope(d);
        result = scope.pushed ? create_streams(d) : static_cast<CUresult>(201);  // CUDA_ERROR_INVALID_CONTEXT
        if (result == CUDA_SUCCESS) {
            step = "Loading the GPU conversion kernels";
            result = load_kernels(d);
        }
        if (result == CUDA_SUCCESS && filters.any()) {
            step = "Preparing the scaling filters";
            result = upload_filters(d, filters);
        }
        if (result == CUDA_SUCCESS) {
            step = "Allocating GPU memory for the decoded pictures";
            result = allocate_pool(d);
        }
        if (result == CUDA_SUCCESS) {
            step = "Starting the GPU's decoder";
            result = g_driver.cuvidCtxLockCreate(&d->lock, d->context);
        }
    }
    if (result == CUDA_SUCCESS) return true;
    why = std::string(step) + " failed: " + cuda_error(result);
    return false;
}

// The video parser, which calls on_sequence, on_decode and on_display as it
// reads the packets, given the video's sequence header first. False (why)
// where it cannot start.
bool start_parser(Decoder *d, std::string &why) {
    CUVIDEOFORMATEX extension{};
    CUVIDPARSERPARAMS parser{};
    parser.CodecType = static_cast<cudaVideoCodec>(d->params.codec);
    parser.ulMaxNumDecodeSurfaces = 1;  // the sequence callback sets the real number
    parser.ulClockRate = 0;
    parser.ulMaxDisplayDelay = 4;       // decode ahead of display, as FFmpeg's cuvid decoder does
    parser.pUserData = d;
    parser.pfnSequenceCallback = on_sequence;
    parser.pfnDecodePicture = on_decode;
    parser.pfnDisplayPicture = on_display;
    parser.pfnGetOperatingPoint = on_operating_point;
    if (!d->extradata.empty()) {
        if (d->extradata.size() > sizeof extension.raw_seqhdr_data) {
            why = "the video's sequence header is too long";
            return false;
        }
        memcpy(extension.raw_seqhdr_data, d->extradata.data(), d->extradata.size());
        extension.format.seqhdr_data_length = static_cast<unsigned>(d->extradata.size());
        parser.pExtVideoInfo = &extension;
    }
    CUresult result;
    {
        ContextScope scope(d);
        result = g_driver.cuvidCreateVideoParser(&d->parser, &parser);
    }
    if (result == CUDA_SUCCESS) return true;
    why = "Starting the GPU's video parser failed: " + cuda_error(result);
    return false;
}

}  // namespace

// --------------------------------------------------------------------- API

// nvf_open_stream and nvf_open_keeping_chroma (`keeps_own`).
static void *open_stream(const Params *params, const StreamFormat *format, bool keeps_own, char *error,
                         int error_size) {
    if (!load_driver()) {
        copy_text(error, error_size, g_driver_error);
        return nullptr;
    }
    const Params &p = *params;
    const char *problem = params_problem(p, true);
    if (!problem && format->out_chroma != format->chroma && format->out_chroma != CHROMA_420)
        problem = "invalid decoder parameters";
    if (!problem && keeps_own && (format->chroma == CHROMA_420 || is_scaled(p)))
        problem = "only an unscaled 4:2:2 or 4:4:4 video's own chroma is kept";
    if (problem) {
        copy_text(error, error_size, problem);
        return nullptr;
    }
    Decoder *d = new Decoder();
    describe_output(d, p, *format, keeps_own);
    Filters filters;
    std::string why;
    if (!(make_filters(*d, filters, why) && start_cuda(d, why) && prepare_on_gpu(d, filters, why) &&
          start_parser(d, why))) {
        copy_text(error, error_size, why);
        d->failed = true;  // lets the kept context go (destroy): a CUDA step may have failed
        destroy(d);
        return nullptr;
    }
    return d;
}

// nvf_open for a video whose chroma `format` says, handed back as it is or
// 4:2:0: a decoder, or null with the reason in `error`.
NVF_API void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream(params, format, false, error, error_size);
}

// The same, the stream's own U and V kept beside the pictures handed back, for
// nvf_copy_own_planes and nvf_download_own_chroma.
NVF_API void *nvf_open_keeping_chroma(const Params *params, const StreamFormat *format, char *error,
                                      int error_size) {
    return open_stream(params, format, true, error, error_size);
}

// A decoder for one 4:2:0 video, or null with the reason in `error`.
NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    const StreamFormat format{};
    return nvf_open_stream(params, &format, error, error_size);
}

// Decodes one packet (a whole picture); its pictures reach nvf_pop in
// display order. Blocks while the pool is full. 0, or NVF_ERROR / NVF_ABORTED.
NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    CUVIDSOURCEDATAPACKET packet{};
    packet.flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
    packet.payload_size = static_cast<tcu_ulong>(size);
    packet.payload = data;
    packet.timestamp = pts;
    CUresult result;
    {
        ContextScope scope(d);
        result = g_driver.cuvidParseVideoData(d->parser, &packet);
    }
    if (result != CUDA_SUCCESS) d->check(result, "Parsing the video");
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

// The end of the video: the pictures still held for display come out, then
// nvf_pop reports the end.
NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        CUVIDSOURCEDATAPACKET packet{};
        packet.flags = CUVID_PKT_ENDOFSTREAM;
        CUresult result;
        {
            ContextScope scope(d);
            result = g_driver.cuvidParseVideoData(d->parser, &packet);
        }
        if (result != CUDA_SUCCESS) d->check(result, "Finishing the video");
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ended = true;
    d->changed.notify_all();
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

// The next picture: NVF_FRAME with its slot and timestamp, NVF_END,
// NVF_ERROR, NVF_ABORTED, or NVF_TIMEOUT after `timeout_ms` (< 0: no limit).
NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

bool Decoder::wait_for_output(CUstream stream, const char *what) {
    const Driver &cu = g_driver;
    CUevent event = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex);
        if (!spare_events.empty()) {
            event = spare_events.back();
            spare_events.pop_back();
        }
    }
    if (!event && !check(cu.cuEventCreate(&event, kOutputEventFlags), what)) return false;
    const bool ok = check(cu.cuEventRecord(event, stream), what) && check(cu.cuEventSynchronize(event), what);
    std::lock_guard<std::mutex> guard(mutex);
    spare_events.push_back(event);
    return ok;
}

// Copies a slot (frame_bytes, planes packed) into page-locked host memory,
// returning once it is there. 0 or NVF_ERROR.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    ContextScope scope(d);
    CUdeviceptr src = d->slot_address(slot);
    bool ok = d->check(cu.cuMemcpyDtoHAsync(host, src, d->frame_bytes, d->download_stream), "Copying a picture from the GPU")
              && d->wait_for_output(d->download_stream, "Copying a picture from the GPU");
    return ok ? 0 : NVF_ERROR;
}

// Copies a slot's luma plane into a pitched plane in GPU memory (a libvmaf
// picture), returning once it is there. 0 or NVF_ERROR.
NVF_API int nvf_copy_luma(void *handle, int slot, unsigned long long dst, long long dst_pitch) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    ContextScope scope(d);
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = d->slot_address(slot);
    copy.srcPitch = static_cast<size_t>(d->out_w) * (wide_out(d->params) ? 2 : 1);
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = static_cast<CUdeviceptr>(dst);
    copy.dstPitch = static_cast<size_t>(dst_pitch);
    copy.WidthInBytes = copy.srcPitch;
    copy.Height = d->out_h;
    bool ok = d->check(cu.cuMemcpy2DAsync(&copy, d->output_stream), "Copying a picture on the GPU")
              && d->wait_for_output(d->output_stream, "Copying a picture on the GPU");
    return ok ? 0 : NVF_ERROR;
}

// Page-locks `bytes` of host memory at `host` (any memory: a picture of
// libvmaf's, a buffer of the caller's), so that the GPU writes a download
// into it by itself instead of the driver copying it there on the CPU.
// 0, or the CUDA error; the memory is then still downloaded into, slower.
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!g_driver.cuMemHostRegister) return -1;
    ContextScope scope(d);
    return static_cast<int>(g_driver.cuMemHostRegister(host, static_cast<size_t>(bytes), 0));
}

NVF_API int nvf_unpin(void *handle, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!g_driver.cuMemHostUnregister) return -1;
    ContextScope scope(d);
    return static_cast<int>(g_driver.cuMemHostUnregister(host));
}

// Queues the copy of a slot's plane `plane` into device memory, the stream's own U or V where `own`.
static bool queue_plane_copy(Decoder *d, int slot, int plane, bool own, unsigned long long address, long long pitch) {
    const bool own_chroma = own && plane > 0;
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = d->slot_address(slot) + (own_chroma ? d->own_offset(plane) : d->plane_offset(plane));
    const size_t width = own_chroma ? d->own_width() : d->plane_width(plane);
    copy.srcPitch = width * (wide_out(d->params) ? 2 : 1);
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = static_cast<CUdeviceptr>(address);
    copy.dstPitch = static_cast<size_t>(pitch);
    copy.WidthInBytes = copy.srcPitch;
    copy.Height = own_chroma ? d->own_height() : d->plane_height(plane);
    return d->check(g_driver.cuMemcpy2DAsync(&copy, d->output_stream), "Copying a picture on the GPU");
}

// The slot's planes into device memory, the stream's own U and V where `own`.
static int copy_planes(Decoder *d, int slot, bool own, const unsigned long long *addresses, const long long *pitches) {
    ContextScope scope(d);
    const int planes = own ? 3 : d->planes();
    bool ok = true;
    for (int plane = 0; plane < planes && ok; plane++) {
        if (addresses[plane]) ok = queue_plane_copy(d, slot, plane, own, addresses[plane], pitches[plane]);
    }
    ok = ok && d->wait_for_output(d->output_stream, "Copying a picture on the GPU");
    return ok ? 0 : NVF_ERROR;
}

// The slot's planes into device memory (nvf_import's), each at its own
// address (0: not wanted), rows `pitches` apart, by the GPU.
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    return copy_planes(static_cast<Decoder *>(handle), slot, false, addresses, pitches);
}

// nvf_copy_planes with the stream's own U and V, where they are kept,
// whatever chroma is handed back.
NVF_API int nvf_copy_own_planes(void *handle, int slot, const unsigned long long *addresses,
                                const long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    return d->keeps_own ? copy_planes(d, slot, true, addresses, pitches) : NVF_ERROR;
}

// The stream's own U and V, where they are kept, into system memory, packed.
NVF_API int nvf_download_own_chroma(void *handle, int slot, void *u, void *v) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->keeps_own) return NVF_ERROR;
    ContextScope scope(d);
    const CUdeviceptr picture = d->slot_address(slot);
    bool ok = true;
    for (int plane = 1; plane < 3 && ok; plane++) {
        ok = d->check(g_driver.cuMemcpyDtoHAsync(plane == 1 ? u : v, picture + d->own_offset(plane),
                                                 d->own_plane_bytes(), d->download_stream),
                      "Copying a picture from the GPU");
    }
    ok = ok && d->wait_for_output(d->download_stream, "Copying a picture from the GPU");
    return ok ? 0 : NVF_ERROR;
}

// Copies a slot's planes (Y, U, V) each into its own pitched host plane (a
// libvmaf picture's), returning once they are there. A null plane is not
// copied. Returns 0 or NVF_ERROR.
NVF_API int nvf_download_planes(void *handle, int slot, void *const *planes, const long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    ContextScope scope(d);
    const size_t sample = wide_out(d->params) ? 2 : 1;
    const CUdeviceptr picture = d->slot_address(slot);
    bool ok = true;
    for (int plane = 0; plane < d->planes() && ok; plane++) {
        if (planes[plane]) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = picture + d->plane_offset(plane);
            copy.srcPitch = d->plane_width(plane) * sample;
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = planes[plane];
            copy.dstPitch = static_cast<size_t>(pitches[plane]);
            copy.WidthInBytes = copy.srcPitch;
            copy.Height = d->plane_height(plane);
            ok = d->check(cu.cuMemcpy2DAsync(&copy, d->download_stream), "Copying a picture from the GPU");
        }
    }
    ok = ok && d->wait_for_output(d->download_stream, "Copying a picture from the GPU");
    return ok ? 0 : NVF_ERROR;
}

namespace {

// An imported allocation, as nvf_import hands it out: the memory object and
// its mapping here, each of which CUDA wants released (nvf_unimport).
struct Imported {
    CUexternalMemory memory;
    CUdeviceptr address;
};

}  // namespace

// GPU memory another API allocated on this GPU (Vulkan's, by the Win32
// handle it exports; `dedicated` for an allocation of one buffer), as memory
// nvf_copy_luma copies pictures into. *device is its address here, and
// *memory what nvf_unimport takes. Returns 0, or the CUDA error (another
// GPU's memory, or a driver that cannot share it).
NVF_API int nvf_import(void *handle, void *win32_handle, unsigned long long bytes, int dedicated,
                       unsigned long long *device, void **memory) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    if (!cu.cuImportExternalMemory || !cu.cuExternalMemoryGetMappedBuffer || !cu.cuDestroyExternalMemory) return -1;
    ContextScope scope(d);
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC description{};
    description.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
    description.handle.win32.handle = win32_handle;
    description.size = bytes;
    description.flags = dedicated ? 1u : 0u;  // CUDA_EXTERNAL_MEMORY_DEDICATED
    CUexternalMemory imported = nullptr;
    CUresult result = cu.cuImportExternalMemory(&imported, &description);
    if (result != CUDA_SUCCESS) return static_cast<int>(result);
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer{};
    buffer.offset = 0;
    buffer.size = bytes;
    CUdeviceptr address = 0;
    result = cu.cuExternalMemoryGetMappedBuffer(&address, imported, &buffer);
    if (result != CUDA_SUCCESS) {
        cu.cuDestroyExternalMemory(imported);
        return static_cast<int>(result);
    }
    Imported *kept = new (std::nothrow) Imported{imported, address};
    if (!kept) {
        cu.cuMemFree(address);
        cu.cuDestroyExternalMemory(imported);
        return -1;
    }
    *device = address;
    *memory = kept;
    return 0;
}

// Releases what nvf_import imported: the mapping first (CUDA keeps a mapped
// buffer until it is freed with cuMemFree, even after its memory object is
// destroyed), then the memory object.
NVF_API void nvf_unimport(void *handle, void *memory) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!memory) return;
    const Imported *imported = static_cast<Imported *>(memory);
    {
        ContextScope scope(d);
        g_driver.cuMemFree(imported->address);
        g_driver.cuDestroyExternalMemory(imported->memory);
    }
    delete imported;
}

NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    std::lock_guard<std::mutex> guard(d->mutex);
    d->free_slots.push_back(slot);
    d->changed.notify_all();
}

// Ends every wait, now and later: nvf_push and nvf_pop return NVF_ABORTED.
NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

// Only once no other thread is in a call on this decoder.
NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API int nvf_failure_kind(void *handle) { return static_cast<Decoder *>(handle)->kind(); }

// Whether device `device`'s decoder can decode `codec` with ChromaFormat
// `chroma` at `bit_depth` and this size: 1, 0 where it says no, or -1 where it
// could not be asked (no driver, CUDA not starting), which a later try may
// answer; the reason in `error` for the last two.
NVF_API int nvf_supports_stream(int device, int codec, int bit_depth, int chroma, int width, int height, char *error,
                                int error_size) {
    if (!load_driver()) {
        copy_text(error, error_size, g_driver_error);
        return -1;
    }
    const Driver &cu = g_driver;
    CUdevice dev;
    CUcontext context;
    CUresult result = cu.cuDeviceGet(&dev, device);
    if (result == CUDA_SUCCESS) result = cu.cuDevicePrimaryCtxRetain(&context, dev);
    if (result != CUDA_SUCCESS) {
        copy_text(error, error_size, "CUDA could not start on the GPU: " + cuda_error(result));
        return -1;
    }
    CUVIDDECODECAPS caps{};
    caps.eCodecType = static_cast<cudaVideoCodec>(codec);
    caps.eChromaFormat = chroma_format(chroma);
    caps.nBitDepthMinus8 = bit_depth - 8;
    result = cu.cuCtxPushCurrent(context);
    if (result == CUDA_SUCCESS) {
        result = cu.cuvidGetDecoderCaps(&caps);
        CUcontext ignored;
        cu.cuCtxPopCurrent(&ignored);
    }
    cu.cuDevicePrimaryCtxRelease(dev);
    if (result != CUDA_SUCCESS) {
        copy_text(error, error_size, "Asking the GPU's decoder what it supports failed: " + cuda_error(result));
        return -1;
    }
    if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1 << surface_format(bit_depth, chroma)))) {
        copy_text(error, error_size, "this GPU's decoder does not decode this codec at this bit depth and chroma");
        return 0;
    }
    if (static_cast<unsigned>(width) > caps.nMaxWidth || static_cast<unsigned>(height) > caps.nMaxHeight
        || width < caps.nMinWidth || height < caps.nMinHeight) {
        copy_text(error, error_size, "this GPU's decoder does not decode pictures of this size");
        return 0;
    }
    keep_context(dev);  // a decoder opens on it next
    return 1;
}

// nvf_supports_stream for 4:2:0 video.
NVF_API int nvf_supports_or_unknown(int device, int codec, int bit_depth, int width, int height, char *error,
                                    int error_size) {
    return nvf_supports_stream(device, codec, bit_depth, CHROMA_420, width, height, error, error_size);
}

// The same: 1, or 0 with the reason in `error`.
NVF_API int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    return nvf_supports_or_unknown(device, codec, bit_depth, width, height, error, error_size) == 1;
}

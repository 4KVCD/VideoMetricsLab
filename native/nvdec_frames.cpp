// nvdec_frames: NVIDIA NVDEC hardware video decoder that keeps decoded pictures in GPU memory,
// cropped and formatted directly for GPU metrics without CPU copies or conversions.
//
// Packets demuxed by FFmpeg (cpp/core/src/gpu_frames.cpp) are fed to nvcuvid's parser and NVDEC
// decoder. Each display-order frame is converted on the GPU from NVDEC's surface format (NV12/P016
// for 4:2:0, NV16/P216 for 4:2:2, planar 4:4:4) into a tightly packed Y/U/V slot in a GPU pool.
// From there, GPU copy engines transfer slots into page-locked host memory (nvf_download) or into
// GPU metric buffers (nvf_copy_luma / nvf_copy_planes).
//
// Conversions are bit-exact with FFmpeg (P016's top-aligned 10-bit samples are shifted right by 6
// for yuv420p10le). GPU scaling (scale/scale_filter.h) and 4:2:2/4:4:4-to-4:2:0 chroma downsampling
// (make_420_chroma) also match FFmpeg's swscale output sample-for-sample.
//
// Runs on the device's primary CUDA context so memory is shared with Vship and libvmaf. Dynamically
// loads nvcuda.dll and nvcuvid.dll at runtime. Kernels (nvdec_kernels_ptx.h) target sm_30 / PTX ISA
// 6.0 for broad GPU compatibility across all CUDA 9+ drivers.
//
// Threading: nvf_push and nvf_finish run on one thread (which also drives parser callbacks and
// conversion kernels); nvf_pop, nvf_download, nvf_copy_*, and nvf_release run on consumer threads;
// nvf_abort may be called from any thread.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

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

#ifdef _WIN32
using DriverModule = HMODULE;
void* driver_symbol(DriverModule module, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(module, name));
}
#else
using DriverModule = void*;
void* driver_symbol(DriverModule module, const char* name) { return dlsym(module, name); }
#endif

struct Driver {
    DriverModule cuda = nullptr, cuvid = nullptr;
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
    // Optional zero-copy handover APIs (nvf_pin, nvf_import); nullptr if unsupported by driver.
    tcuDeviceGetUuid *cuDeviceGetUuid = nullptr;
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
bool load_symbol(DriverModule module, T *&target, const char *name) {
    target = reinterpret_cast<T *>(driver_symbol(module, name));
    if (!target) g_driver_error = std::string("the NVIDIA driver has no ") + name;
    return target != nullptr;
}

bool load_driver() {
    std::lock_guard<std::mutex> lock(g_driver_lock);
    if (g_driver_loaded) return true;
    if (!g_driver_error.empty()) return false;
    Driver &d = g_driver;
#ifdef _WIN32
    d.cuda = LoadLibraryW(L"nvcuda.dll");
    if (!d.cuda) { g_driver_error = "nvcuda.dll (the NVIDIA driver's CUDA library) is not installed"; return false; }
    d.cuvid = LoadLibraryW(L"nvcuvid.dll");
    if (!d.cuvid) { g_driver_error = "nvcuvid.dll (the NVIDIA driver's video decoder library) is not installed"; return false; }
#else
    // Retain both handles for the lifetime of the process-wide driver table.
    d.cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!d.cuda) { g_driver_error = dlerror(); return false; }
    d.cuvid = dlopen("libnvcuvid.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!d.cuvid) { g_driver_error = dlerror(); return false; }
#endif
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
    auto optional = [&](const char *name) { return driver_symbol(d.cuda, name); };
    d.cuDeviceGetUuid = reinterpret_cast<tcuDeviceGetUuid *>(optional("cuDeviceGetUuid"));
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

// ------------------------------------------------------- retained CUDA context
//
// Retaining a GPU's primary CUDA context takes 55-90 ms when created cold. Once nvf_supports
// succeeds, we hold one process-wide reference so subsequent capability checks and decoder opens
// reuse the live context. Released on process exit, or immediately if a decoder fails (in case a
// CUDA error poisoned the context).

std::mutex g_kept_lock;
std::vector<CUdevice> g_kept;  // Devices whose primary context is held process-wide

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
    StreamFormat format{};  // Input/output chroma (4:2:0 unless opened via nvf_open_stream)
    bool keeps_own = false; // If true, stores native U/V after the output picture in each slot
    Info info{};
    std::vector<unsigned char> extradata;
    CUdevice device = 0;
    CUcontext context = nullptr;
    bool retained = false;
    CUstream decode_stream = nullptr, output_stream = nullptr;
    // Separate stream for host downloads (nvf_download, nvf_download_planes) so CPU metric
    // downloads do not serialize behind GPU metric copies on output_stream.
    CUstream download_stream = nullptr;
    CUevent decode_event = nullptr;
    // Pool of reusable blocking-sync events for concurrent consumer copies (guarded by mutex).
    std::vector<CUevent> spare_events;
    CUmodule module = nullptr;
    CUfunction plane8 = nullptr, plane16 = nullptr, hpass = nullptr, vpass = nullptr, widen8 = nullptr;
    // Scaling filter tables in GPU memory. Two-step scaling scales crop -> via_w x via_h (steps[0])
    // and then via_w x via_h -> output (steps[1]).
    struct DeviceFilter {
        CUdeviceptr starts = 0, weights = 0;
        unsigned taps = 0;
    };
    struct StepFilters {
        DeviceFilter luma_h, luma_v, chroma_h, chroma_v;
    } steps[2];
    DeviceFilter halver_h, halver_v;  // Filters for 4:2:2/4:4:4 -> 4:2:0 chroma downsampling
    CUdeviceptr scratch = 0;
    CUdeviceptr via = 0;   // Intermediate picture buffer for two-step scaling
    CUdeviceptr made = 0;  // Temporary 4:2:0 chroma buffer when downsampling before scaling
    int out_w = 0, out_h = 0;
    CUvideoctxlock lock = nullptr;
    CUvideoparser parser = nullptr;
    CUvideodecoder decoder = nullptr;
    CUdeviceptr pool = 0;
    CUdeviceptr borrowed[2]{};
    bool shared_output = false;
    size_t frame_bytes = 0;  // Output picture size in bytes
    size_t slot_bytes = 0;   // frame_bytes plus native U/V storage when keeps_own is true
    int bytes_per_sample = 1;
    int surface_height = 0;

    std::deque<int> free_slots;

    // True when 4:2:2 or 4:4:4 chroma must be downsampled to 4:2:0.
    bool makes_chroma() const { return !params.luma_only && format.out_chroma != format.chroma; }
    int planes() const { return params.luma_only ? 1 : 3; }
    // Output plane geometry and byte offset within a slot (0 = Y, 1 = U, 2 = V).
    int plane_width(int plane) const { return plane ? chroma_columns(out_w, format.out_chroma) : out_w; }
    int plane_height(int plane) const { return plane ? chroma_rows(out_h, format.out_chroma) : out_h; }
    size_t plane_bytes(int plane) const {
        return static_cast<size_t>(plane_width(plane)) * plane_height(plane) * (wide_out(params) ? 2 : 1);
    }
    size_t plane_offset(int plane) const { return plane ? plane_bytes(0) + (plane - 1) * plane_bytes(1) : 0; }
    CUdeviceptr slot_address(int slot) const {
        return pool ? pool + static_cast<size_t>(slot) * slot_bytes : borrowed[slot];
    }

    // Native-chroma U/V geometry and byte offset within a slot when keeps_own is true.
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

    // Records and synchronizes a per-call event on `stream`. Caller must have the CUDA context current.
    bool wait_for_output(CUstream stream, const char *what);
};

// RAII guard pushing the decoder's CUDA context onto the calling thread.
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

// Checks a mid-stream sequence header against the initial format. Any change in display size,
// coded size, bit depth, chroma, or scan type fails the GPU decoder so software decoding handles
// it (size changes trigger per-frame scaling in size_changes.h). Returns std::nullopt if unchanged.
// Called only on the parser thread.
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

// Records the initial sequence header's format in d->info for mid-stream change detection.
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

// Maps ChromaFormat to NVIDIA's cudaVideoChromaFormat enum.
cudaVideoChromaFormat chroma_format(int chroma) {
    return chroma == CHROMA_444   ? cudaVideoChromaFormat_444
           : chroma == CHROMA_422 ? cudaVideoChromaFormat_422
                                  : cudaVideoChromaFormat_420;
}

// Validates the initial sequence header against `d`'s expected parameters; returns Failure if unsupported.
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
    // Only right/bottom display cropping is supported; non-zero left/top offsets and odd coded
    // dimensions (which NVDEC scales to even target sizes) fall back to FFmpeg.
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

// Selects the NVDEC output surface format (16-bit container for bit depth > 8).
cudaVideoSurfaceFormat surface_format(int depth, int chroma) {
    if (chroma == CHROMA_444) return depth > 8 ? cudaVideoSurfaceFormat_YUV444_16Bit : cudaVideoSurfaceFormat_YUV444;
    if (chroma == CHROMA_422) return depth > 8 ? cudaVideoSurfaceFormat_P216 : cudaVideoSurfaceFormat_NV16;
    return depth > 8 ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;
}

// Checks hardware decoder capabilities for `format`; fails `d` and returns false if unsupported.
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

// Creates the NVDEC decoder at full coded size with surfaces for references, display delay, and
// conversion. Returns the decode surface count, or 0 on failure.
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

// Parser sequence callback: creates the decoder on the first header and validates subsequent ones.
// Returns the decode surface count, or 0 on failure.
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
    record_format(d, *format, depth);  // Record even if rejected below so info is available to callers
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
    // Disable AV1 film grain synthesis when requested so raw reconstructed frames are output.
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

// Descriptor for reading a w x h plane in GPU memory: row stride (`pitch`), pixel stride (`step`),
// 16-bit flag (`wide`), right shift (`shift`), and optional 8->16 widening (`widen`).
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

// Describes the cropped Y, U, and V planes inside an NVDEC surface (interleaved UV for 4:2:0/4:2:2,
// separate planes for 4:4:4; 10-bit samples are top-aligned in 16 bits).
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

// Builds a PlaneInput for a tightly packed intermediate plane produced by this decoder (low-bit aligned).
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

// Runs horizontal and vertical scaling kernels on one plane into `dst` (ow x oh, packed,
// 16-bit output shifted left by `out_shift`).
bool scale(Decoder *d, const PlaneInput &in, CUdeviceptr dst, unsigned ow, unsigned oh, unsigned out_shift,
           const Decoder::DeviceFilter &fh, const Decoder::DeviceFilter &fv, int simd) {
    PlaneInput src = in;  // Copy so kernel argument pointers can take addresses
    unsigned out_wide = wide_out(d->params);
    unsigned row_shift = out_wide ? 9 : 7;  // Shift to swscale's 15-bit intermediate precision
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

// Left shift for output samples: 6 for P016 layout (Params::shift == 0 on >8-bit), else 0.
unsigned out_shift_of(const Params &p) { return p.bit_depth > 8 && p.shift == 0 ? 6 : 0; }

// Scales all active planes of `in` by one step into `dst` (ow x oh, tightly packed).
// Widened 8-bit inputs are widened before scaling to match FFmpeg's format+scale filter order.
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

// Scales `in` to `dst` in one step, or two steps via d->via (low-bit aligned between steps,
// matching FFmpeg's chained scale filters).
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

// Downsamples 4:2:2 or 4:4:4 chroma from `in` to packed 4:2:0 U/V at `dst` using swscale's bicubic
// filter (bit-exact with FFmpeg's format filter and the software decoder's make_420_chroma).
bool make_420_chroma(Decoder *d, const PictureInput &in, CUdeviceptr dst, unsigned out_shift) {
    const Params &p = d->params;
    const unsigned w = chroma_columns(p.crop_w, CHROMA_420), h = chroma_rows(p.crop_h, CHROMA_420);
    const size_t plane_bytes = static_cast<size_t>(w) * h * (wide_out(p) ? 2 : 1);
    const int simd = simd_rows(p, p.crop_h, true);
    return scale(d, in.plane[1], dst, w, h, out_shift, d->halver_h, d->halver_v, simd)
           && scale(d, in.plane[2], dst + plane_bytes, w, h, out_shift, d->halver_h, d->halver_v, simd);
}

// Copies one decoded plane into packed `dst`, shifting 10-bit samples or widening 8-bit to 16-bit.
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

// Converts an NVDEC surface into slot memory at `dst`: crops, optionally downsamples chroma to
// 4:2:0, and optionally scales.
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
        // Fail on corrupt frames so decoding falls back to FFmpeg's error concealment.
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
    // Wait for conversion kernels to finish reading `surface` before unmapping it.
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
    return 0;  // Operating point 0, matching FFmpeg's default AV1 layer selection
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
        // Drop process-wide context ref first if failed, so the release below tears down a poisoned context.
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

// Populates decoder output geometry, byte sizes, and extradata from `p` and `format`.
void describe_output(Decoder *d, const Params &p, const StreamFormat &format, bool keeps_own) {
    d->params = p;
    d->format = format;
    d->keeps_own = keeps_own;
    if (p.extradata && p.extradata_size > 0) d->extradata.assign(p.extradata, p.extradata + p.extradata_size);
    d->params.extradata = nullptr;
    d->bytes_per_sample = p.bit_depth > 8 ? 2 : 1;  // Input surface sample size
    d->out_w = out_width(p);
    d->out_h = out_height(p);
    d->frame_bytes = frame_bytes(p, format.out_chroma);
    d->slot_bytes = d->frame_bytes + (d->keeps_own ? 2 * d->own_plane_bytes() : 0);
}

// Host-side filter tables and maximum scratch size (in int16 samples) needed for GPU scaling/downsampling.
struct Filters {
    std::vector<std::vector<Filter>> steps;  // Per scaling step: {luma_h, luma_v, chroma_h, chroma_v}
    std::vector<Filter> halver;              // 4:2:0 chroma downsampling: {h, v}
    size_t scratch_samples = 0;

    bool any() const { return !steps.empty() || !halver.empty(); }
};

// Computes filter tables for chroma downsampling and scaling (one or two steps).
// Returns false with `why` if a downscale ratio exceeds single-step filter tap limits.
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

// Retains the target GPU's primary CUDA context. Returns false with `why` on failure.
bool start_cuda(Decoder *d, std::string &why) {
    const Driver &cu = g_driver;
    CUresult result = cu.cuDeviceGet(&d->device, d->params.device);
    if (result != CUDA_SUCCESS) {
        why = "no CUDA device " + std::to_string(d->params.device) + ": " + cuda_error(result);
        return false;
    }
    // Prefer blocking sync so GPU waits sleep instead of spinning a CPU core. Ignored if the
    // primary context is already active with different flags; our events use blocking sync either way.
    cu.cuDevicePrimaryCtxSetFlags(d->device, CU_CTX_SCHED_BLOCKING_SYNC);
    result = cu.cuDevicePrimaryCtxRetain(&d->context, d->device);
    if (result != CUDA_SUCCESS) {
        why = "CUDA could not start on the GPU: " + cuda_error(result);
        return false;
    }
    d->retained = true;
    return true;
}

// Creates CUDA streams (decode, GPU copy, host download) and initial sync events.
// Caller must have the CUDA context current.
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

// Loads the PTX conversion and scaling kernels (kKernels). Caller must have the CUDA context current.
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

// Uploads one filter's start indices and weights to GPU memory.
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

// Uploads scaling/downsampling filters and allocates intermediate GPU buffers (`scratch`, `via`, `made`).
// Caller must have the CUDA context current.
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
        const int chroma = d->format.out_chroma;  // Same chroma layout as output pictures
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

// Allocates the GPU output frame pool and marks all slots free. Caller must have the CUDA context current.
CUresult allocate_pool(Decoder *d) {
    const CUresult result = d->shared_output ? CUDA_SUCCESS : g_driver.cuMemAlloc(&d->pool, d->slot_bytes * d->params.pool);
    if (result == CUDA_SUCCESS) {
        for (int slot = 0; slot < d->params.pool; slot++) d->free_slots.push_back(slot);
    }
    return result;
}

// Initializes all GPU-side resources for the decoder; sets `why` on failure.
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

// Creates the nvcuvid video parser with callbacks and optional sequence header extradata.
bool start_parser(Decoder *d, std::string &why) {
    CUVIDEOFORMATEX extension{};
    CUVIDPARSERPARAMS parser{};
    parser.CodecType = static_cast<cudaVideoCodec>(d->params.codec);
    parser.ulMaxNumDecodeSurfaces = 1;  // Overridden by on_sequence's return value
    parser.ulClockRate = 0;
    parser.ulMaxDisplayDelay = 4;       // Pipeline decode ahead of display, matching FFmpeg cuvid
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

// Shared implementation for nvf_open_stream and nvf_open_keeping_chroma (`keeps_own`).
static void *open_stream(const Params *params, const StreamFormat *format, bool keeps_own, char *error,
                         int error_size, bool shared = false) {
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
    d->shared_output = shared;
    describe_output(d, p, *format, keeps_own);
    Filters filters;
    std::string why;
    if (!(make_filters(*d, filters, why) && start_cuda(d, why) && prepare_on_gpu(d, filters, why) &&
          start_parser(d, why))) {
        copy_text(error, error_size, why);
        d->failed = true;  // Release the kept CUDA context in destroy() in case a CUDA call poisoned it
        destroy(d);
        return nullptr;
    }
    return d;
}

// A shared-pool open does not allocate private output pictures.
NVF_API void *nvf_open_slots(const Params *params, char *error, int error_size) {
    const StreamFormat format{};
    return open_stream(params, &format, false, error, error_size, true);
}

// Bind the output pool before feeding starts. The conversion
// still reads the decode surface exactly once. No codec reference is shared.
NVF_API int nvf_output_slots(void *handle, unsigned long long first, unsigned long long second,
                             unsigned long long bytes) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d || !first || !second || first == second || !d->shared_output || d->borrowed[0] || d->params.pool != 2 ||
        d->free_slots.size() != 2 || d->keeps_own || bytes != d->slot_bytes)
        return NVF_ERROR;
    d->borrowed[0] = first;
    d->borrowed[1] = second;
    return 0;
}

// Opens a decoder for the chroma specified in `format` (native or downsampled to 4:2:0).
NVF_API void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream(params, format, false, error, error_size);
}

// Like nvf_open_stream, but also retains native U/V planes in each slot for nvf_copy_own_planes
// and nvf_download_own_chroma.
NVF_API void *nvf_open_keeping_chroma(const Params *params, const StreamFormat *format, char *error,
                                      int error_size) {
    return open_stream(params, format, true, error, error_size);
}

// Opens a 4:2:0 decoder, or returns nullptr with the reason in `error`.
NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    const StreamFormat format{};
    return nvf_open_stream(params, &format, error, error_size);
}

// Decodes one picture packet; decoded frames reach nvf_pop in display order.
// Blocks while the slot pool is full. Returns 0, NVF_ERROR, or NVF_ABORTED.
NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (const int reason = d->status()) return reason;
    if (d->shared_output && !d->borrowed[0]) return NVF_ERROR;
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
    return d->status();
}

// Signals end of stream to flush buffered display frames, then marks EOF for nvf_pop.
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
    return d->finish();
}

// Pops the next decoded frame: returns NVF_FRAME, NVF_END, NVF_ERROR, NVF_ABORTED, or NVF_TIMEOUT.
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

// Copies a slot (frame_bytes, packed planes) into host memory (DMA if page-locked) and waits.
// Returns 0 or NVF_ERROR.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    ContextScope scope(d);
    CUdeviceptr src = d->slot_address(slot);
    bool ok = d->check(cu.cuMemcpyDtoHAsync(host, src, d->frame_bytes, d->download_stream), "Copying a picture from the GPU")
              && d->wait_for_output(d->download_stream, "Copying a picture from the GPU");
    return ok ? 0 : NVF_ERROR;
}

// Copies a slot's luma plane into a pitched GPU buffer (e.g. libvmaf) and waits. Returns 0 or NVF_ERROR.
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

// Page-locks `bytes` at `host` for direct GPU DMA during nvf_download.
// Returns 0 or a CUDA error (downloads still work without pinning, just slower).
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

// Queues a 2D device-to-device copy of `plane` (or native U/V when `own` is true).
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

// Copies non-zero target planes from `slot` into device memory and waits (native U/V if `own`).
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

// Copies a slot's output planes into imported device memory (0 address skips a plane) and waits.
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    return copy_planes(static_cast<Decoder *>(handle), slot, false, addresses, pitches);
}

// Like nvf_copy_planes, using the retained native U/V planes when opened with nvf_open_keeping_chroma.
NVF_API int nvf_copy_own_planes(void *handle, int slot, const unsigned long long *addresses,
                                const long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    return d->keeps_own ? copy_planes(d, slot, true, addresses, pitches) : NVF_ERROR;
}

// Downloads retained native U and V planes into tightly packed host buffers and waits.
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

// Copies a slot's non-null planes (Y, U, V) into pitched host buffers and waits. Returns 0 or NVF_ERROR.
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

// Tracks an imported external memory handle and its mapped CUDA device pointer for nvf_unimport.
struct Imported {
    CUexternalMemory memory;
    CUdeviceptr address;
};

}  // namespace

// Imports external GPU memory (e.g. exported Vulkan Win32 handle) as a CUDA device pointer for
// nvf_copy_*. Outputs the device pointer in *device and an opaque release handle in *memory.
// Returns 0 on success, -1 if unsupported, or a CUDA error code.
NVF_API int nvf_import(void *handle, void *win32_handle, unsigned long long bytes, int dedicated,
                       unsigned long long *device, void **memory) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    if (!cu.cuImportExternalMemory || !cu.cuExternalMemoryGetMappedBuffer || !cu.cuDestroyExternalMemory) return -1;
    ContextScope scope(d);
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC description{};
#ifndef _WIN32
    // CUDA owns a successful import. The scorer closes the original.
    description.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    description.handle.fd = dup(static_cast<int>(reinterpret_cast<intptr_t>(win32_handle)));
    if (description.handle.fd < 0) return -1;
#else
    description.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
    description.handle.win32.handle = win32_handle;
#endif
    description.size = bytes;
    description.flags = dedicated ? 1u : 0u;  // CUDA_EXTERNAL_MEMORY_DEDICATED
    CUexternalMemory imported = nullptr;
    CUresult result = cu.cuImportExternalMemory(&imported, &description);
#ifndef _WIN32
    if (result != CUDA_SUCCESS) close(description.handle.fd);
#endif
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

#ifdef __linux__
// A CUDA ordinal need not identify the same GPU as a Vulkan ordinal.
NVF_API int nvf_import_vulkan(void *handle, void *fd, unsigned long long bytes, unsigned,
                              const unsigned char *uuid, const unsigned char *,
                              unsigned long long *address, void **memory) {
    CUuuid own{};
    if (!g_driver.cuDeviceGetUuid || !uuid ||
        g_driver.cuDeviceGetUuid(&own, static_cast<Decoder *>(handle)->device) != CUDA_SUCCESS ||
        std::memcmp(&own, uuid, sizeof own) != 0) return -4;
    return nvf_import(handle, fd, bytes, 1, address, memory);
}
#endif

// Releases imported external memory: frees the mapped pointer first (required by CUDA), then destroys the object.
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

// Wakes all waiters and marks the decoder aborted; nvf_push and nvf_pop return NVF_ABORTED.
NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

// Caller must ensure no other thread is inside a decoder call.
NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API int nvf_failure_kind(void *handle) { return static_cast<Decoder *>(handle)->kind(); }

// Queries NVDEC support on `device` for `codec`, `chroma`, `bit_depth`, and resolution.
// Returns 1 if supported, 0 if unsupported, or -1 if the driver/CUDA could not be queried.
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
    keep_context(dev);  // Keep primary context alive for the decoder open that typically follows
    return 1;
}

// Convenience wrapper for 4:2:0 streams returning 1, 0, or -1.
NVF_API int nvf_supports_or_unknown(int device, int codec, int bit_depth, int width, int height, char *error,
                                    int error_size) {
    return nvf_supports_stream(device, codec, bit_depth, CHROMA_420, width, height, error, error_size);
}

// Convenience wrapper for 4:2:0 streams returning 1 if supported, 0 otherwise.
NVF_API int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    return nvf_supports_or_unknown(device, codec, bit_depth, width, height, error, error_size) == 1;
}

// nvdec_frames: decodes a video on an NVIDIA GPU (NVDEC) and hands back its
// pictures in GPU memory, cropped and laid out as the GPU metrics read them,
// without a copy through system memory or a CPU conversion.
//
// The app feeds it the compressed packets (FFmpeg copies the stream out of
// its container: cpp/core/src/gpu_frames.cpp) with their timestamps. NVIDIA's
// parser (nvcuvid) finds the pictures in them, the decoder decodes them, and
// each picture, in display order, is converted by a small kernel from the
// decoder's NV12/P016 surface into a slot of a pool in GPU memory: the luma,
// then the U and V planes, each packed (pitch = width). From there a slot is
// copied, by the GPU's copy engines, into a page-locked buffer of Vship's
// (nvf_download) or into a libvmaf picture on the GPU (nvf_copy_luma).
//
// The conversions are exact: the samples are moved, never computed, except
// for a right shift by 6 that turns P016's 10-bit samples (in the top bits)
// into the low-bit layout of yuv420p10le, which is what FFmpeg's own
// conversion does (checked frame by frame against FFmpeg). A picture scaled
// here is FFmpeg's scale filter's to the sample too (scale/scale_filter.h).
//
// Everything runs in the device's primary CUDA context: Vship (CUDA runtime)
// and libvmaf use that one too, so their memory and this pool are one address
// space. nvcuda.dll and nvcuvid.dll come with the NVIDIA driver and are
// loaded at run time; this library links neither. The kernels are PTX for
// sm_30 at PTX ISA 6.0, which every driver since CUDA 9 compiles for whatever
// GPU it runs on. The CUDA toolkit's compiler targets only Turing and newer
// GPUs, while NVDEC goes back much further.
//
// Threads: nvf_push (and nvf_finish) from one thread, which also runs the
// parser's callbacks and so the conversions; nvf_pop / nvf_download /
// nvf_copy_luma / nvf_release from another; nvf_abort from any.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <condition_variable>
#include <cstdarg>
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

// ----------------------------------------------------------------- kernels

// One thread per output sample: dst[y][x] = src[y * src_pitch + x * src_step]
// (bytes), and for 16-bit samples shifted right by `shift`. U and V are two
// launches over the interleaved chroma plane, src_step 2 samples apart.
//
// Scaling (scale_filter.h) is swscale's two passes, in its integer
// arithmetic: hpass filters each input row into its 15-bit intermediate at
// the output width (taps from starts[x], 16-bit weights[x * taps + k], edges
// repeated; 16-bit samples shifted right by in_shift first, 8-bit ones
// widened first if asked; the sum shifted right by `shift` and capped at
// 32767), vpass filters those down each column to the output height as
// column_sample does (10-bit; or 8-bit, rows below simd_rows as swscale's
// SSE/AVX code, the rest as its C code), clamps and shifts left by
// out_shift. widen8 makes an 8-bit plane 16-bit as FFmpeg does: v << 2, with
// the top bits repeated if asked.
const char kKernels[] = R"PTX(
.version 6.0
.target sm_30
.address_size 64

.visible .entry plane8(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height)
{
    .reg .pred %p<3>;
    .reg .b16 %rs<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra PLANE8_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u8 %rs1, [%rd5];
    mul.wide.u32 %rd6, %r8, %r13;
    cvt.u64.u32 %rd7, %r4;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u8 [%rd8], %rs1;
PLANE8_DONE:
    ret;
}

.visible .entry plane16(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_shift)
{
    .reg .pred %p<3>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra PLANE16_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    ld.param.u32 %r14, [p_shift];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u16 %rs1, [%rd5];
    shr.u16 %rs2, %rs1, %r14;
    mul.wide.u32 %rd6, %r8, %r13;
    mul.wide.u32 %rd7, %r4, 2;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u16 [%rd8], %rs2;
PLANE16_DONE:
    ret;
}

.visible .entry hpass(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step, .param .u32 p_wide, .param .u32 p_in_shift,
    .param .u32 p_src_w, .param .u64 p_dst, .param .u32 p_dst_pitch, .param .u32 p_width, .param .u32 p_height,
    .param .u64 p_starts, .param .u64 p_weights, .param .u32 p_taps, .param .u32 p_widen, .param .u32 p_shift)
{
    .reg .pred %p<8>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<20>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ntid.y;
    mov.u32 %r3, %tid.y;
    mad.lo.s32 %r5, %r1, %r2, %r3;
    ld.param.u32 %r6, [p_width];
    ld.param.u32 %r7, [p_height];
    setp.ge.u32 %p1, %r4, %r6;
    setp.ge.u32 %p2, %r5, %r7;
    or.pred %p1, %p1, %p2;
    @%p1 bra HPASS_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r8, [p_src_pitch];
    ld.param.u32 %r9, [p_src_step];
    ld.param.u32 %r10, [p_wide];
    ld.param.u32 %r11, [p_in_shift];
    ld.param.u32 %r12, [p_src_w];
    ld.param.u64 %rd2, [p_starts];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u32 %r13, [p_taps];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;
    mul.wide.u32 %rd4, %r5, %r8;
    add.s64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r4, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.s32 %r14, [%rd7];
    mul.lo.s32 %r15, %r4, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.s64 %rd9, %rd3, %rd8;
    sub.s32 %r16, %r12, 1;
    setp.ne.u32 %p3, %r10, 0;
    ld.param.u32 %r21, [p_widen];
    setp.ne.u32 %p5, %r21, 0;
    setp.eq.u32 %p6, %r21, 2;
    mov.u32 %r23, 0;
    mov.u32 %r17, 0;
HPASS_LOOP:
    setp.ge.u32 %p4, %r17, %r13;
    @%p4 bra HPASS_STORE;
    add.s32 %r18, %r14, %r17;
    max.s32 %r18, %r18, 0;
    min.s32 %r18, %r18, %r16;
    mul.wide.s32 %rd10, %r18, %r9;
    add.s64 %rd11, %rd5, %rd10;
    @%p3 bra HPASS_WIDE;
    ld.global.u8 %rs1, [%rd11];
    cvt.u32.u16 %r19, %rs1;
    @!%p5 bra HPASS_ADD;
    shl.b32 %r24, %r19, 2;
    shr.u32 %r25, %r19, 6;
    @%p6 or.b32 %r24, %r24, %r25;
    mov.b32 %r19, %r24;
    bra HPASS_ADD;
HPASS_WIDE:
    ld.global.u16 %rs1, [%rd11];
    cvt.u32.u16 %r19, %rs1;
    shr.u32 %r19, %r19, %r11;
HPASS_ADD:
    mul.wide.u32 %rd12, %r17, 2;
    add.s64 %rd13, %rd9, %rd12;
    ld.global.s16 %rs2, [%rd13];
    cvt.s32.s16 %r20, %rs2;
    mad.lo.s32 %r23, %r20, %r19, %r23;
    add.u32 %r17, %r17, 1;
    bra HPASS_LOOP;
HPASS_STORE:
    ld.param.u32 %r22, [p_shift];
    shr.s32 %r23, %r23, %r22;
    min.s32 %r23, %r23, 32767;
    cvt.u16.u32 %rs1, %r23;
    ld.param.u64 %rd14, [p_dst];
    ld.param.u32 %r20, [p_dst_pitch];
    cvta.to.global.u64 %rd14, %rd14;
    mul.wide.u32 %rd15, %r5, %r20;
    add.s64 %rd16, %rd14, %rd15;
    mul.wide.u32 %rd17, %r4, 2;
    add.s64 %rd16, %rd16, %rd17;
    st.global.u16 [%rd16], %rs1;
HPASS_DONE:
    ret;
}

.visible .entry vpass(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_h, .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_wide, .param .u32 p_out_shift, .param .u32 p_simd_rows,
    .param .u32 p_width, .param .u32 p_height, .param .u64 p_starts, .param .u64 p_weights, .param .u32 p_taps)
{
    .reg .pred %p<10>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<20>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ntid.y;
    mov.u32 %r3, %tid.y;
    mad.lo.s32 %r5, %r1, %r2, %r3;
    ld.param.u32 %r6, [p_width];
    ld.param.u32 %r7, [p_height];
    setp.ge.u32 %p1, %r4, %r6;
    setp.ge.u32 %p2, %r5, %r7;
    or.pred %p1, %p1, %p2;
    @%p1 bra VPASS_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r8, [p_src_pitch];
    ld.param.u32 %r9, [p_src_h];
    ld.param.u64 %rd2, [p_starts];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u32 %r13, [p_taps];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;
    mul.wide.u32 %rd4, %r4, 2;
    add.s64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r5, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.s32 %r14, [%rd7];
    mul.lo.s32 %r15, %r5, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.s64 %rd9, %rd3, %rd8;
    sub.s32 %r16, %r9, 1;
    ld.param.u32 %r22, [p_wide];
    ld.param.u32 %r23, [p_simd_rows];
    setp.ne.u32 %p5, %r22, 0;
    // %p6: this row is swscale's SSE/AVX sum (8-bit, more than one tap,
    // above the last rows), which starts from its rounding and adds each
    // product's top 16 bits; otherwise the C code's sum from its rounding.
    setp.eq.u32 %p7, %r22, 0;
    setp.gt.and.u32 %p8, %r13, 1, %p7;
    setp.lt.and.s32 %p6, %r5, %r23, %p8;
    selp.u32 %r24, 65536, 262144, %p5;
    sub.s32 %r25, %r13, 1;
    shl.b32 %r25, %r25, 3;
    add.s32 %r25, %r25, 64;
    shr.s32 %r25, %r25, 4;
    selp.u32 %r24, %r25, %r24, %p6;
    mov.u32 %r17, 0;
VPASS_LOOP:
    setp.ge.u32 %p4, %r17, %r13;
    @%p4 bra VPASS_STORE;
    add.s32 %r18, %r14, %r17;
    max.s32 %r18, %r18, 0;
    min.s32 %r18, %r18, %r16;
    mul.wide.s32 %rd10, %r18, %r8;
    add.s64 %rd11, %rd5, %rd10;
    ld.global.s16 %rs1, [%rd11];
    cvt.s32.s16 %r19, %rs1;
    mul.wide.u32 %rd12, %r17, 2;
    add.s64 %rd13, %rd9, %rd12;
    ld.global.s16 %rs2, [%rd13];
    cvt.s32.s16 %r20, %rs2;
    mul.lo.s32 %r21, %r20, %r19;
    @%p6 shr.s32 %r21, %r21, 16;
    add.s32 %r24, %r24, %r21;
    add.u32 %r17, %r17, 1;
    bra VPASS_LOOP;
VPASS_STORE:
    // 10-bit: >> 17; 8-bit C: >> 19; 8-bit SSE/AVX: the 16-bit sum >> 3.
    @%p6 shl.b32 %r24, %r24, 16;
    @%p6 shr.s32 %r24, %r24, 16;
    selp.u32 %r25, 17, 19, %p5;
    @%p6 mov.u32 %r25, 3;
    shr.s32 %r19, %r24, %r25;
    selp.u32 %r26, 1023, 255, %p5;
    max.s32 %r19, %r19, 0;
    min.s32 %r19, %r19, %r26;
    ld.param.u32 %r20, [p_out_shift];
    shl.b32 %r19, %r19, %r20;
    ld.param.u64 %rd14, [p_dst];
    ld.param.u32 %r21, [p_dst_pitch];
    cvta.to.global.u64 %rd14, %rd14;
    mul.wide.u32 %rd15, %r5, %r21;
    add.s64 %rd16, %rd14, %rd15;
    cvt.u16.u32 %rs1, %r19;
    @%p5 bra VPASS_WIDE;
    cvt.u64.u32 %rd17, %r4;
    add.s64 %rd18, %rd16, %rd17;
    st.global.u8 [%rd18], %rs1;
    bra VPASS_DONE;
VPASS_WIDE:
    mul.wide.u32 %rd17, %r4, 2;
    add.s64 %rd18, %rd16, %rd17;
    st.global.u16 [%rd18], %rs1;
VPASS_DONE:
    ret;
}

.visible .entry widen8(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_repeat)
{
    .reg .pred %p<4>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra WIDEN_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    ld.param.u32 %r14, [p_repeat];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u8 %rs1, [%rd5];
    cvt.u32.u16 %r15, %rs1;
    shl.b32 %r16, %r15, 2;
    setp.ne.u32 %p3, %r14, 0;
    shr.u32 %r17, %r15, 6;
    @%p3 or.b32 %r16, %r16, %r17;
    cvt.u16.u32 %rs2, %r16;
    mul.wide.u32 %rd6, %r8, %r13;
    mul.wide.u32 %rd7, %r4, 2;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u16 [%rd8], %rs2;
WIDEN_DONE:
    ret;
}
)PTX";

constexpr unsigned kBlockX = 32, kBlockY = 8;
constexpr unsigned kOutputEventFlags = CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING;

// ----------------------------------------------------------------- decoder

struct Decoder : FrameQueue {
    Params params{};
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
    CUdeviceptr scratch = 0;
    CUdeviceptr via = 0;  // two steps: the picture between them, laid out as the pictures handed back
    int out_w = 0, out_h = 0;
    CUvideoctxlock lock = nullptr;
    CUvideoparser parser = nullptr;
    CUvideodecoder decoder = nullptr;
    CUdeviceptr pool = 0;
    size_t frame_bytes = 0, luma_bytes = 0, chroma_bytes = 0;
    int bytes_per_sample = 1;
    int surface_height = 0;

    std::deque<int> free_slots;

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
// same format carries on; any change of size or depth mid-stream is the
// FFmpeg path's to handle. The size shown counts too: a new crop with the
// same coded size changes the pictures FFmpeg gives, though not the
// decoder's; and what the first sequence was checked for (unsupported:
// progressive, chroma as deep as luma).
//
// A new size shown is said as such: the video is then decoded in software
// and each frame scaled (size_changes.h). FFmpeg's own GPU decoding of AV1
// keeps the first size's pictures after it, and gives the new size's laid
// out wrong in them, without a word. Nothing where the format is the
// first's. On the parser's thread, which alone writes the format's facts
// in d->info (record_format).
std::optional<std::string> sequence_change(const Decoder &d, const CUVIDEOFORMAT &format, int depth) {
    const int shown_width = format.display_area.right - format.display_area.left;
    const int shown_height = format.display_area.bottom - format.display_area.top;
    const int first_width = d.info.display_right - d.info.display_left;
    const int first_height = d.info.display_bottom - d.info.display_top;
    if (shown_width != first_width || shown_height != first_height) {
        char text[160];
        snprintf(text, sizeof text, "the video's picture size changes partway through (%dx%d -> %dx%d)",
                 first_width, first_height, shown_width, shown_height);
        return std::string(text);
    }
    if (static_cast<int>(format.coded_width) != d.info.coded_width
        || static_cast<int>(format.coded_height) != d.info.coded_height
        || depth != d.info.bit_depth || format.chroma_format != d.info.chroma_format
        || format.bit_depth_chroma_minus8 != format.bit_depth_luma_minus8
        || static_cast<int>(format.progressive_sequence) != static_cast<int>(d.info.progressive)
        || format.display_area.left != d.info.display_left || format.display_area.top != d.info.display_top
        || format.display_area.right != d.info.display_right
        || format.display_area.bottom != d.info.display_bottom) {
        return std::string("the video's format changes partway through");
    }
    return std::nullopt;
}

// The first sequence's format into d->info, for nvf_info.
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

// Why a video of `format` is not decoded here for `params`, or nothing.
std::optional<std::string> unsupported(const CUVIDEOFORMAT &format, int depth, const Params &params) {
    char text[256];
    if (format.chroma_format != cudaVideoChromaFormat_420) return std::string("the video is not 4:2:0");
    if (depth != params.bit_depth || format.bit_depth_chroma_minus8 != format.bit_depth_luma_minus8) {
        snprintf(text, sizeof text, "the video decodes at %d bits, not %d", depth, params.bit_depth);
        return std::string(text);
    }
    if (!format.progressive_sequence) return std::string("the video is interlaced");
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
        return std::string(text);
    }
    if (params.crop_x + params.crop_w > params.width || params.crop_y + params.crop_h > params.height) {
        return std::string("the crop is outside the picture");
    }
    return std::nullopt;
}

// The decoder's pictures: 16-bit samples for a video deeper than 8 bits.
cudaVideoSurfaceFormat surface_format(int depth) {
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
    if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1 << surface_format(depth)))
        || format.coded_width > caps.nMaxWidth || format.coded_height > caps.nMaxHeight
        || (format.coded_width >> 4) * (format.coded_height >> 4) > caps.nMaxMBCount
        || format.coded_width < caps.nMinWidth || format.coded_height < caps.nMinHeight) {
        char text[256];
        snprintf(text, sizeof text, "this GPU's decoder cannot decode this video (%ux%u, %d-bit)",
                 format.coded_width, format.coded_height, depth);
        d->fail(text);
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
    create.OutputFormat = surface_format(depth);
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
        if (const std::optional<std::string> change = sequence_change(*d, *format, depth)) {
            d->fail(*change);
            return 0;
        }
        return d->info.decode_surfaces;
    }
    record_format(d, *format, depth);  // also for a video then refused
    if (const std::optional<std::string> why = unsupported(*format, depth, d->params)) {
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
    std::lock_guard<std::mutex> guard(d->mutex);
    d->info.decoded++;
    return 1;
}

bool launch(Decoder *d, CUfunction kernel, CUdeviceptr src, unsigned src_pitch, unsigned src_step,
            CUdeviceptr dst, unsigned dst_pitch, unsigned width, unsigned height, unsigned shift) {
    void *args[] = {&src, &src_pitch, &src_step, &dst, &dst_pitch, &width, &height, &shift};
    return d->check(g_driver.cuLaunchKernel(kernel, (width + kBlockX - 1) / kBlockX, (height + kBlockY - 1) / kBlockY, 1,
                                            kBlockX, kBlockY, 1, 0, d->decode_stream, args, nullptr),
                    "Converting a picture");
}

// Where a scaling step reads its picture (w x h): the planes, the bytes
// between rows (`pitch`) and between samples (`step`), and their samples:
// 16-bit (`wide`) ones shifted right by `shift` to their value; 8-bit ones of
// the decoder's picture (`decoded`) widened first as Params::widen says.
struct StepInput {
    CUdeviceptr y, u, v;
    unsigned luma_pitch, chroma_pitch, luma_step, chroma_step;
    unsigned wide, shift;
    bool decoded;
    unsigned w, h;
};

// One plane through the two scaling passes: `src` (w x h samples, `step`
// bytes apart in rows `pitch` bytes apart, as `in` says) to `dst` (ow x oh,
// packed, 16-bit samples shifted left by `out_shift`), 8-bit samples widened
// first as `widen` says (scale_filter.h's Widen), `simd` the plane's
// simd_rows.
bool scale(Decoder *d, const StepInput &in, CUdeviceptr src, unsigned pitch, unsigned step, unsigned w, unsigned h,
           CUdeviceptr dst, unsigned ow, unsigned oh, unsigned out_shift, const Decoder::DeviceFilter &fh,
           const Decoder::DeviceFilter &fv, unsigned widen, int simd) {
    const Params &p = d->params;
    unsigned wide = in.wide, in_shift = in.shift;
    unsigned out_wide = wide_out(p);
    unsigned row_shift = out_wide ? 9 : 7;  // to swscale's 15-bit intermediate
    unsigned scratch_pitch = ow * 2, out_pitch = ow * (out_wide ? 2 : 1);
    CUdeviceptr scratch = d->scratch;
    void *h_args[] = {&src, &pitch, &step, &wide, &in_shift, &w, &scratch, &scratch_pitch, &ow, &h,
                      const_cast<CUdeviceptr *>(&fh.starts), const_cast<CUdeviceptr *>(&fh.weights),
                      const_cast<unsigned *>(&fh.taps), &widen, &row_shift};
    void *v_args[] = {&scratch, &scratch_pitch, &h, &dst, &out_pitch, &out_wide, &out_shift, &simd, &ow, &oh,
                      const_cast<CUdeviceptr *>(&fv.starts), const_cast<CUdeviceptr *>(&fv.weights),
                      const_cast<unsigned *>(&fv.taps)};
    const Driver &cu = g_driver;
    return d->check(cu.cuLaunchKernel(d->hpass, (ow + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY, 1,
                                      kBlockX, kBlockY, 1, 0, d->decode_stream, h_args, nullptr), "Scaling a picture")
           && d->check(cu.cuLaunchKernel(d->vpass, (ow + kBlockX - 1) / kBlockX, (oh + kBlockY - 1) / kBlockY, 1,
                                         kBlockX, kBlockY, 1, 0, d->decode_stream, v_args, nullptr),
                       "Scaling a picture");
}

// A picture (`in`) scaled with one step's filters to `dst` (ow x oh, planes
// packed as the pictures handed back), 16-bit samples shifted left by
// `out_shift`.
bool scale_step(Decoder *d, const Decoder::StepFilters &f, const StepInput &in, CUdeviceptr dst, unsigned ow,
                unsigned oh, unsigned out_shift) {
    const Params &p = d->params;
    // Widened 8-bit pictures are widened before they are scaled, as
    // FFmpeg's format filter widens them in front of its scale filter.
    const unsigned luma_widen = in.decoded ? plane_widen(p, false) : WIDEN_NONE;
    const unsigned chroma_widen = in.decoded ? plane_widen(p, true) : WIDEN_NONE;
    if (!scale(d, in, in.y, in.luma_pitch, in.luma_step, in.w, in.h, dst, ow, oh, out_shift, f.luma_h, f.luma_v,
               luma_widen, simd_rows(p, oh, false))) {
        return false;
    }
    if (p.luma_only) return true;
    const size_t out_bps = wide_out(p) ? 2 : 1;
    const unsigned cw = (in.w + 1) / 2, ch = (in.h + 1) / 2, ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const CUdeviceptr u = dst + static_cast<size_t>(ow) * oh * out_bps, v = u + static_cast<size_t>(ocw) * och * out_bps;
    const int simd = simd_rows(p, oh, true);
    return scale(d, in, in.u, in.chroma_pitch, in.chroma_step, cw, ch, u, ocw, och, out_shift, f.chroma_h,
                 f.chroma_v, chroma_widen, simd)
           && scale(d, in, in.v, in.chroma_pitch, in.chroma_step, cw, ch, v, ocw, och, out_shift, f.chroma_h,
                    f.chroma_v, chroma_widen, simd);
}

// The decoder's picture (NV12/P010: the luma at `luma`, U and V interleaved
// at `chroma`, rows `pitch` bytes apart) scaled to `dst`: in one step, or in
// two through d->via, whose samples are kept as yuv420p10le's or yuv420p's,
// as FFmpeg's picture between its two scale filters.
bool scale_picture(Decoder *d, CUdeviceptr luma, CUdeviceptr chroma, unsigned pitch, CUdeviceptr dst) {
    const Params &p = d->params;
    const unsigned bps = d->bytes_per_sample;
    const unsigned out_shift = p.bit_depth > 8 && p.shift == 0 ? 6 : 0;  // P016's layout when shift is 0
    // NV12/P010: U and V interleaved, 10-bit samples in the top bits.
    StepInput decoded{};
    decoded.y = luma;
    decoded.u = chroma;
    decoded.v = chroma + bps;
    decoded.luma_pitch = decoded.chroma_pitch = pitch;
    decoded.luma_step = bps;
    decoded.chroma_step = 2 * bps;
    decoded.wide = bps > 1;
    decoded.shift = bps > 1 ? 6 : 0;
    decoded.decoded = true;
    decoded.w = p.crop_w;
    decoded.h = p.crop_h;
    if (!two_steps(p)) return scale_step(d, d->steps[0], decoded, dst, d->out_w, d->out_h, out_shift);
    // The picture between the steps: planes packed, samples in the low bits.
    const unsigned out_bps = wide_out(p) ? 2 : 1;
    const unsigned vw = p.via_w, vh = p.via_h, vcw = (vw + 1) / 2, vch = (vh + 1) / 2;
    StepInput via{};
    via.y = d->via;
    via.u = d->via + static_cast<size_t>(vw) * vh * out_bps;
    via.v = via.u + static_cast<size_t>(vcw) * vch * out_bps;
    via.luma_pitch = vw * out_bps;
    via.chroma_pitch = vcw * out_bps;
    via.luma_step = via.chroma_step = out_bps;
    via.wide = out_bps > 1;
    via.shift = 0;
    via.decoded = false;
    via.w = vw;
    via.h = vh;
    return scale_step(d, d->steps[0], decoded, d->via, vw, vh, 0)
           && scale_step(d, d->steps[1], via, dst, d->out_w, d->out_h, out_shift);
}

bool widen(Decoder *d, CUdeviceptr src, unsigned pitch, unsigned step, CUdeviceptr dst, unsigned w, unsigned h,
           unsigned repeat) {
    unsigned dst_pitch = w * 2;
    void *args[] = {&src, &pitch, &step, &dst, &dst_pitch, &w, &h, &repeat};
    return d->check(g_driver.cuLaunchKernel(d->widen8, (w + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY, 1,
                                            kBlockX, kBlockY, 1, 0, d->decode_stream, args, nullptr),
                    "Converting a picture");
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

    const Params &p = d->params;
    const unsigned bps = d->bytes_per_sample;
    CUdeviceptr dst = d->pool + static_cast<size_t>(slot) * d->frame_bytes;
    CUdeviceptr luma = surface + static_cast<size_t>(p.crop_y) * pitch + static_cast<size_t>(p.crop_x) * bps;
    CUdeviceptr chroma = surface + static_cast<size_t>(pitch) * d->surface_height
                         + static_cast<size_t>(p.crop_y / 2) * pitch + static_cast<size_t>(p.crop_x / 2) * 2 * bps;
    const unsigned chroma_w = (p.crop_w + 1) / 2, chroma_h = (p.crop_h + 1) / 2;
    bool ok;
    if (is_scaled(p)) {
        ok = scale_picture(d, luma, chroma, pitch, dst);
    } else if (p.widen) {
        ok = widen(d, luma, pitch, 1, dst, p.crop_w, p.crop_h, p.widen == 2);
        if (ok && !p.luma_only) {
            CUdeviceptr u = dst + d->luma_bytes, v = u + d->chroma_bytes;
            ok = widen(d, chroma, pitch, 2, u, chroma_w, chroma_h, 0) && widen(d, chroma + 1, pitch, 2, v, chroma_w, chroma_h, 0);
        }
    } else if (bps == 1) {
        ok = launch(d, d->plane8, luma, pitch, 1, dst, p.crop_w, p.crop_w, p.crop_h, 0);
    } else {
        ok = launch(d, d->plane16, luma, pitch, 2, dst, p.crop_w * 2, p.crop_w, p.crop_h, p.shift);
    }
    if (ok && !p.luma_only && !is_scaled(p) && !p.widen) {
        CUdeviceptr u = dst + d->luma_bytes, v = u + d->chroma_bytes;
        CUfunction kernel = bps == 1 ? d->plane8 : d->plane16;
        ok = launch(d, kernel, chroma, pitch, 2 * bps, u, chroma_w * bps, chroma_w, chroma_h, p.shift)
             && launch(d, kernel, chroma + bps, pitch, 2 * bps, v, chroma_w * bps, chroma_w, chroma_h, p.shift);
    }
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
    d->info.displayed++;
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
        for (Decoder::StepFilters &s : d->steps) {
            for (Decoder::DeviceFilter *f : {&s.luma_h, &s.luma_v, &s.chroma_h, &s.chroma_v}) {
                if (f->starts) cu.cuMemFree(f->starts);
                if (f->weights) cu.cuMemFree(f->weights);
            }
        }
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

// The decoder's parameters `p` (its sequence header kept apart), and the
// pictures it hands back: their size and bytes, and whether they are
// scaled.
void describe_output(Decoder *d, const Params &p) {
    d->params = p;
    if (p.extradata && p.extradata_size > 0) d->extradata.assign(p.extradata, p.extradata + p.extradata_size);
    d->params.extradata = nullptr;
    d->bytes_per_sample = p.bit_depth > 8 ? 2 : 1;  // in the decoder's picture
    d->out_w = out_width(p);
    d->out_h = out_height(p);
    const size_t out_sample = wide_out(p) ? 2 : 1;  // in the pictures handed back
    d->luma_bytes = static_cast<size_t>(d->out_w) * d->out_h * out_sample;
    d->chroma_bytes = p.luma_only ? 0 : static_cast<size_t>((d->out_w + 1) / 2) * ((d->out_h + 1) / 2) * out_sample;
    d->frame_bytes = d->luma_bytes + 2 * d->chroma_bytes;
    d->info.frame_bytes = static_cast<long long>(d->frame_bytes);
    d->info.scaled_on_gpu = is_scaled(d->params);
}

// A scaled video's steps (one, or two through via_w x via_h), from the
// crop to the output, and each step's filters: luma along and down, then
// chroma. The rows between a step's passes are its output width by its
// input height; `scratch_samples`: the largest step's. Nothing for a video
// not scaled; false (why) where a downscale is too large for one step's
// filters.
bool scaling_filters(const Params &p, std::vector<std::vector<Filter>> &filters, size_t &scratch_samples,
                     std::string &why) {
    if (!is_scaled(p)) return true;
    std::vector<std::pair<int, int>> sizes{{p.crop_w, p.crop_h}};
    if (two_steps(p)) sizes.emplace_back(p.via_w, p.via_h);
    sizes.emplace_back(out_width(p), out_height(p));
    for (size_t i = 0; i + 1 < sizes.size(); i++) {
        const auto [w, h] = sizes[i];
        const auto [ow, oh] = sizes[i + 1];
        filters.push_back({plane_filter(w, ow, p.scaler, false), plane_filter(h, oh, p.scaler, true),
                           plane_filter((w + 1) / 2, (ow + 1) / 2, p.scaler, false),
                           plane_filter((h + 1) / 2, (oh + 1) / 2, p.scaler, true)});
        for (const Filter &f : filters.back()) {
            if (!f.taps) {
                why = "so large a downscale is left to FFmpeg, which makes it in two steps";
                return false;
            }
        }
        scratch_samples = std::max(scratch_samples, static_cast<size_t>(ow) * h);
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

// scaling_filters' tables in GPU memory, the rows between the passes
// (swscale's 15-bit intermediate) and, in two steps, the picture between
// them. The decoder's context is current.
CUresult upload_filters(Decoder *d, const std::vector<std::vector<Filter>> &filters, size_t scratch_samples) {
    const Driver &cu = g_driver;
    const Params &p = d->params;
    CUresult result = CUDA_SUCCESS;
    for (size_t s = 0; s < filters.size() && result == CUDA_SUCCESS; s++) {
        Decoder::StepFilters &on_gpu = d->steps[s];
        Decoder::DeviceFilter *targets[4] = {&on_gpu.luma_h, &on_gpu.luma_v, &on_gpu.chroma_h, &on_gpu.chroma_v};
        for (int i = 0; i < 4 && result == CUDA_SUCCESS; i++) {
            const Filter &f = filters[s][i];
            Decoder::DeviceFilter &t = *targets[i];
            t.taps = static_cast<unsigned>(f.taps);
            result = cu.cuMemAlloc(&t.starts, f.starts.size() * sizeof(int32_t));
            if (result == CUDA_SUCCESS) result = cu.cuMemAlloc(&t.weights, f.weights.size() * sizeof(int16_t));
            if (result == CUDA_SUCCESS)
                result = cu.cuMemcpyHtoD(t.starts, f.starts.data(), f.starts.size() * sizeof(int32_t));
            if (result == CUDA_SUCCESS)
                result = cu.cuMemcpyHtoD(t.weights, f.weights.data(), f.weights.size() * sizeof(int16_t));
        }
    }
    if (result == CUDA_SUCCESS) result = cu.cuMemAlloc(&d->scratch, scratch_samples * sizeof(int16_t));
    if (result == CUDA_SUCCESS && two_steps(p)) {
        const size_t vw = p.via_w, vh = p.via_h;
        const size_t chroma = p.luma_only ? 0 : 2 * ((vw + 1) / 2) * ((vh + 1) / 2);
        const size_t out_sample = wide_out(p) ? 2 : 1;  // laid out as the pictures handed back
        result = cu.cuMemAlloc(&d->via, (vw * vh + chroma) * out_sample);
    }
    return result;
}

// The pool of pictures handed back, all its slots free. The decoder's
// context is current.
CUresult allocate_pool(Decoder *d) {
    const CUresult result = g_driver.cuMemAlloc(&d->pool, d->frame_bytes * d->params.pool);
    if (result == CUDA_SUCCESS) {
        for (int slot = 0; slot < d->params.pool; slot++) d->free_slots.push_back(slot);
    }
    return result;
}

// Everything the decoder needs on the GPU, in its context, each step named
// in the failure's text. False (why) where a step failed.
bool prepare_on_gpu(Decoder *d, const std::vector<std::vector<Filter>> &filters, size_t scratch_samples,
                    std::string &why) {
    const char *step = "Starting CUDA";
    CUresult result;
    {
        ContextScope scope(d);
        result = scope.pushed ? create_streams(d) : static_cast<CUresult>(201);  // CUDA_ERROR_INVALID_CONTEXT
        if (result == CUDA_SUCCESS) {
            step = "Loading the GPU conversion kernels";
            result = load_kernels(d);
        }
        if (result == CUDA_SUCCESS && is_scaled(d->params)) {
            step = "Preparing the scaling filters";
            result = upload_filters(d, filters, scratch_samples);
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

// A decoder for one video, or null with the reason in `error`.
NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    if (!load_driver()) {
        copy_text(error, error_size, g_driver_error);
        return nullptr;
    }
    const Params &p = *params;
    if (!params_valid(p, true)) {
        copy_text(error, error_size, "invalid decoder parameters");
        return nullptr;
    }
    Decoder *d = new Decoder();
    describe_output(d, p);
    std::vector<std::vector<Filter>> filters;
    size_t scratch_samples = 0;
    std::string why;
    if (!(scaling_filters(p, filters, scratch_samples, why) && start_cuda(d, why) &&
          prepare_on_gpu(d, filters, scratch_samples, why) && start_parser(d, why))) {
        copy_text(error, error_size, why);
        d->failed = true;  // lets the kept context go (destroy): a CUDA step may have failed
        destroy(d);
        return nullptr;
    }
    return d;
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
    CUdeviceptr src = d->pool + static_cast<size_t>(slot) * d->frame_bytes;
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
    copy.srcDevice = d->pool + static_cast<size_t>(slot) * d->frame_bytes;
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

// The slot's planes into device memory (nvf_import's), each at its own
// address (0: not wanted), rows `pitches` apart, by the GPU.
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    const Driver &cu = g_driver;
    ContextScope scope(d);
    const size_t sample = wide_out(d->params) ? 2 : 1;
    const size_t widths[3] = {static_cast<size_t>(d->out_w), static_cast<size_t>((d->out_w + 1) / 2),
                              static_cast<size_t>((d->out_w + 1) / 2)};
    const size_t heights[3] = {static_cast<size_t>(d->out_h), static_cast<size_t>((d->out_h + 1) / 2),
                               static_cast<size_t>((d->out_h + 1) / 2)};
    CUdeviceptr src = d->pool + static_cast<size_t>(slot) * d->frame_bytes;
    bool ok = true;
    for (int plane = 0; plane < (d->params.luma_only ? 1 : 3) && ok; plane++) {
        if (addresses[plane]) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = src;
            copy.srcPitch = widths[plane] * sample;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = static_cast<CUdeviceptr>(addresses[plane]);
            copy.dstPitch = static_cast<size_t>(pitches[plane]);
            copy.WidthInBytes = copy.srcPitch;
            copy.Height = heights[plane];
            ok = d->check(cu.cuMemcpy2DAsync(&copy, d->output_stream), "Copying a picture on the GPU");
        }
        src += widths[plane] * sample * heights[plane];
    }
    ok = ok && d->wait_for_output(d->output_stream, "Copying a picture on the GPU");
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
    const size_t widths[3] = {static_cast<size_t>(d->out_w), static_cast<size_t>((d->out_w + 1) / 2),
                              static_cast<size_t>((d->out_w + 1) / 2)};
    const size_t heights[3] = {static_cast<size_t>(d->out_h), static_cast<size_t>((d->out_h + 1) / 2),
                               static_cast<size_t>((d->out_h + 1) / 2)};
    CUdeviceptr src = d->pool + static_cast<size_t>(slot) * d->frame_bytes;
    bool ok = true;
    for (int plane = 0; plane < (d->params.luma_only ? 1 : 3) && ok; plane++) {
        if (planes[plane]) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = src;
            copy.srcPitch = widths[plane] * sample;
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = planes[plane];
            copy.dstPitch = static_cast<size_t>(pitches[plane]);
            copy.WidthInBytes = copy.srcPitch;
            copy.Height = heights[plane];
            ok = d->check(cu.cuMemcpy2DAsync(&copy, d->download_stream), "Copying a picture from the GPU");
        }
        src += widths[plane] * sample * heights[plane];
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

NVF_API unsigned long long nvf_slot_pointer(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    return d->pool + static_cast<size_t>(slot) * d->frame_bytes;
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

NVF_API void nvf_info(void *handle, Info *out) {
    Decoder *d = static_cast<Decoder *>(handle);
    std::lock_guard<std::mutex> guard(d->mutex);
    *out = d->info;
}

// Whether device `device`'s decoder can decode `codec` 4:2:0 at `bit_depth`
// and this size: 1, or 0 with the reason in `error`.
NVF_API int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    if (!load_driver()) {
        copy_text(error, error_size, g_driver_error);
        return 0;
    }
    const Driver &cu = g_driver;
    CUdevice dev;
    CUcontext context;
    CUresult result = cu.cuDeviceGet(&dev, device);
    if (result == CUDA_SUCCESS) result = cu.cuDevicePrimaryCtxRetain(&context, dev);
    if (result != CUDA_SUCCESS) {
        copy_text(error, error_size, "CUDA could not start on the GPU: " + cuda_error(result));
        return 0;
    }
    CUVIDDECODECAPS caps{};
    caps.eCodecType = static_cast<cudaVideoCodec>(codec);
    caps.eChromaFormat = cudaVideoChromaFormat_420;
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
        return 0;
    }
    cudaVideoSurfaceFormat surface = bit_depth > 8 ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;
    if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1 << surface))) {
        copy_text(error, error_size, "this GPU's decoder does not decode this codec at this bit depth");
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

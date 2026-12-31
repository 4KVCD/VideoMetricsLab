// Linux supports external memory and ordinary VVdeC pictures for playback
// and for scoring passes whose consumers need the planes on the CPU.
// vvdecvk_frames.dll: VVC GPU decoder backed by vvdec-vulkan (github.com/4KVCD/vvdec-vulkan),
// handing decoded pictures directly over the GPU without CPU copies (vvdec_handover_*):
// - To Vulkan VMAF slots: imports the slots' memory into the decoder's Vulkan device and copies
//   luma (or Y/U/V) via a compute pass that signals the decoder's timeline semaphore for
//   Vulkan VMAF to wait on (vv_commit_after).
// - To host memory: imports Vship's mapped frame buffers or the app's own stream buffer
//   (GpuFrameStream::importable_buffer) via nvf_pin, and copies Y/U/V (or luma) directly into it
//   on the GPU via nvf_download.
// Exposes the gpu_frames.h C API (same handover model as amf_frames.dll).
//
// Requirements (otherwise nvf_open refuses and decoding falls back): 8- or 10-bit VVC, no scaling
// or bit-depth widening, and only H.274 film grain (synthesized by handover copies to match CPU
// VVdeC). nvf_download requires buffers pinned via nvf_pin; decoded frames are not CPU-readable.
// All vvdec calls (decode, copy, unref) are serialized by vvdec_lock.

#include "frame_queue.h"
#include "gpu_frames.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "VulkanLib/GpuContext.h"
#include "vvdec_host.h"
#endif

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "grain/grain_decoding.h"
#include "vvdec/vvdec.h"

namespace {

// Imported Vulkan buffer. nvf_import_vulkan returns a synthetic base (high bits only); callers
// pass base + offset to identify a location within the buffer.
struct Import {
    unsigned long long base;
    void *buffer;  // Handle from vvdec_handover_import
};
constexpr int kImportShift = 40;
constexpr unsigned long long kHandOverWaitNs = 10'000'000'000ull;  // 10 s timeout for GPU copy completion

// Host buffer pinned for nvf_download via vvdec_handover_import_host.
struct Pinned {
    const unsigned char *host;
    unsigned long long bytes;
    void *buffer;
};

struct Decoder : FrameQueue {
    Params params{};
#ifndef _WIN32
    bool drained = false;
#endif
    Info info{};
    vvdecDecoder *dec = nullptr;
    vvdecAccessUnit *unit = nullptr;
    std::mutex vvdec_lock;  // Serializes all vvdec calls (required by vvdec handover API)
    std::vector<vvdecFrame *> slots;  // Under FrameQueue::mutex
#ifdef _WIN32
    // Exported once under vvdec_lock: Vulkan only permits exporting a semaphore as an NT handle
    // once, so nvf_timeline duplicates this handle for each caller.
    HANDLE timeline = nullptr;
#endif

    // Guarded by FrameQueue::mutex:
    std::vector<Import> imports;
    std::vector<Pinned> pinned;
    unsigned long long next_import = 1;
};

#ifdef _WIN32
// Configures process-wide vvdec-vulkan env vars once before the first decoder opens (unless already
// set): enables GPU parsing (VVDEC_GPU_PARSE=2) and selects the Vulkan device index (device < 0
// leaves selection to vvdec-vulkan, which picks the first discrete GPU). GPUs without an async
// compute queue (e.g. Intel) automatically fall back to CPU parsing inside vvdec-vulkan.
void set_environment(int device) {
    static std::once_flag once;
    std::call_once(once, [device] {
        if (!getenv("VVDEC_GPU_PARSE")) _putenv_s("VVDEC_GPU_PARSE", "2");
        if (device >= 0 && !getenv("VVDEC_GPU_DEVICE")) _putenv_s("VVDEC_GPU_DEVICE", std::to_string(device).c_str());
    });
}
#endif

// Places a decoded picture into a free slot (blocking until one opens) and queues it for nvf_pop,
// or unrefs it immediately if stopped. Called with vvdec_lock held.
void take_picture(Decoder *d, vvdecFrame *frame) {
    if (!frame) return;
    // Reject mid-stream resolution or bit-depth changes; handover copies use the initial params.
    const Params &p = d->params;
    if (static_cast<int>(frame->width) != p.width || static_cast<int>(frame->height) != p.height ||
        static_cast<int>(frame->bitDepth) != p.bit_depth) {
        d->fail("a picture is " + std::to_string(frame->width) + "x" + std::to_string(frame->height) + " in " +
                std::to_string(frame->bitDepth) + " bits, not " + std::to_string(p.width) + "x" +
                std::to_string(p.height) + " in " + std::to_string(p.bit_depth));
        vvdec_frame_unref(d->dec, frame);
        return;
    }
    std::unique_lock<std::mutex> guard(d->mutex);
    for (;;) {
        if (d->failed || d->aborted) break;
        for (size_t i = 0; i < d->slots.size(); ++i) {
            if (!d->slots[i]) {
                d->slots[i] = frame;
                d->ready.push_back({static_cast<int>(i), frame->ctsValid ? static_cast<long long>(frame->cts) : 0});
                d->info.decoded++;
                d->info.displayed++;
                d->changed.notify_all();
                return;
            }
        }
        // Pool full: release vvdec_lock while waiting so copy/release calls can proceed.
        d->vvdec_lock.unlock();
        d->changed.wait(guard);
        guard.unlock();
        d->vvdec_lock.lock();
        guard.lock();
    }
    guard.unlock();
    vvdec_frame_unref(d->dec, frame);
}

void destroy(Decoder *d) {
    if (d->dec) {
        std::lock_guard<std::mutex> lock(d->vvdec_lock);
        for (vvdecFrame *&frame : d->slots) {
            if (frame) vvdec_frame_unref(d->dec, frame);
            frame = nullptr;
        }
        for (const Import &imported : d->imports) vvdec_handover_release(d->dec, imported.buffer);
        for (const Pinned &host : d->pinned) vvdec_handover_release(d->dec, host.buffer);
        vvdec_decoder_close(d->dec);
    }
#ifdef _WIN32
    if (d->timeline) CloseHandle(d->timeline);
#endif
    if (d->unit) vvdec_accessUnit_free(d->unit);
    delete d;
}

// Validates whether vvdec-vulkan supports these parameters; returns an error reason or empty string.
std::string refusal(const Params &p) {
    if (!params_valid(p)) return "invalid decoder parameters";
    if (p.codec != CODEC_VVC) return "vvdec-vulkan decodes VVC only";
    if (is_scaled(p) || p.widen) return "the hand-over does not scale or widen the pictures";
    // 4:2:0 chroma crop coordinates are halved, so crop offsets and dimensions must be even.
    if (!p.luma_only && ((p.crop_x | p.crop_y | p.crop_w | p.crop_h) & 1))
        return "the hand-over copies whole 4:2:0 pictures, cropped at even positions and sizes only";
    if (p.film_grain != 0 && (p.film_grain_kinds & ~(GRAIN_H274 | GRAIN_H274_MODEL_1)))
        return "the hand-over adds H.274's film grain only";
#ifdef _WIN32
    if (!p.handover) return "vvdec-vulkan here only hands its pictures over";
#endif
    return {};
}

}  // namespace

// --------------------------------------------------------------------- API

NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    const std::string refused = refusal(*params);
    if (!refused.empty()) {
        copy_text(error, error_size, refused);
        return nullptr;
    }
#ifdef _WIN32
    set_environment(params->device);
#endif
    Decoder *d = new Decoder();
    d->params = *params;
    d->params.extradata = nullptr;
    d->slots.assign(static_cast<size_t>(params->pool), nullptr);
    d->info.frame_bytes = static_cast<long long>(frame_bytes(d->params));
    vvdecParams vp;
    vvdec_params_default(&vp);
    vp.threads = -1;
    vp.gpu = 1;
    vp.filmGrainSynthesis = grain_decoding(true, params->film_grain).apply_grain;  // Match CPU VVdeC grain policy
    vp.logLevel = VVDEC_SILENT;
#ifndef _WIN32
    // The pinned library otherwise silently opens a CPU decoder. Keep the
    // same context alive until VVdeC has taken its own reference.
    auto *context = vvdec::gpu::Context::acquireForVideo(params->device);
    // WSL can expose only Mesa's CPU driver. It accepts the shaders but
    // stalled before the first picture here. Return to stock CPU VVdeC.
    if (!context || context->deviceName().find("llvmpipe") != std::string::npos ||
        context->deviceName().find("SwiftShader") != std::string::npos) {
        if (context) vvdec::gpu::Context::release();
        copy_text(error, error_size, "no usable Vulkan device for VVC reconstruction");
        destroy(d);
        return nullptr;
    }
#endif
    d->dec = vvdec_decoder_open(&vp);
    d->unit = vvdec_accessUnit_alloc();
#ifndef _WIN32
    vvdec::gpu::Context::release();
    if (!d->dec || !d->unit || (params->handover && vvdec_handover_enable(d->dec) != VVDEC_OK)) {
        copy_text(error, error_size, "could not open the Vulkan VVC decoder");
#else
    if (!d->dec || !d->unit || vvdec_handover_enable(d->dec) != VVDEC_OK) {
        copy_text(error, error_size, std::string("vvdec-vulkan cannot hand its pictures over on this GPU")
                                         + (d->dec ? std::string(": ") + vvdec_get_last_error(d->dec) : ""));
#endif
        destroy(d);
        return nullptr;
    }
    return d;
}

// Decodes one Annex B access unit; resulting frames queue for nvf_pop in display order.
// Blocks while the slot pool is full.
NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (const int status = d->status()) return status;
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
    if (size > d->unit->payloadSize) {  // Grow payload buffer only when needed; alloc always allocates fresh.
        vvdec_accessUnit_free_payload(d->unit);
        vvdec_accessUnit_alloc_payload(d->unit, size);
        if (!d->unit->payload) {
            d->unit->payloadSize = 0;
            d->fail("no memory for a packet of " + std::to_string(size) + " bytes");
            return NVF_ERROR;
        }
    }
    memcpy(d->unit->payload, data, static_cast<size_t>(size));
    d->unit->payloadUsedSize = size;
    d->unit->cts = static_cast<uint64_t>(pts);
    d->unit->ctsValid = true;
    vvdecFrame *frame = nullptr;
    const int result = vvdec_decode(d->dec, d->unit, &frame);
    if (result != VVDEC_OK && result != VVDEC_TRY_AGAIN && result != VVDEC_EOF && result != VVDEC_ERR_DEC_INPUT) {
        d->fail(std::string("vvdec-vulkan failed: ") + vvdec_get_last_error(d->dec));
    }
    take_picture(d, frame);
    return d->status();
}

// Flushes buffered pictures at end of stream, then signals EOF to nvf_pop.
NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        std::lock_guard<std::mutex> lock(d->vvdec_lock);
        for (int result = VVDEC_OK; result == VVDEC_OK && !d->stopped();) {
            vvdecFrame *frame = nullptr;
            result = vvdec_flush(d->dec, &frame);
            take_picture(d, frame);
        }
    }
    return d->finish();
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

#ifndef _WIN32
// Playback drains on its consumer thread, so never enqueue more than
// one picture per call. VVDEC_EOF may carry the last picture.
NVF_API int nvf_drain_picture(void *handle) {
    auto *d = static_cast<Decoder *>(handle);
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
    if (d->drained) return NVF_END;
    vvdecFrame *frame = nullptr;
    const int result = vvdec_flush(d->dec, &frame);
    if (result != VVDEC_OK && result != VVDEC_EOF) {
        if (frame) vvdec_frame_unref(d->dec, frame);
        return NVF_ERROR;
    }
    d->drained = result == VVDEC_EOF || !frame;
    if (!frame) return NVF_END;
    take_picture(d, frame);
    return d->stopped() ? NVF_ERROR : NVF_FRAME;
}

static const vvdecFrame *held_picture(Decoder *d, int slot) {
    std::lock_guard<std::mutex> guard(d->mutex);
    return slot >= 0 && static_cast<size_t>(slot) < d->slots.size() ? d->slots[slot] : nullptr;
}

NVF_API int nvf_slot_planes(void *handle, int slot, const void **planes, long long *pitches) {
    auto *d = static_cast<Decoder *>(handle);
    if (d->params.handover) return NVF_ERROR;
    const auto *frame = held_picture(d, slot);
    VvcRows rows[3]{};
    if (!frame || (d->params.bit_depth > 8 && d->params.shift != 6) ||
        !vvc_rows(*frame, d->params, rows)) return NVF_ERROR;
    for (int i = 0; i < 3; ++i) {
        planes[i] = rows[i].data;
        pitches[i] = rows[i].stride;
    }
    return 0;
}

static int download_picture(void *handle, int slot, void *host) {
    auto *d = static_cast<Decoder *>(handle);
    const auto *frame = held_picture(d, slot);
    // The consumer owns this slot until nvf_release. Other slots can
    // continue decoding while we read the completed picture.
    if (frame && copy_vvc_picture(*frame, d->params, static_cast<unsigned char *>(host))) return 0;
    d->fail("the Vulkan VVC decoder returned an incompatible picture");
    return NVF_ERROR;
}

#endif
namespace {

// Waits for the GPU copy signaling `value` without holding vvdec_lock (safe to run concurrently
// with vvdec calls). Fails the decoder on timeout or GPU error. Returns 0 or NVF_ERROR.
int wait_for_copy(Decoder *d, uint64_t value) {
    const int waited = vvdec_handover_wait_value(d->dec, value, kHandOverWaitNs);
    if (waited == VVDEC_OK) return 0;
    d->fail(waited == VVDEC_TRY_AGAIN ? "a picture's copy on the GPU did not finish within 10 s"
                                      : "the GPU failed while copying a picture (" + std::to_string(waited) + ")");
    return NVF_ERROR;
}

}  // namespace

namespace {

// Returns the frame in `slot`, or nullptr if out of range or free. Called with d->mutex held.
vvdecFrame *slot_frame(const Decoder *d, int slot) {
    return slot >= 0 && slot < static_cast<int>(d->slots.size()) ? d->slots[static_cast<size_t>(slot)] : nullptr;
}

// Finds the pinned host buffer containing [at, at + bytes) and outputs its offset, or nullptr.
// Called with d->mutex held.
void *pinned_buffer(const Decoder *d, const unsigned char *at, unsigned long long bytes, unsigned long long *offset) {
    for (const Pinned &pinned : d->pinned) {
        if (at >= pinned.host && at + bytes <= pinned.host + pinned.bytes) {
            *offset = static_cast<unsigned long long>(at - pinned.host);
            return pinned.buffer;
        }
    }
    return nullptr;
}

// Resolves a synthetic import address to its vvdec buffer and byte offset, or nullptr.
// Called with d->mutex held.
void *imported_buffer(const Decoder *d, unsigned long long address, unsigned long long *offset) {
    const unsigned long long base = address >> kImportShift << kImportShift;
    for (const Import &imported : d->imports) {
        if (imported.base == base) {
            *offset = address - base;
            return imported.buffer;
        }
    }
    return nullptr;
}

// Dispatches a GPU compute copy of the cropped picture into `buffer` (luma only if `luma_only`,
// else Y/U/V at offsets[c] with row strides[c]). 8-bit samples occupy 1 byte; 10-bit samples occupy
// 2 bytes in either low bits (shift 6, yuv420p10le) or high bits (shift 0, P016). Writes the
// timeline semaphore value signaled on completion to *value. Returns 0 or NVF_ERROR.
int pack(Decoder *d, vvdecFrame *frame, void *buffer, const uint64_t offsets[3], const uint32_t strides[3],
         bool luma_only, unsigned long long *value) {
    uint64_t signal = 0;
    const Params &p = d->params;
    const int sample = p.bit_depth > 8 ? 2 : 1;
    const int shift = sample == 2 && p.shift == 0 ? 6 : 0;
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
    const int result = luma_only ? vvdec_handover_pack(d->dec, frame, buffer, offsets[0], strides[0], sample, shift,
                                                       p.crop_x, p.crop_y, p.crop_w, p.crop_h, &signal)
                                 : vvdec_handover_pack_frame(d->dec, frame, buffer, offsets, strides, sample, shift,
                                                             p.crop_x, p.crop_y, p.crop_w, p.crop_h, &signal);
    *value = signal;
    if (result != VVDEC_OK) {
        d->fail(std::string("handing a picture over failed: ") + vvdec_get_last_error(d->dec));
        return NVF_ERROR;
    }
    return 0;
}

}  // namespace

// Copies the cropped picture (packed Y, U, V) on the GPU into a host buffer pinned via nvf_pin,
// blocking until the copy completes. Returns NVF_ERROR if `host` was not pinned here.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
#ifndef _WIN32
    if (!d->params.handover) return download_picture(handle, slot, host);
#endif
    void *buffer = nullptr;
    unsigned long long offset = 0;
    vvdecFrame *frame = nullptr;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        buffer = pinned_buffer(d, static_cast<const unsigned char *>(host), d->info.frame_bytes, &offset);
        frame = slot_frame(d, slot);
    }
    if (!buffer || !frame) {
        d->fail("a picture asked for in memory the decoder did not pin, or of no slot");
        return NVF_ERROR;
    }
    // Contiguous planes with tightly packed rows.
    const Params &p = d->params;
    const int sample = p.bit_depth > 8 ? 2 : 1;
    const unsigned long long luma = static_cast<unsigned long long>(p.crop_w) * p.crop_h * sample;
    const unsigned long long chroma = static_cast<unsigned long long>(p.crop_w / 2) * (p.crop_h / 2) * sample;
    const uint64_t offsets[3] = {offset, offset + luma, offset + luma + chroma};
    const uint32_t strides[3] = {static_cast<uint32_t>(p.crop_w * sample), static_cast<uint32_t>(p.crop_w / 2 * sample),
                                 static_cast<uint32_t>(p.crop_w / 2 * sample)};
    unsigned long long value = 0;
    if (pack(d, frame, buffer, offsets, strides, p.luma_only, &value) != 0) return NVF_ERROR;
    return wait_for_copy(d, value);
}

namespace {

// Copies the cropped luma plane into imported Vulkan memory at `dst` with stride `dst_pitch`;
// writes the completion timeline value to *value.
int copy_luma(Decoder *d, int slot, unsigned long long dst, long long dst_pitch, unsigned long long *value) {
    void *buffer = nullptr;
    unsigned long long offset = 0;
    vvdecFrame *frame = nullptr;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        buffer = imported_buffer(d, dst, &offset);
        frame = slot_frame(d, slot);
    }
    if (!buffer || !frame || dst_pitch <= 0) return NVF_ERROR;
    const uint64_t offsets[3] = {offset, 0, 0};
    const uint32_t strides[3] = {static_cast<uint32_t>(dst_pitch), 0, 0};
    return pack(d, frame, buffer, offsets, strides, true, value);
}

// Copies cropped Y, U, and V planes into imported memory (all three must lie in the same import).
int copy_planes(Decoder *d, int slot, const unsigned long long *addresses, const long long *pitches,
                unsigned long long *value) {
    bool found = true;
    void *buffer = nullptr;
    uint64_t offsets[3] = {};
    uint32_t strides[3] = {};
    vvdecFrame *frame = nullptr;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        frame = slot_frame(d, slot);
        for (int c = 0; c < 3 && found; ++c) {
            unsigned long long offset = 0;
            void *const holder = imported_buffer(d, addresses[c], &offset);
            found = holder && (c == 0 || holder == buffer) && pitches[c] > 0;
            buffer = holder;
            offsets[c] = offset;
            strides[c] = static_cast<uint32_t>(pitches[c]);
        }
    }
    if (!found || !frame) return NVF_ERROR;
    return pack(d, frame, buffer, offsets, strides, false, value);
}

}  // namespace

// Copies the slot's luma into imported memory and waits for completion.
NVF_API int nvf_copy_luma(void *handle, int slot, unsigned long long dst, long long dst_pitch) {
    Decoder *d = static_cast<Decoder *>(handle);
    unsigned long long value = 0;
    if (copy_luma(d, slot, dst, dst_pitch, &value) != 0) return NVF_ERROR;
    return wait_for_copy(d, value);
}

// Asynchronous version of nvf_copy_luma; *value receives the timeline semaphore value to wait on.
NVF_API int nvf_copy_luma_async(void *handle, int slot, unsigned long long dst, long long dst_pitch,
                                unsigned long long *value) {
    return copy_luma(static_cast<Decoder *>(handle), slot, dst, dst_pitch, value);
}

// Copies the slot's Y, U, and V planes into imported memory and waits for completion.
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    unsigned long long value = 0;
    if (copy_planes(d, slot, addresses, pitches, &value) != 0) return NVF_ERROR;
    return wait_for_copy(d, value);
}

// Asynchronous version of nvf_copy_planes; *value receives the timeline semaphore value to wait on.
NVF_API int nvf_copy_planes_async(void *handle, int slot, const unsigned long long *addresses, const long long *pitches,
                                  unsigned long long *value) {
    return copy_planes(static_cast<Decoder *>(handle), slot, addresses, pitches, value);
}

// Returns a duplicated opaque Win32 handle to the decoder's timeline semaphore (caller closes it).
// Each consumer imports its own duplicate of the single exported semaphore.
NVF_API int nvf_timeline(void *handle, void **win32) {
    Decoder *d = static_cast<Decoder *>(handle);
    *win32 = nullptr;
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
#ifndef _WIN32
    *win32 = vvdec_handover_timeline(d->dec);
    return *win32 ? 0 : -1;
#else
    if (!d->timeline) d->timeline = vvdec_handover_timeline(d->dec);
    HANDLE copy = nullptr;
    if (!d->timeline || !DuplicateHandle(GetCurrentProcess(), d->timeline, GetCurrentProcess(), &copy, 0, FALSE,
                                         DUPLICATE_SAME_ACCESS)) {
        return -1;
    }
    *win32 = copy;
    return 0;
#endif
}

// Imports external Vulkan memory (matching device/driver UUIDs) for GPU handover copies.
// Outputs a synthetic base address for nvf_copy_* and an opaque handle for nvf_unimport.
// Returns 0 on success, -4 on GPU/driver mismatch, or -3 on import failure.
static int import_vulkan(bool planes, void *handle, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                              const unsigned char *device_uuid, const unsigned char *driver_uuid,
                              unsigned long long *address, void **memory) {
    Decoder *d = static_cast<Decoder *>(handle);
    void *buffer = nullptr;
    {
        std::lock_guard<std::mutex> lock(d->vvdec_lock);
        uint8_t own_device[16], own_driver[16];
        if (vvdec_handover_device(d->dec, own_device, own_driver) != VVDEC_OK || memcmp(own_device, device_uuid, 16)
            || memcmp(own_driver, driver_uuid, 16)) {
            return -4;
        }
#ifdef __linux__
        if (planes)
            buffer = vvdec_handover_import_planes(d->dec, win32_handle, bytes, memory_type, device_uuid, driver_uuid);
        else
#else
        (void)planes;
#endif
            buffer = vvdec_handover_import(d->dec, win32_handle, bytes, memory_type, device_uuid, driver_uuid);
    }
    if (!buffer) return -3;
    std::lock_guard<std::mutex> guard(d->mutex);
    const unsigned long long base = d->next_import++ << kImportShift;
    d->imports.push_back({base, buffer});
    *address = base;
    *memory = buffer;
    return 0;
}

NVF_API int nvf_import_vulkan(void *handle, void *fd, unsigned long long bytes, unsigned type,
                              const unsigned char *device, const unsigned char *driver,
                              unsigned long long *address, void **memory) {
    return import_vulkan(false, handle, fd, bytes, type, device, driver, address, memory);
}

#ifdef __linux__
NVF_API int nvf_import_planes(void *handle, void *fd, unsigned long long bytes, unsigned type,
                              const unsigned char *device, const unsigned char *driver,
                              unsigned long long *address, void **memory) {
    return import_vulkan(true, handle, fd, bytes, type, device, driver, address, memory);
}
#endif

NVF_API void nvf_unimport(void *handle, void *memory) {
    Decoder *d = static_cast<Decoder *>(handle);
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        for (auto it = d->imports.begin(); it != d->imports.end(); ++it) {
            if (it->buffer == memory) {
                d->imports.erase(it);
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
    vvdec_handover_release(d->dec, memory);
}

// Imports a host buffer (e.g. Vship frame memory) into the decoder's Vulkan device for nvf_download.
// Returns 0 on success or -1 if import fails.
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    Decoder *d = static_cast<Decoder *>(handle);
    void *buffer = nullptr;
    {
        std::lock_guard<std::mutex> lock(d->vvdec_lock);  // Synchronize with concurrent nvf_push calls
        buffer = vvdec_handover_import_host(d->dec, host, bytes);
    }
    if (!buffer) return -1;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->pinned.push_back({static_cast<const unsigned char *>(host), bytes, buffer});
    return 0;
}

NVF_API int nvf_unpin(void *handle, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    void *buffer = nullptr;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        for (auto it = d->pinned.begin(); it != d->pinned.end(); ++it) {
            if (it->host == host) {
                buffer = it->buffer;
                d->pinned.erase(it);
                break;
            }
        }
    }
    if (!buffer) return -1;
    std::lock_guard<std::mutex> lock(d->vvdec_lock);
    return vvdec_handover_release(d->dec, buffer) == VVDEC_OK ? 0 : -1;
}

NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    vvdecFrame *frame = nullptr;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return;
        frame = d->slots[static_cast<size_t>(slot)];
        d->slots[static_cast<size_t>(slot)] = nullptr;
        d->changed.notify_all();
    }
    if (frame) {
        std::lock_guard<std::mutex> lock(d->vvdec_lock);
        vvdec_frame_unref(d->dec, frame);
    }
}

NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

// Caller must ensure no other thread is inside a decoder call.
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

// Reports whether this decoder supports the codec and bit depth (GPU capability is checked on open).
NVF_API int nvf_supports(int, int codec, int bit_depth, int, int, char *error, int error_size) {
    if (codec != CODEC_VVC || (bit_depth != 8 && bit_depth != 10)) {
        copy_text(error, error_size, "vvdec-vulkan hands over 8- and 10-bit VVC only");
        return 0;
    }
    return 1;
}

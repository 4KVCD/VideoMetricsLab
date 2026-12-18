// amf_frames: AMD GPU hardware decoder using AMD's Advanced Media Framework (AMF) behind `gpu_frames.h`'s
// C ABI. Dynamically loads `amfrt64.dll` from System32 on a D3D11 device (headers in `native/amf` and
// `native/vulkan` are MIT).
//
// Three output modes:
// 1. System memory (default): AMF converts surfaces to host memory; `nvf_download` crops and unpacks via `convert_frame`.
// 2. Scaled: `d3d11_scale.h` compute shader scales D3D11 textures on the GPU, verified against CPU (`CheckedScaler`).
// 3. GPU hand-over (`Params.handover`, `amd/slots.h`): holds AMF's shared D3D11 textures directly for Vulkan
//    (`deliver_held`), or copies via shared textures (`deliver_through_copies`) when direct import is unavailable.
//    Uses a dedicated `collect_thread` (`QueryOutput`) so `nvf_push` (`SubmitInput`) never stalls behind GPU waits.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <chrono>
#include <condition_variable>
#include <thread>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002  // Windows 10 1803+; missing from older MinGW headers.
#endif
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "amd/d3d11_hand_over.h"
#include "amd/exports.h"
#include "amd/hevc_start.h"
#include "amd_device.h"
#include "d3d11_scale.h"
#include "frame_queue.h"
#include "gpu_frames.h"
// Suppress `-Woverloaded-virtual` from AMF SDK interface headers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#include "amf/components/ComponentCaps.h"
#include "amf/components/VideoDecoderUVD.h"
#include "amf/core/Factory.h"
#pragma GCC diagnostic pop

namespace {

// ------------------------------------------------------------- the library

HMODULE g_amf = nullptr;
amf::AMFFactory *g_factory = nullptr;
std::mutex g_amf_lock;
bool g_amf_loaded = false;
std::string g_amf_error;

bool load_amf() {
    std::lock_guard<std::mutex> lock(g_amf_lock);
    if (g_amf_loaded) return true;
    if (!g_amf_error.empty()) return false;
    // Load the driver-installed copy from System32.
    g_amf = LoadLibraryExW(AMF_DLL_NAME, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!g_amf) {
        g_amf_error = "amfrt64.dll (AMD's media library, installed with AMD's graphics driver) is not installed";
        return false;
    }
    auto init = reinterpret_cast<AMFInit_Fn>(reinterpret_cast<void *>(GetProcAddress(g_amf, AMF_INIT_FUNCTION_NAME)));
    if (!init) {
        g_amf_error = "AMD's media library has no AMFInit";
        return false;
    }
    AMF_RESULT result = init(AMF_FULL_VERSION, &g_factory);
    if (result != AMF_OK || !g_factory) {
        g_amf_error = "AMD's media library could not start (AMF result " + std::to_string(static_cast<int>(result)) + ")";
        return false;
    }
    g_amf_loaded = true;
    return true;
}

const wchar_t *amf_codec(int codec) {
    switch (codec) {
    case CODEC_H264: return AMFVideoDecoderUVD_H264_AVC;
    case CODEC_HEVC: return AMFVideoDecoderHW_H265_HEVC;
    case CODEC_AV1: return AMFVideoDecoderHW_AV1;
    default: return nullptr;
    }
}

std::string result_text(AMF_RESULT result) {
    return "AMF result " + std::to_string(static_cast<int>(result));
}

// Appends teardown trace lines to the file named by `VML_AMF_TRACE` (used by `scripts/diagnose_amf_close.py`
// to diagnose driver hangs inside `Terminate`).
void trace(const char *step) {
    char path[MAX_PATH];
    DWORD length = GetEnvironmentVariableA("VML_AMF_TRACE", path, sizeof path);
    if (length == 0 || length >= sizeof path) return;
    if (FILE *file = fopen(path, "a")) {
        fprintf(file, "%llu thread %lu: %s\n", static_cast<unsigned long long>(GetTickCount64()),
                GetCurrentThreadId(), step);
        fclose(file);
    }
}

struct Session {
    ID3D11Device *device = nullptr;
    amf::AMFContext *context = nullptr;
    amf::AMFComponent *decoder = nullptr;

    void close() {
        if (decoder) {
            trace("decoder Terminate");
            decoder->Terminate();
            trace("decoder Release");
            decoder->Release();
            decoder = nullptr;
        }
        if (context) {
            trace("context Terminate");
            context->Terminate();
            trace("context Release");
            context->Release();
            context = nullptr;
        }
        if (device) {
            trace("device Release");
            device->Release();
            device = nullptr;
        }
    }
};

// Checks AMF output capabilities for `bit_depth` and `width x height` before `Init()`.
// Necessary because AMF's `Init()` accepts unsupported 10-bit H.264 and then either outputs garbage
// or fails mid-stream with `AMF_DIRECTX_FAILED` and hangs in `Terminate()`.
bool decodes(amf::AMFComponent *decoder, int codec, int bit_depth, int width, int height, std::string &error) {
    const amf::AMF_SURFACE_FORMAT wanted = bit_depth > 8 ? amf::AMF_SURFACE_P010 : amf::AMF_SURFACE_NV12;
    bool format = !(codec == CODEC_H264 && bit_depth > 8), size = true;
    amf::AMFCaps *caps = nullptr;
    amf::AMFIOCaps *output = nullptr;
    if (decoder->GetCaps(&caps) == AMF_OK && caps && caps->GetOutputCaps(&output) == AMF_OK && output) {
        format = false;
        for (amf_int32 i = 0; i < output->GetNumOfFormats(); ++i) {
            amf::AMF_SURFACE_FORMAT listed = amf::AMF_SURFACE_UNKNOWN;
            amf_bool native = false;
            if (output->GetFormatAt(i, &listed, &native) == AMF_OK && listed == wanted) format = true;
        }
        amf_int32 least = 0, most = 0;
        output->GetWidthRange(&least, &most);
        if (most > 0 && (width < least || width > most)) size = false;
        output->GetHeightRange(&least, &most);
        if (most > 0 && (height < least || height > most)) size = false;
    }
    if (output) output->Release();
    if (caps) caps->Release();
    if (!format) {
        error = "AMD's GPU decoder does not decode this codec at " + std::to_string(bit_depth) + " bits";
    } else if (!size) {
        error = "AMD's GPU decoder does not decode this codec at " + std::to_string(width) + "x"
                + std::to_string(height);
    }
    return format && size;
}

// Creates and initializes an AMF D3D11 decoder session on AMD DXGI adapter `adapter`.
bool open_session(int adapter, int codec, int bit_depth, int width, int height,
                  const std::vector<unsigned char> &extradata, bool read_on_cpu, Session &s, std::string &error) {
    s.device = amd_video_device(adapter, error);
    if (!s.device) return false;
    AMF_RESULT result = g_factory->CreateContext(&s.context);
    if (result == AMF_OK) result = s.context->InitDX11(s.device, amf::AMF_DX11_0);
    if (result != AMF_OK) {
        error = "AMD's media library could not start on the GPU (" + result_text(result) + ")";
        s.close();
        return false;
    }
    result = g_factory->CreateComponent(s.context, amf_codec(codec), &s.decoder);
    if (result != AMF_OK) {
        error = "no AMD GPU decoder for this codec (" + result_text(result) + ")";
        s.close();
        return false;
    }
    if (!decodes(s.decoder, codec, bit_depth, width, height, error)) {
        s.close();
        return false;
    }
    // Output in display order with presentation timestamps.
    s.decoder->SetProperty(AMF_VIDEO_DECODER_REORDER_MODE, static_cast<amf_int64>(AMF_VIDEO_DECODER_MODE_REGULAR));
    s.decoder->SetProperty(AMF_TIMESTAMP_MODE, static_cast<amf_int64>(AMF_TS_PRESENTATION));
    s.decoder->SetProperty(AMF_VIDEO_DECODER_SURFACE_CPU, read_on_cpu);
    if (!extradata.empty()) {
        amf::AMFBuffer *buffer = nullptr;
        if (s.context->AllocBuffer(amf::AMF_MEMORY_HOST, extradata.size(), &buffer) == AMF_OK) {
            memcpy(buffer->GetNative(), extradata.data(), extradata.size());
            s.decoder->SetProperty(AMF_VIDEO_DECODER_EXTRADATA, static_cast<amf::AMFInterface *>(buffer));
            buffer->Release();
        }
    }
    result = s.decoder->Init(bit_depth > 8 ? amf::AMF_SURFACE_P010 : amf::AMF_SURFACE_NV12, width, height);
    if (result != AMF_OK) {
        error = "AMD's GPU decoder does not decode this video (" + result_text(result) + ")";
        s.close();
        return false;
    }
    return true;
}

// ----------------------------------------------------------------- decoder

struct Decoder : FrameQueue {
    Params params{};
    std::vector<unsigned char> extradata;
    PlaneScaler scaler;  // CPU reference/fallback scaler.
    gpu_scale::CheckedScaler scaled;  // GPU-scaled frame pool (active when `started()`).
    // GPU hand-over state (`Params.handover`, `start_handover`); empty when using host memory.
    std::optional<handover::D3d11HandOver> hand_over;
    ID3D11DeviceContext *immediate = nullptr;  // AMF D3D11 immediate context (used under `LockDX11`).
    // Whether AMF textures are held directly (`Slots::hold`); decided on the first decoded frame.
    bool holding = false, holding_decided = false;
    // Double-buffered shared textures for fallback copy mode (`deliver_through_copies`, collector thread only).
    ID3D11Texture2D *shared[2] = {nullptr, nullptr};
    int next_shared = 0;
    struct Pending {
        bool active = false;
        int slot = 0, index = 0;
        long long pts = 0;
        UINT64 fence = 0;
        amf::AMFSurface *surface = nullptr;
    } pending;
    handover::DeferredPictures<amf::AMFSurface> deferred;  // Collector thread only.
    Session session;
    hevc_start::StreamStart hevc_stream;  // Feed thread only.

    std::vector<amf::AMFSurface *> slots;  // Per-slot surface (host or held D3D11), or nullptr.
    std::deque<int> free_slots;
    std::deque<int> returned;  // Slots released by consumer, recycled by feed/collector thread.
    // Hand-over collector thread and EOF flag (set on `AMF_EOF` after `Drain()`).
    std::thread collector;
    bool drained = false;
};

// Classifies `AMF_RESOLUTION_CHANGED` as `FAILURE_FORMAT_CHANGES` (same size, e.g. bit depth changed)
// or `FAILURE_SIZE_CHANGES` (dimensions changed).
Failure video_changes(const Decoder &d) {
    amf::AMFVariantStruct now{};  // Size variant owns no heap resources (avoids ole32 dependency of `AMFVariant`).
    const bool same_size = d.session.decoder->GetProperty(AMF_VIDEO_DECODER_CURRENT_SIZE, &now) == AMF_OK
                           && now.type == amf::AMF_VARIANT_SIZE && now.sizeValue.width == d.params.width
                           && now.sizeValue.height == d.params.height;
    if (same_size) return {FAILURE_FORMAT_CHANGES, "the video's format changes partway through"};
    return {FAILURE_SIZE_CHANGES, "the video's picture size changes partway through"};
}

void recycle(Decoder *d) {
    std::vector<amf::AMFSurface *> back;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        while (!d->returned.empty()) {
            int slot = d->returned.front();
            d->returned.pop_front();
            const uint64_t copied = d->hand_over ? d->hand_over->slots.copy_pending(slot) : 0;
            if (d->slots[slot]) {  // Scaled frames live in `d->scaled` instead of `d->slots`.
                if (copied && !handover::timeline_reached(copied))
                    d->deferred.add(d->slots[slot], copied);
                else
                    back.push_back(d->slots[slot]);
            }
            d->slots[slot] = nullptr;
            if (d->hand_over) d->hand_over->slots.unhold(slot);
            d->free_slots.push_back(slot);
            d->changed.notify_all();
        }
        const std::vector<amf::AMFSurface *> done = d->deferred.take_done();
        back.insert(back.end(), done.begin(), done.end());
    }
    for (amf::AMFSurface *surface : back) surface->Release();
}

// Blocks until a free slot is available (recycling returned slots first), or returns -1 if stopped.
int take_slot(Decoder *d) {
    while (true) {
        recycle(d);
        std::unique_lock<std::mutex> guard(d->mutex);
        if (d->aborted || d->failed) return -1;
        if (!d->free_slots.empty()) {
            int slot = d->free_slots.front();
            d->free_slots.pop_front();
            return slot;
        }
        d->changed.wait(guard, [d] { return !d->free_slots.empty() || !d->returned.empty() || d->aborted || d->failed; });
    }
}

// Crops (and optionally scales) a host-memory `AMFSurface` into tightly packed planar `out`.
bool host_picture(Decoder *d, amf::AMFSurface *surface, uint8_t *out) {
    amf::AMFPlane *luma = surface->GetPlaneAt(0), *chroma = surface->GetPlaneAt(1);
    if (!luma || !chroma || luma->GetHPitch() != chroma->GetHPitch()) return false;
    size_t pitch = static_cast<size_t>(luma->GetHPitch());
    size_t sample = d->params.bit_depth > 8 ? 2 : 1;
    // Account for AMF plane offsets inside the underlying allocation.
    const uint8_t *y = static_cast<const uint8_t *>(luma->GetNative()) + luma->GetOffsetY() * pitch
                       + luma->GetOffsetX() * sample;
    const uint8_t *uv = static_cast<const uint8_t *>(chroma->GetNative()) + chroma->GetOffsetY() * pitch
                        + chroma->GetOffsetX() * 2 * sample;
    if (is_scaled(d->params)) {  // P010 stores 10-bit samples in the upper bits (`msb = true`).
        scale_frame(d->params, d->scaler, y, uv, pitch, true, out);
    } else {
        convert_frame(d->params, y, uv, pitch, true, out);
    }
    return true;
}

// AMF private-data GUID identifying the texture-array slice index (`AMFTextureArrayIndexGUID`).
const GUID kTextureArrayIndex = {0x28115527, 0xe7c3, 0x4b66, {0x99, 0xd3, 0x4f, 0x2a, 0xe6, 0xb4, 0x7f, 0xaf}};

// Extracts the underlying D3D11 texture and array slice from an AMF DX11 surface, or sets `why`.
bool decoder_texture(amf::AMFSurface *surface, ID3D11Texture2D *&texture, UINT &slice, std::string &why) {
    amf::AMFPlane *luma = surface->GetPlaneAt(0);
    if (surface->GetMemoryType() != amf::AMF_MEMORY_DX11 || !luma || !luma->GetNative()) {
        why = "AMD's decoder gave no Direct3D 11 texture";
        return false;
    }
    texture = static_cast<ID3D11Texture2D *>(luma->GetNative());
    D3D11_TEXTURE2D_DESC desc;
    texture->GetDesc(&desc);
    UINT size = sizeof(slice);
    slice = 0;
    bool named = SUCCEEDED(texture->GetPrivateData(kTextureArrayIndex, &size, &slice)) && size == sizeof(slice);
    if (!named) slice = 0;
    if (desc.ArraySize != 1 && !named) {
        why = "AMD's decoder keeps its pictures in one texture";  // Array slice index not provided.
        return false;
    }
    return true;
}

// Scales a DX11 AMF surface on the GPU into `out` under AMF's D3D11 lock.
bool scale_on_gpu(Decoder *d, amf::AMFSurface *surface, uint8_t *out, std::string &why) {
    amf::AMFPlane *luma = surface->GetPlaneAt(0);
    ID3D11Texture2D *texture = nullptr;
    UINT slice = 0;
    if (!decoder_texture(surface, texture, slice, why)) return false;
    d->session.context->LockDX11();
    const bool scaled = d->scaled.scale_texture(texture, slice, luma->GetOffsetX(), luma->GetOffsetY(), out, why);
    d->session.context->UnlockDX11();
    return scaled;
}

// Scales a decoded surface into a free slot buffer (GPU with CPU fallback) and queues it for `nvf_pop`.
bool deliver_scaled(Decoder *d, amf::AMFSurface *surface, long long pts) {
    int slot = take_slot(d);
    if (slot < 0) {
        surface->Release();
        return false;
    }
    const bool scaled = d->scaled.scale(
        slot, [&](uint8_t *out, std::string &why) { return scale_on_gpu(d, surface, out, why); },
        [&](uint8_t *out) {
            const AMF_RESULT result = surface->Convert(amf::AMF_MEMORY_HOST);
            if (result == AMF_OK && host_picture(d, surface, out)) return true;
            d->fail("Reading a decoded picture failed (" + result_text(result) + ")");
            return false;
        });
    surface->Release();
    if (!scaled) return false;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ready.push_back({slot, pts});
    d->changed.notify_all();
    return true;
}

// Waits for the previous fallback shared-texture D3D11 copy, converts it into its Vulkan slot buffer, and queues it.
bool finish_pending(Decoder *d) {
    Decoder::Pending p = d->pending;
    d->pending = Decoder::Pending();
    if (!p.active) return true;
    const bool done = d->hand_over->wait_fence(p.fence);
    p.surface->Release();
    if (!done) {
        if (!d->stopped()) d->fail("copying a decoded picture on the GPU failed");
        return false;
    }
    if (!d->hand_over->slots.convert(p.slot, p.index)) {
        d->fail("copying a decoded picture on the GPU failed");
        return false;
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ready.push_back({p.slot, p.pts});
    d->changed.notify_all();
    return true;
}

// Attempts direct Vulkan texture-hold hand-over for `surface`; returns false if the texture cannot be
// imported directly (caller falls back to `deliver_through_copies`), or sets `stopped` if decoding stopped.
bool deliver_held(Decoder *d, amf::AMFSurface *surface, long long pts, ID3D11Texture2D *texture, UINT slice,
                  bool &stopped) {
    stopped = false;
    D3D11_TEXTURE2D_DESC desc{};
    texture->GetDesc(&desc);
    const HANDLE handle = desc.ArraySize == 1 && slice == 0 ? handover::shared_handle(texture) : nullptr;
    if (!handle) return false;
    std::string why;
    const int source = d->hand_over->slots.source_of(handle, desc.Width, desc.Height, why);
    if (source < 0) {
        trace(("hand-over: through Direct3D 11's copies from now on: " + why).c_str());
        return false;
    }
    bool full;  // If no slot is free, flush all unconfirmed frames so the consumer can drain and release one.
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        full = d->free_slots.empty() && d->returned.empty();
    }
    const int slot = d->hand_over->confirm(full) ? take_slot(d) : -1;
    if (slot < 0) {
        surface->Release();
        stopped = true;
        return true;
    }
    amf::AMFPlane *luma = surface->GetPlaneAt(0);
    const int left = luma->GetOffsetX() + d->params.crop_x, top = luma->GetOffsetY() + d->params.crop_y;
    d->session.context->LockDX11();
    const UINT64 decoded = d->hand_over->touch(texture, 0, left, top);
    d->session.context->UnlockDX11();
    d->hand_over->slots.hold(slot, source, left, top);
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        d->slots[slot] = surface;  // Released back to AMF in `recycle()` once the slot and copies finish.
    }
    d->hand_over->expect(slot, pts, decoded);
    stopped = !d->hand_over->confirm(false);
    return true;
}

// Delivers a GPU hand-over frame via direct texture hold (`deliver_held`) or fallback shared-texture copy.
bool deliver_through_copies(Decoder *d, amf::AMFSurface *surface, long long pts, ID3D11Texture2D *texture,
                            UINT slice);

bool deliver_on_gpu(Decoder *d, amf::AMFSurface *surface, long long pts) {
    ID3D11Texture2D *texture = nullptr;
    UINT slice = 0;
    std::string why;
    if (!decoder_texture(surface, texture, slice, why)) {
        surface->Release();
        d->fail(why);
        return false;
    }
    if (!d->holding_decided) {
        d->holding_decided = true;
        d->holding = d->hand_over->slots.can_hold();
    }
    if (d->holding) {
        bool stopped = false;
        if (deliver_held(d, surface, pts, texture, slice, stopped)) return !stopped;
        d->holding = false;  // Direct hold unsupported; drain held frames and switch permanently to fallback copies.
        if (!d->hand_over->confirm(true)) {
            surface->Release();
            return false;
        }
    }
    return deliver_through_copies(d, surface, pts, texture, slice);
}

// Fallback hand-over path: copies the crop into the alternating shared D3D11 texture, completes the prior
// frame's Vulkan conversion, and records this frame as `d->pending`.
bool deliver_through_copies(Decoder *d, amf::AMFSurface *surface, long long pts, ID3D11Texture2D *texture,
                            UINT slice) {
    int slot = take_slot(d);
    if (slot < 0) {
        surface->Release();
        return false;
    }
    const int index = d->next_shared;
    d->next_shared ^= 1;
    amf::AMFPlane *luma = surface->GetPlaneAt(0);
    const UINT left = static_cast<UINT>(luma->GetOffsetX() + d->params.crop_x);
    const UINT top = static_cast<UINT>(luma->GetOffsetY() + d->params.crop_y);
    const D3D11_BOX box{left, top, 0, left + static_cast<UINT>(d->params.crop_w),
                        top + static_cast<UINT>(d->params.crop_h), 1};
    d->session.context->LockDX11();
    d->immediate->CopySubresourceRegion(d->shared[index], 0, 0, 0, 0, texture, slice, &box);
    const UINT64 copied = d->hand_over->signal();
    d->session.context->UnlockDX11();
    if (!finish_pending(d)) {  // Finish the previous picture from the other shared texture.
        surface->Release();
        return false;
    }
    d->pending = {true, slot, index, pts, copied, surface};
    return true;
}

// Initializes Vulkan hand-over and the two shared D3D11 fallback textures.
bool start_handover(Decoder *d, std::string &why) {
    handover::D3d11HandOver &h = d->hand_over.emplace(*d);
    if (!h.start(d->session.device, d->params, why)) return false;
    D3D11_TEXTURE2D_DESC shared{};
    shared.Width = static_cast<UINT>(d->params.crop_w);
    shared.Height = static_cast<UINT>(d->params.crop_h);
    shared.MipLevels = shared.ArraySize = 1;
    shared.Format = handover::d3d11_format(d->params);
    shared.SampleDesc.Count = 1;
    shared.Usage = D3D11_USAGE_DEFAULT;
    shared.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    shared.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;
    HANDLE textures[2] = {nullptr, nullptr};
    bool exported = true;
    for (int i = 0; i < 2 && exported; ++i) {
        IDXGIResource1 *resource = nullptr;
        exported = SUCCEEDED(d->session.device->CreateTexture2D(&shared, nullptr, &d->shared[i]))
                   && SUCCEEDED(d->shared[i]->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void **>(&resource)))
                   && SUCCEEDED(resource->CreateSharedHandle(
                       nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &textures[i]));
        if (resource) resource->Release();
    }
    if (!exported) {
        for (HANDLE texture : textures) {
            if (texture) CloseHandle(texture);
        }
        why = "Direct3D 11 cannot share its pictures";
        return false;
    }
    d->session.device->GetImmediateContext(&d->immediate);
    const bool made = h.slots.make(d->params, textures, why);
    for (HANDLE texture : textures) CloseHandle(texture);  // Vulkan now holds its own references.
    return made;
}

// Validates one decoded `AMFData` surface and dispatches it to scaled, hand-over, or host-memory delivery.
bool deliver(Decoder *d, amf::AMFData *data) {
    amf::AMFSurface *surface = nullptr;
    data->QueryInterface(amf::AMFSurface::IID(), reinterpret_cast<void **>(&surface));
    long long pts = data->GetPts();
    data->Release();
    if (!surface) {
        d->fail("AMD's GPU decoder gave something other than a picture");
        return false;
    }
    amf::AMFPlane *luma = surface->GetPlaneAt(0);
    amf::AMF_SURFACE_FORMAT expected = d->params.bit_depth > 8 ? amf::AMF_SURFACE_P010 : amf::AMF_SURFACE_NV12;
    if (surface->GetFormat() != expected || !luma) {  // Format mismatch is a decoder error, not a size change.
        surface->Release();
        d->fail("a picture is not 4:2:0 at the video's depth");
        return false;
    }
    if (luma->GetWidth() != d->params.width || luma->GetHeight() != d->params.height) {
        const Failure other_size = wrong_size(luma->GetWidth(), luma->GetHeight(), d->params);
        surface->Release();
        d->fail(other_size);
        return false;
    }
    if (surface->GetFrameType() != amf::AMF_FRAME_PROGRESSIVE) {
        surface->Release();
        d->fail({FAILURE_FILE_UNSUITED, "the video is interlaced"});
        return false;
    }
    if (d->scaled.started()) return deliver_scaled(d, surface, pts);
    if (d->hand_over) return deliver_on_gpu(d, surface, pts);
    AMF_RESULT result = surface->Convert(amf::AMF_MEMORY_HOST);
    if (result != AMF_OK) {
        surface->Release();
        d->fail("Reading a decoded picture failed (" + result_text(result) + ")");
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        surface->Release();
        return false;
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->slots[slot] = surface;
    d->ready.push_back({slot, pts});
    d->changed.notify_all();
    return true;
}

// Polls AMF for all ready output frames (when `draining`, loops until `AMF_EOF` or stall timeout).
bool collect(Decoder *d, bool draining) {
    StuckWatch watch(*d);
    while (!d->stopped()) {
        amf::AMFData *data = nullptr;
        AMF_RESULT result = d->session.decoder->QueryOutput(&data);
        if (result == AMF_EOF) return true;
        if (data) {
            if (!deliver(d, data)) return false;
            continue;
        }
        if (result == AMF_REPEAT || result == AMF_OK) {
            if (!draining) return true;
            if (watch.gave_up()) return false;
            Sleep(1);  // Wait briefly for remaining frames while draining.
            continue;
        }
        if (result == AMF_RESOLUTION_CHANGED || result == AMF_RESOLUTION_UPDATED) {
            d->fail(video_changes(*d));
            return false;
        }
        d->fail("AMD's GPU decoder failed (" + result_text(result) + ")");
        return false;
    }
    return false;
}

// Sends `Drain()` to AMF, retrying while `AMF_INPUT_FULL` until accepted or stalled.
AMF_RESULT drain(Decoder *d) {
    StuckWatch watch(*d);
    AMF_RESULT result = d->session.decoder->Drain();
    while (result == AMF_INPUT_FULL && !d->stopped() && !watch.gave_up()) {
        if (!d->hand_over) collect(d, false);
        Sleep(1);
        result = d->session.decoder->Drain();
    }
    return result;
}

// Dedicated output-polling thread for hand-over mode, using a 0.5 ms high-resolution waitable timer
// (since `Sleep(1)` can sleep up to 15.6 ms) until `AMF_EOF` or stop.
void collect_thread(Decoder *d) {
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    auto nap = [timer] {
        LARGE_INTEGER due;
        due.QuadPart = -5000;  // 0.5 ms relative timeout in 100 ns units.
        if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
            WaitForSingleObject(timer, 100);
        else
            Sleep(1);
    };
    while (!d->stopped()) {
        // Return released surfaces to AMF so its decoder pool does not starve.
        recycle(d);
        amf::AMFData *data = nullptr;
        AMF_RESULT result = d->session.decoder->QueryOutput(&data);
        if (result == AMF_EOF) {
            if (!d->hand_over->confirm(true) || !finish_pending(d)) break;  // Flush final frames.
            std::lock_guard<std::mutex> guard(d->mutex);
            d->drained = true;
            d->changed.notify_all();
            break;
        }
        if (data) {
            if (!deliver(d, data)) break;
            continue;
        }
        if (result == AMF_REPEAT || result == AMF_OK) {
            if (!d->hand_over->confirm(false)) break;
            nap();  // Next picture is still decoding.
            continue;
        }
        if (result == AMF_RESOLUTION_CHANGED || result == AMF_RESOLUTION_UPDATED)
            d->fail(video_changes(*d));
        else
            d->fail("AMD's GPU decoder failed (" + result_text(result) + ")");
        break;
    }
    if (timer) CloseHandle(timer);
}

void destroy(Decoder *d) {
    if (d->collector.joinable()) {
        {
            std::lock_guard<std::mutex> guard(d->mutex);
            d->aborted = true;
            d->changed.notify_all();
        }
        d->collector.join();
    }
    trace("close: releasing the pictures held");
    if (d->hand_over) d->hand_over->slots.finish_copies();  // Wait for async GPU copies before releasing surfaces.
    for (amf::AMFSurface *surface : d->slots) {
        if (surface) surface->Release();
    }
    for (amf::AMFSurface *surface : d->deferred.take_all()) surface->Release();
    d->hand_over.reset();  // Destroy Vulkan imports before releasing D3D11 textures.
    if (d->immediate) d->immediate->Release();
    if (d->pending.surface) d->pending.surface->Release();  // Release in-flight fallback surface if stopped early.
    for (ID3D11Texture2D *texture : d->shared) {
        if (texture) texture->Release();
    }
    d->session.close();
    trace("close: freeing the decoder");
    delete d;
    trace("close: done");
}

}  // namespace

// --------------------------------------------------------------------- API

handover::D3d11HandOver *hand_over_of(void *decoder) {
    Decoder *d = static_cast<Decoder *>(decoder);
    return d->hand_over ? &*d->hand_over : nullptr;
}

NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    if (!load_amf()) {
        copy_text(error, error_size, g_amf_error);
        return nullptr;
    }
    // Reject hand-over with scaling, widening, or odd crops (`amf_handover.slang` does not widen/scale).
    if (!params_valid(*params) || !amf_codec(params->codec)
        || (params->handover && (is_scaled(*params) || params->widen || (params->crop_w & 1) || (params->crop_h & 1)))) {
        copy_text(error, error_size, "invalid decoder parameters");
        return nullptr;
    }
    if (params->crop_x + params->crop_w > params->width || params->crop_y + params->crop_h > params->height) {
        copy_text(error, error_size, "the crop is outside the picture");
        return nullptr;
    }
    Decoder *d = new Decoder();
    d->params = *params;
    if (params->extradata && params->extradata_size > 0)
        d->extradata.assign(params->extradata, params->extradata + params->extradata_size);
    d->params.extradata = nullptr;
    if (is_scaled(d->params) && !prepare_scaler(d->params, d->scaler)) {
        copy_text(error, error_size, "so large a downscale is left to FFmpeg, which makes it in two steps");
        destroy(d);
        return nullptr;
    }
    // Keep scaled surfaces on the GPU for D3D11 compute scaling unless CPU scaling is forced.
    if (is_scaled(d->params) && d->params.cpu_scaling != 1) d->scaled.start(d->params);
    std::string text;
    if (!open_session(params->device, params->codec, params->bit_depth, params->width, params->height, d->extradata,
                      !d->scaled.started() && !params->handover, d->session, text)
        || (params->handover && !start_handover(d, text))) {
        copy_text(error, error_size, text);
        destroy(d);
        return nullptr;
    }
    d->slots.assign(params->pool, nullptr);
    for (int slot = 0; slot < params->pool; slot++) d->free_slots.push_back(slot);
    if (d->hand_over) {
        try {
            d->collector = std::thread(collect_thread, d);
        } catch (...) {
            copy_text(error, error_size, "a thread could not be started");
            destroy(d);
            return nullptr;
        }
    }
    return d;
}

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    amf::AMFBuffer *buffer = nullptr;
    AMF_RESULT result = d->session.context->AllocBuffer(amf::AMF_MEMORY_HOST, static_cast<amf_size>(size), &buffer);
    if (result != AMF_OK) {
        d->fail("Allocating a packet buffer failed (" + result_text(result) + ")");
        return NVF_ERROR;
    }
    memcpy(buffer->GetNative(), data, static_cast<size_t>(size));
    if (d->params.codec == CODEC_HEVC)
        d->hevc_stream.mark(static_cast<uint8_t *>(buffer->GetNative()), static_cast<size_t>(size));
    buffer->SetPts(pts);
    StuckWatch watch(*d);
    while (true) {
        if (!d->hand_over) recycle(d);
        result = d->session.decoder->SubmitInput(buffer);
        if (result == AMF_INPUT_FULL || result == AMF_DECODER_NO_FREE_SURFACES) {
            if (watch.gave_up()) break;
            if (d->hand_over) {
                // Input queue full: wait briefly for `collect_thread` to drain a frame and retry.
                std::unique_lock<std::mutex> guard(d->mutex);
                d->changed.wait_for(guard, std::chrono::milliseconds(1), [d] { return d->failed || d->aborted; });
                if (d->failed || d->aborted) break;
                continue;
            }
            // Input queue full: drain ready outputs on this thread before retrying.
            if (!collect(d, false)) break;
            Sleep(1);
            continue;
        }
        if (result == AMF_RESOLUTION_CHANGED) {
            d->fail(video_changes(*d));
        } else if (result != AMF_OK && result != AMF_NEED_MORE_INPUT) {
            d->fail("AMD's GPU decoder failed (" + result_text(result) + ")");
        }
        break;
    }
    buffer->Release();
    if (!d->hand_over && !d->stopped()) collect(d, false);
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        AMF_RESULT result = drain(d);
        if (result != AMF_OK && !d->stopped()) {
            d->fail("Finishing the video failed (" + result_text(result) + ")");
        } else if (d->hand_over) {  // Wait for `collect_thread` to reach `AMF_EOF`.
            StuckWatch watch(*d);
            std::unique_lock<std::mutex> guard(d->mutex);
            while (!d->changed.wait_for(guard, std::chrono::milliseconds(50),
                                        [d] { return d->drained || d->failed || d->aborted; })) {
                guard.unlock();
                watch.gave_up();
                guard.lock();
            }
        } else {
            collect(d, true);
        }
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ended = true;
    d->changed.notify_all();
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

// Downloads `slot`'s cropped (and optionally scaled) frame into tightly packed planar `host`.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->hand_over) return d->hand_over->result(d->hand_over->slots.download(slot, host));
    if (d->scaled.started()) {  // Already scaled into `d->scaled` on decode.
        d->scaled.copy(slot, host);
        return 0;
    }
    amf::AMFSurface *surface;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        surface = d->slots[slot];
    }
    if (!surface) return NVF_ERROR;
    return host_picture(d, surface, static_cast<uint8_t *>(host)) ? 0 : NVF_ERROR;
}

NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    std::lock_guard<std::mutex> guard(d->mutex);
    d->returned.push_back(slot);
    d->changed.notify_all();
}

NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API int nvf_failure_kind(void *handle) { return static_cast<Decoder *>(handle)->kind(); }

// Copies the CPU-scaling fallback reason into `out` and returns its length.
NVF_API int nvf_scale_note(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->scaled.note_text(out, size);
}

// Returns 1 if AMF supports 4:2:0 `codec` at `bit_depth` and `width x height` on `device`, or 0 with `error`.
NVF_API int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    if (!load_amf()) {
        copy_text(error, error_size, g_amf_error);
        return 0;
    }
    if (!amf_codec(codec)) {
        copy_text(error, error_size, "not a codec AMD's decoder is asked for");
        return 0;
    }
    Session session;
    std::string text;
    bool ok = open_session(device, codec, bit_depth, width, height, {}, true, session, text);
    session.close();
    if (!ok) copy_text(error, error_size, text);
    return ok ? 1 : 0;
}

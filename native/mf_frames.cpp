// Windows Media Foundation D3D11 hardware decoder behind `gpu_frames.h`'s C ABI for AMD GPUs:
// unscaled GPU hand-over only (`Params.handover`, `amd/slots.h`). Preferred over `amf_frames.cpp`
// when available (faster and ~4x lower CPU usage on Radeon 780M, and decodes AV1 streams AMF rejects).
//
// Synchronous MF decoder MFTs must be driven from one thread (`nvf_push`/`nvf_finish`). Decoded
// `MF_SA_D3D11_SHARED_WITHOUT_MUTEX` textures are held in place until a 2x2 D3D11 copy + fence confirms
// decode completion. Texture-array outputs (MF's H.264 decoder) are copied into per-slot textures because
// Radeon 780M's Vulkan driver crashed viewing slices of imported D3D11 texture arrays.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mftransform.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "amd/d3d11_hand_over.h"
#include "amd/exports.h"
#include "amd_device.h"
#include "frame_queue.h"
#include "gpu_frames.h"

namespace {

// Error message for failed async GPU copies (e.g. device lost), matching `handover::Slots`.
constexpr char kCopyFailed[] = "copying a picture on the GPU failed";

std::mutex g_mf_lock;
bool g_mf_started = false;

bool start_mf(std::string &error) {
    std::lock_guard<std::mutex> lock(g_mf_lock);
    if (g_mf_started) return true;
    if (FAILED(MFStartup(MF_VERSION, MFSTARTUP_LITE))) {
        error = "Media Foundation could not start";
        return false;
    }
    g_mf_started = true;
    return true;
}

const GUID *mf_codec(int codec) {
    switch (codec) {
    case CODEC_H264: return &MFVideoFormat_H264;
    case CODEC_HEVC: return &MFVideoFormat_HEVC;
    case CODEC_AV1: return &MFVideoFormat_AV1;
    default: return nullptr;
    }
}

std::string hr_text(const char *what, HRESULT hr) {
    char text[160];
    snprintf(text, sizeof text, "%s (0x%08lx)", what, static_cast<unsigned long>(hr));
    return text;
}

template <class T> void release(T *&p) {
    if (p) p->Release();
    p = nullptr;
}

struct Decoder : FrameQueue {
    Params params{};
    std::vector<unsigned char> extradata;  // AV1 sequence header prepended before the first packet.
    bool first_packet = true;

    ID3D11Device *device = nullptr;
    ID3D11DeviceContext *immediate = nullptr;
    ID3D10Multithread *multithread = nullptr;
    IMFDXGIDeviceManager *manager = nullptr;
    UINT token = 0;
    IMFTransform *mft = nullptr;
    bool streaming = false;

    std::optional<handover::D3d11HandOver> hand_over;  // Initialized by `start_handover`.
    // Samples waiting for async Vulkan copies to finish before returning to the MFT pool.
    // Released on `sweeper` rather than the decode thread because `ProcessOutput` blocks when >= 10
    // 4K HEVC samples are held (regardless of `MF_SA_MINIMUM_OUTPUT_SAMPLE_COUNT` on Radeon 780M).
    handover::DeferredPictures<IMFSample> deferred;
    // Cap on concurrently held MFT samples (slots + deferred); excess frames copy into `own[slot]`
    // so the decoder pool never deadlocks (MF caps 4K HEVC at ~9 held samples).
    static constexpr size_t kMostHeld = 6;
    std::thread sweeper;
    bool sweeper_stops = false;
    // Per-slot fallback shared texture for texture-array slices (H.264) or frames exceeding `kMostHeld`:
    // D3D11 copies the crop here so the MFT sample can be released immediately.
    struct Own {
        ID3D11Texture2D *texture = nullptr;  // Lazily allocated on first use.
        int source = -1;                     // Imported Vulkan source index (`Slots::source_of`).
        uint64_t busy = 0;                   // Timeline value for the last async copy reading this texture.
    };
    std::vector<Own> own;  // One entry per slot.

    // Active display aperture (`shown_area`) from the MFT output media type; locked in once the first
    // frame is delivered (`delivered`) so mid-stream size changes are detected. Decode thread only.
    struct Shown {
        int x = 0, y = 0, width = 0, height = 0;
        bool operator==(const Shown &other) const {
            return x == other.x && y == other.y && width == other.width && height == other.height;
        }
    };
    Shown shown;
    bool delivered = false;
    long long answers = 0;  // Count of frames and stream-change events returned by `ProcessOutput`.

    std::vector<IMFSample *> slots;  // Per-slot held MFT sample (null when using `own[slot]`).
    std::deque<int> free_slots;
};

// Releases all deferred MFT samples whose async Vulkan copies have completed.
void sweep(Decoder *d) {
    std::vector<IMFSample *> back;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        back = d->deferred.take_done();
    }
    for (IMFSample *sample : back) sample->Release();
}

// Background thread releasing deferred MFT samples as soon as their async copies finish.
void sweep_thread(Decoder *d) {
    while (true) {
        uint64_t first = 0;
        {
            std::unique_lock<std::mutex> guard(d->mutex);
            d->changed.wait(guard, [d] { return d->sweeper_stops || !d->deferred.empty(); });
            if (d->sweeper_stops) return;
            first = d->deferred.first();
        }
        // Poll in 50 ms slices so `sweeper_stops` is noticed promptly.
        if (handover::timeline_wait(first, 50000000ull) == handover::TimelineWait::failed) break;
        sweep(d);
    }
    // Timeline wait failed (device lost): fail decoding and release all deferred samples so nothing deadlocks.
    d->fail(kCopyFailed);
    std::vector<IMFSample *> back;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        back = d->deferred.take_all();
    }
    for (IMFSample *sample : back) sample->Release();
}

int take_slot(Decoder *d) {
    std::unique_lock<std::mutex> guard(d->mutex);
    d->changed.wait(guard, [d] { return !d->free_slots.empty() || d->aborted || d->failed; });
    if (d->aborted || d->failed) return -1;
    const int slot = d->free_slots.front();
    d->free_slots.pop_front();
    return slot;
}

// Waits until the Vulkan timeline semaphore reaches `value`; returns false if decoding stops or stalls.
bool wait_timeline(Decoder *d, uint64_t value) {
    StuckWatch watch(*d);
    while (true) {
        const handover::TimelineWait answer = handover::timeline_wait(value, 100000000ull);  // 100 ms polling slice.
        if (answer == handover::TimelineWait::reached) return true;
        if (answer == handover::TimelineWait::failed) d->fail(kCopyFailed);
        if (d->stopped() || watch.gave_up()) return false;
    }
}

// Copies a texture-array slice (or excess sample) into `d->own[slot]` so the MFT sample can be freed immediately.
bool deliver_copied(Decoder *d, IMFSample *sample, ID3D11Texture2D *texture, UINT subresource, long long pts,
                    int slot) {
    Decoder::Own &own = d->own[static_cast<size_t>(slot)];
    const UINT width = static_cast<UINT>(d->params.crop_w), height = static_cast<UINT>(d->params.crop_h);
    handover::Slots &slots = d->hand_over->slots;
    if (!own.texture) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = width;
        desc.Height = height;
        desc.MipLevels = desc.ArraySize = 1;
        desc.Format = handover::d3d11_format(d->params);
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
        std::string why;
        HANDLE handle = nullptr;
        if (FAILED(d->device->CreateTexture2D(&desc, nullptr, &own.texture))
            || !(handle = handover::shared_handle(own.texture))
            || (own.source = slots.source_of(handle, width, height, why)) < 0) {
            texture->Release();
            sample->Release();
            d->fail("the decoder's pictures cannot be handed over" + (why.empty() ? std::string() : ": " + why));
            return false;
        }
    }
    if (!wait_timeline(d, own.busy)) {
        texture->Release();
        sample->Release();
        return false;
    }
    const D3D11_BOX box{static_cast<UINT>(d->params.crop_x), static_cast<UINT>(d->params.crop_y), 0,
                        static_cast<UINT>(d->params.crop_x + d->params.crop_w),
                        static_cast<UINT>(d->params.crop_y + d->params.crop_h), 1};
    d->multithread->Enter();
    d->immediate->CopySubresourceRegion(own.texture, 0, 0, 0, 0, texture, subresource, &box);
    const UINT64 copied = d->hand_over->signal();
    d->multithread->Leave();
    texture->Release();
    sample->Release();
    slots.hold(slot, own.source, 0, 0);
    d->hand_over->expect(slot, pts, copied);
    return d->hand_over->confirm(false);
}

// Takes ownership of a decoded MFT `sample` and holds its D3D11 texture (or copies it to `own[slot]`) in a slot.
bool deliver(Decoder *d, IMFSample *sample) {
    LONGLONG pts = 0;
    sample->GetSampleTime(&pts);
    IMFMediaBuffer *buffer = nullptr;
    IMFDXGIBuffer *dxgi = nullptr;
    ID3D11Texture2D *texture = nullptr;
    UINT subresource = 0;
    if (FAILED(sample->GetBufferByIndex(0, &buffer))
        || FAILED(buffer->QueryInterface(__uuidof(IMFDXGIBuffer), reinterpret_cast<void **>(&dxgi)))
        || FAILED(dxgi->GetResource(__uuidof(ID3D11Texture2D), reinterpret_cast<void **>(&texture)))
        || FAILED(dxgi->GetSubresourceIndex(&subresource))) {
        release(texture);
        release(dxgi);
        release(buffer);
        sample->Release();
        d->fail("the decoder's picture is not on the GPU");
        return false;
    }
    release(dxgi);
    release(buffer);
    D3D11_TEXTURE2D_DESC desc{};
    texture->GetDesc(&desc);
    const HANDLE handle =
        desc.MipLevels == 1 && subresource < desc.ArraySize ? handover::shared_handle(texture) : nullptr;
    if (desc.Format != handover::d3d11_format(d->params) || static_cast<int>(desc.Width) < d->params.width
        || static_cast<int>(desc.Height) < d->params.height || !handle) {
        char text[200];
        snprintf(text, sizeof text, "the decoder's picture cannot be handed over (%ux%u format %d, array %u, misc 0x%x)",
                 desc.Width, desc.Height, static_cast<int>(desc.Format), desc.ArraySize, desc.MiscFlags);
        texture->Release();
        sample->Release();
        d->fail(text);
        return false;
    }
    // Acquire a free slot before counting held samples so waiting for a slot reflects any samples freed meanwhile.
    bool full;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        full = d->free_slots.empty();
    }
    const int slot = d->hand_over->confirm(full) ? take_slot(d) : -1;
    if (slot < 0) {
        texture->Release();
        sample->Release();
        return false;
    }
    size_t held;  // Active MFT samples held in `slots` and `deferred` (capped by `kMostHeld`).
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        held = d->deferred.size();
        for (IMFSample *kept : d->slots) held += kept != nullptr;
    }
    if (desc.ArraySize > 1 || held >= Decoder::kMostHeld)
        return deliver_copied(d, sample, texture, subresource, pts, slot);
    std::string why;
    const int source = d->hand_over->slots.source_of(handle, desc.Width, desc.Height, why);
    if (source < 0) {
        texture->Release();
        sample->Release();
        d->fail("Vulkan cannot read the decoder's pictures: " + why);
        return false;
    }
    const int left = d->params.crop_x, top = d->params.crop_y;
    d->multithread->Enter();
    const UINT64 decoded = d->hand_over->touch(texture, subresource, left, top);
    d->multithread->Leave();
    texture->Release();
    d->hand_over->slots.hold(slot, source, left, top);
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        d->slots[slot] = sample;
    }
    d->hand_over->expect(slot, pts, decoded);
    return d->hand_over->confirm(false);
}

// Returns the visible aperture of `type` (minimum display aperture, else geometric aperture, else coded frame size).
Decoder::Shown shown_area(IMFMediaType *type) {
    MFVideoArea area{};
    UINT32 size = 0;
    for (const GUID &aperture : {MF_MT_MINIMUM_DISPLAY_APERTURE, MF_MT_GEOMETRIC_APERTURE}) {
        if (SUCCEEDED(type->GetBlob(aperture, reinterpret_cast<UINT8 *>(&area), sizeof area, &size))
            && size == sizeof area) {
            return {area.OffsetX.value, area.OffsetY.value, static_cast<int>(area.Area.cx),
                    static_cast<int>(area.Area.cy)};
        }
    }
    UINT32 width = 0, height = 0;
    MFGetAttributeSize(type, MF_MT_FRAME_SIZE, &width, &height);
    return {0, 0, static_cast<int>(width), static_cast<int>(height)};
}

bool set_output_type(Decoder *d) {
    const GUID wanted = d->params.bit_depth > 8 ? MFVideoFormat_P010 : MFVideoFormat_NV12;
    for (DWORD i = 0;; ++i) {
        IMFMediaType *type = nullptr;
        HRESULT hr = d->mft->GetOutputAvailableType(0, i, &type);
        if (FAILED(hr)) {
            d->fail(hr_text("the decoder gives no NV12/P010 pictures", hr));
            return false;
        }
        GUID subtype{};
        type->GetGUID(MF_MT_SUBTYPE, &subtype);
        if (subtype == wanted) {
            const Decoder::Shown area = shown_area(type);
            if (d->delivered && !(area == d->shown)) {
                // Dimensions changed mid-stream; fail with `FAILURE_SIZE_CHANGES` to trigger software per-frame scaling.
                char text[192];
                snprintf(text, sizeof text,
                         "the video's picture size changes partway through (%dx%d at %d,%d -> %dx%d at %d,%d)",
                         d->shown.width, d->shown.height, d->shown.x, d->shown.y, area.width, area.height, area.x,
                         area.y);
                type->Release();
                d->fail({FAILURE_SIZE_CHANGES, text});
                return false;
            }
            d->shown = area;
            hr = d->mft->SetOutputType(0, type, 0);
            type->Release();
            if (FAILED(hr)) {
                d->fail(hr_text("the decoder's output could not be set", hr));
                return false;
            }
            return true;
        }
        type->Release();
    }
}

// Drains all currently available output samples and stream-change events from the MFT.
bool pull(Decoder *d) {
    while (!d->stopped()) {
        MFT_OUTPUT_DATA_BUFFER out{};
        DWORD status = 0;
        HRESULT hr = d->mft->ProcessOutput(0, 1, &out, &status);
        if (out.pEvents) out.pEvents->Release();
        if (hr == MF_E_TRANSFORM_NEED_MORE_INPUT) return true;
        if (SUCCEEDED(hr) || hr == MF_E_TRANSFORM_STREAM_CHANGE) d->answers++;
        if (hr == MF_E_TRANSFORM_STREAM_CHANGE) {
            if (out.pSample) out.pSample->Release();
            if (!set_output_type(d)) return false;
            continue;
        }
        if (FAILED(hr)) {
            if (out.pSample) out.pSample->Release();
            d->fail(hr_text("the GPU's decoder failed", hr));
            return false;
        }
        if (out.pSample && !d->delivered) {
            // Require aperture origin at (0, 0); non-zero display offsets fall back to FFmpeg.
            if (d->shown.x != 0 || d->shown.y != 0) {
                char text[160];
                snprintf(text, sizeof text, "the decoder shows its pictures from %d,%d, not from their top left",
                         d->shown.x, d->shown.y);
                out.pSample->Release();
                d->fail(text);
                return false;
            }
            // Allow coded 16-pixel macroblock padding (e.g. 1088 for 1080); reject larger or smaller mismatches.
            const auto other_size = [](int shown, int video) { return shown < video || shown > ((video + 15) & ~15); };
            if (other_size(d->shown.width, d->params.width) || other_size(d->shown.height, d->params.height)) {
                out.pSample->Release();
                d->fail(wrong_size(d->shown.width, d->shown.height, d->params));
                return false;
            }
            d->delivered = true;
        }
        if (out.pSample && !deliver(d, out.pSample)) return false;
    }
    return false;
}

// Initializes Vulkan direct texture hand-over (no fallback slot buffers; all frames are held or copied to `own`).
bool start_handover(Decoder *d, std::string &why) {
    handover::D3d11HandOver &h = d->hand_over.emplace(*d);
    if (!h.start(d->device, d->params, why)) return false;
    if (!h.slots.make(d->params, nullptr, why)) return false;
    if (!h.slots.can_hold()) {  // Requires `amf_direct.slang` compute pipelines.
        why = "Vulkan cannot read the decoder's pictures where they are";
        return false;
    }
    return true;
}

// Finds and configures a D3D11-aware synchronous Media Foundation decoder MFT for `codec`.
IMFTransform *open_mft(int codec, int bit_depth, int width, int height, IMFDXGIDeviceManager *manager, int pool,
                       std::string &why) {
    const GUID *subtype = mf_codec(codec);
    if (!subtype || (codec == CODEC_H264 && bit_depth > 8)) {
        why = "not a codec Media Foundation's decoder is asked for";
        return nullptr;
    }
    MFT_REGISTER_TYPE_INFO input{MFMediaType_Video, *subtype};
    IMFActivate **activates = nullptr;
    UINT32 count = 0;
    HRESULT hr = MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER,
                           &input, nullptr, &activates, &count);
    IMFTransform *mft = nullptr;
    for (UINT32 i = 0; SUCCEEDED(hr) && i < count; ++i) {
        IMFTransform *candidate = nullptr;
        if (!mft && SUCCEEDED(activates[i]->ActivateObject(__uuidof(IMFTransform), reinterpret_cast<void **>(&candidate)))) {
            IMFAttributes *attributes = nullptr;
            UINT32 aware = 0;
            if (SUCCEEDED(candidate->GetAttributes(&attributes)) && attributes)
                attributes->GetUINT32(MF_SA_D3D11_AWARE, &aware);
            release(attributes);
            if (aware && (!manager || SUCCEEDED(candidate->ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER,
                                                                          reinterpret_cast<ULONG_PTR>(manager)))))
                mft = candidate;
            else
                candidate->Release();
        }
        activates[i]->Release();
    }
    CoTaskMemFree(activates);
    if (!mft) {
        why = "no Media Foundation decoder decodes this codec on the GPU";
        return nullptr;
    }
    IMFMediaType *type = nullptr;
    MFCreateMediaType(&type);
    type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    type->SetGUID(MF_MT_SUBTYPE, *subtype);
    MFSetAttributeSize(type, MF_MT_FRAME_SIZE, static_cast<UINT32>(width), static_cast<UINT32>(height));
    type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    hr = mft->SetInputType(0, type, 0);
    type->Release();
    if (FAILED(hr)) {
        why = hr_text("Media Foundation's decoder does not decode this video", hr);
        mft->Release();
        return nullptr;
    }
    IMFAttributes *output = nullptr;
    if (SUCCEEDED(mft->GetOutputStreamAttributes(0, &output)) && output) {
        // Request KMT-shareable textures for Vulkan import and extra pool headroom for held/deferred samples.
        output->SetUINT32(MF_SA_D3D11_SHARED_WITHOUT_MUTEX, TRUE);
        output->SetUINT32(MF_SA_MINIMUM_OUTPUT_SAMPLE_COUNT, static_cast<UINT32>(pool + 8));
        output->Release();
    }
    return mft;
}

void destroy(Decoder *d) {
    if (d->sweeper.joinable()) {
        {
            std::lock_guard<std::mutex> guard(d->mutex);
            d->sweeper_stops = true;
            d->changed.notify_all();
        }
        d->sweeper.join();
    }
    if (d->hand_over) d->hand_over->slots.finish_copies();
    for (IMFSample *sample : d->slots)
        if (sample) sample->Release();
    for (IMFSample *sample : d->deferred.take_all()) sample->Release();
    d->hand_over.reset();  // Destroy Vulkan texture imports before releasing the underlying D3D11 textures.
    for (Decoder::Own &own : d->own) release(own.texture);
    if (d->mft) {
        if (d->streaming) d->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
        d->mft->ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, 0);
    }
    release(d->mft);
    release(d->manager);
    release(d->multithread);
    release(d->immediate);
    release(d->device);
    delete d;
}

}  // namespace

// --------------------------------------------------------------------- API

// Every decoder in `mf_frames` uses GPU hand-over.
handover::D3d11HandOver *hand_over_of(void *decoder) { return &*static_cast<Decoder *>(decoder)->hand_over; }

NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    std::string text;
    if (!start_mf(text)) {
        copy_text(error, error_size, text);
        return nullptr;
    }
    if (!params_valid(*params) || params->widen || !mf_codec(params->codec) || !params->handover || is_scaled(*params)
        || (params->crop_w & 1) || (params->crop_h & 1)) {
        copy_text(error, error_size, "Media Foundation's decoder hands its pictures over only, not scaled");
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
    d->device = amd_video_device(params->device, text);
    bool ok = d->device != nullptr;
    if (ok) {
        d->device->GetImmediateContext(&d->immediate);
        ok = SUCCEEDED(d->device->QueryInterface(__uuidof(ID3D10Multithread), reinterpret_cast<void **>(&d->multithread)));
        if (ok) d->multithread->SetMultithreadProtected(TRUE);
        ok = ok && SUCCEEDED(MFCreateDXGIDeviceManager(&d->token, &d->manager))
             && SUCCEEDED(d->manager->ResetDevice(d->device, d->token));
        if (!ok) text = "Media Foundation could not use the GPU";
    }
    ok = ok && (d->mft = open_mft(params->codec, params->bit_depth, params->width, params->height, d->manager,
                                  params->pool, text)) != nullptr;
    if (ok) {
        // Set an initial output type (preferring NV12/P010; 10-bit P010 may only appear on the first stream change).
        IMFMediaType *type = nullptr;
        const GUID wanted = params->bit_depth > 8 ? MFVideoFormat_P010 : MFVideoFormat_NV12;
        IMFMediaType *first = nullptr;
        for (DWORD i = 0; SUCCEEDED(d->mft->GetOutputAvailableType(0, i, &type)); ++i) {
            GUID subtype{};
            type->GetGUID(MF_MT_SUBTYPE, &subtype);
            if (subtype == wanted) {
                release(first);
                first = type;
                break;
            }
            if (!first)
                first = type;
            else
                type->Release();
        }
        if (first) {
            d->shown = shown_area(first);
            ok = SUCCEEDED(d->mft->SetOutputType(0, first, 0));
            first->Release();
            if (!ok) text = "the decoder's output could not be set";
        }
    }
    if (ok) {
        MFT_OUTPUT_STREAM_INFO stream{};
        ok = SUCCEEDED(d->mft->GetOutputStreamInfo(0, &stream))
             && (stream.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES));
        if (!ok) text = "Media Foundation's decoder does not keep its pictures on the GPU";
    }
    ok = ok && start_handover(d, text);
    if (ok) {
        d->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
        d->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        d->streaming = true;
    }
    if (!ok) {
        copy_text(error, error_size, text);
        destroy(d);
        return nullptr;
    }
    d->slots.assign(params->pool, nullptr);
    d->own.resize(static_cast<size_t>(params->pool));
    for (int slot = 0; slot < params->pool; slot++) d->free_slots.push_back(slot);
    try {
        d->sweeper = std::thread(sweep_thread, d);
    } catch (...) {
        copy_text(error, error_size, "a thread could not be started");
        destroy(d);
        return nullptr;
    }
    return d;
}

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    sweep(d);
    const size_t before = d->first_packet ? d->extradata.size() : 0;
    d->first_packet = false;
    IMFSample *sample = nullptr;
    IMFMediaBuffer *buffer = nullptr;
    BYTE *bytes = nullptr;
    HRESULT hr = MFCreateSample(&sample);
    if (SUCCEEDED(hr)) hr = MFCreateMemoryBuffer(static_cast<DWORD>(before + size), &buffer);
    if (SUCCEEDED(hr)) hr = buffer->Lock(&bytes, nullptr, nullptr);
    if (SUCCEEDED(hr)) {
        if (before) memcpy(bytes, d->extradata.data(), before);
        memcpy(bytes + before, data, static_cast<size_t>(size));
        buffer->Unlock();
        buffer->SetCurrentLength(static_cast<DWORD>(before + size));
        hr = sample->AddBuffer(buffer);
    }
    if (SUCCEEDED(hr)) hr = sample->SetSampleTime(pts);
    release(buffer);
    if (FAILED(hr)) {
        release(sample);
        d->fail(hr_text("a packet could not be given to the decoder", hr));
        return NVF_ERROR;
    }
    StuckWatch watch(*d);
    while (!d->stopped()) {
        hr = d->mft->ProcessInput(0, sample, 0);
        if (hr == MF_E_NOTACCEPTING) {  // Drain ready outputs before retrying input.
            const long long before_pull = d->answers;
            if (!pull(d) || watch.gave_up()) break;
            if (d->answers == before_pull) Sleep(1);  // Avoid busy-spinning when MFT neither accepts nor emits.
            continue;
        }
        if (FAILED(hr)) d->fail(hr_text("the GPU's decoder refused a packet", hr));
        break;
    }
    sample->Release();
    if (!d->stopped()) pull(d);
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        d->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
        const HRESULT hr = d->mft->ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
        if (FAILED(hr))
            d->fail(hr_text("finishing the video failed", hr));
        else if (pull(d))
            d->hand_over->confirm(true);
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ended = true;
    d->changed.notify_all();
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

NVF_API int nvf_download(void *handle, int slot, void *host) {
    handover::D3d11HandOver &h = *static_cast<Decoder *>(handle)->hand_over;
    return h.result(h.slots.download(slot, host));
}

// Exposes a held slot's shared D3D11 KMT texture handle, dimensions, and crop origin for Vulkan VMAF (`vv_pictures`).
// The texture remains valid until `nvf_release`.
NVF_API int nvf_slot_texture(void *handle, int slot, void **texture, unsigned *width, unsigned *height, int *x,
                             int *y) {
    Decoder *d = static_cast<Decoder *>(handle);
    const handover::Slots &slots = d->hand_over->slots;
    if (!slots.holds(slot)) return NVF_ERROR;
    const handover::Slots::Held &held = slots.held[static_cast<size_t>(slot)];
    const handover::Source &source = slots.sources[static_cast<size_t>(held.source)];
    *texture = source.handle;
    *width = source.width;
    *height = source.height;
    *x = held.x;
    *y = held.y;
    return 0;
}

// Releases `slot` back to `free_slots` (called on consumer thread); defers MFT sample release until async copies finish.
NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    IMFSample *sample;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        const uint64_t copied = d->hand_over->slots.copy_pending(slot);
        sample = d->slots[slot];
        d->slots[slot] = nullptr;
        if (!sample) {
            d->own[static_cast<size_t>(slot)].busy = copied;  // Record copy timeline for per-slot `own` texture.
        } else if (copied && !handover::timeline_reached(copied)) {
            d->deferred.add(sample, copied);
            sample = nullptr;
        }
        d->hand_over->slots.unhold(slot);
        d->free_slots.push_back(slot);
        d->changed.notify_all();
    }
    if (sample) sample->Release();
}

NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API int nvf_failure_kind(void *handle) { return static_cast<Decoder *>(handle)->kind(); }

NVF_API int nvf_scale_note(void *, char *out, int size) {
    copy_text(out, size, "");
    return 0;
}

NVF_API int nvf_supports(int, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    std::string text;
    if (!start_mf(text)) {
        copy_text(error, error_size, text);
        return 0;
    }
    IMFTransform *mft = open_mft(codec, bit_depth, width, height, nullptr, 1, text);
    if (!mft) {
        copy_text(error, error_size, text);
        return 0;
    }
    mft->Release();
    return 1;
}

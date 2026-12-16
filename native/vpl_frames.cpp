// vpl_frames: decodes a video on an Intel GPU with Intel's Video Processing
// Library (oneVPL) and hands back its pictures cropped and laid out as the
// GPU metrics read them. It is the Intel counterpart of nvdec_frames.cpp,
// with the same C API (decoder_abi.h).
//
// oneVPL parses the stream itself, as NVIDIA's decoder does: the app feeds
// it the packets FFmpeg copies out of the container (cpp/core/src/
// gpu_frames.cpp) with their timestamps, and gets the pictures back in
// display order, in system memory. On Intel's integrated GPUs that is the
// GPU's own memory, filled by the GPU. nvf_download then makes the one CPU pass a
// picture costs: the crop's luma copied, U and V split out of their
// interleaved plane, 10-bit samples aligned as asked (convert_frame), straight
// into the caller's buffer (Vship's). The samples are moved, never computed:
// Intel's decoder through oneVPL gives FFmpeg's CPU decode, sample for sample
// (checked against it frame by frame).
//
// A 4:2:2 or 4:4:4 picture (H.265; nvf_open_stream) comes packed, its Y, U
// and V in one plane (packed_pictures.h), and the CPU crops, copies and scales
// it as the software decoder does its own (software/planar_pictures.h), 4:2:0
// chroma made of it where that is asked.
//
// 4:2:0 pictures that are scaled stay on the GPU instead (video memory): each
// is scaled there by d3d11_scale.h's shader as soon as it is decoded, and only
// the scaled picture comes to system memory, into the slot's own buffer.
// The first pictures are scaled on the CPU as well and compared; if the GPU
// cannot scale them, or its picture is ever not the CPU's, the CPU scales
// the rest (gpu_scale::CheckedScaler).
//
// libvpl.dll, the oneVPL dispatcher, comes with Intel's graphics driver
// (System32), and finds the driver's runtime; it is loaded at run time, and
// this library links nothing. The headers in native/onevpl are oneVPL's
// (MIT).
//
// oneVPL's session is used from one thread only, the one calling nvf_push and
// nvf_finish: it decodes, waits for each picture, maps it, and gives back the
// pictures the caller has released. nvf_pop / nvf_download / nvf_release come
// from another thread and touch only mapped memory and the queues.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "d3d11_scale.h"
#include "frame_queue.h"
#include "gpu_frames.h"
#include "onevpl/vpl/mfxdispatcher.h"
#include "onevpl/vpl/mfxvideo.h"
#include "packed_pictures.h"
#include "software/planar_pictures.h"
#include "video_device.h"

namespace {

// ------------------------------------------------------------- the library

struct Vpl {
    HMODULE dll = nullptr;
    decltype(&MFXLoad) Load;
    decltype(&MFXUnload) Unload;
    decltype(&MFXCreateConfig) CreateConfig;
    decltype(&MFXSetConfigFilterProperty) SetConfigFilterProperty;
    decltype(&MFXCreateSession) CreateSession;
    decltype(&MFXEnumImplementations) EnumImplementations;
    decltype(&MFXDispReleaseImplDescription) ReleaseImplDescription;
    decltype(&MFXClose) Close;
    decltype(&MFXVideoCORE_SetHandle) SetHandle;
    decltype(&MFXVideoDECODE_DecodeHeader) DecodeHeader;
    decltype(&MFXVideoDECODE_Init) Init;
    decltype(&MFXVideoDECODE_DecodeFrameAsync) DecodeFrameAsync;
    decltype(&MFXVideoDECODE_Close) DecodeClose;
};

Vpl g_vpl;
std::mutex g_vpl_lock;
bool g_vpl_loaded = false;
std::string g_vpl_error;

template <typename T>
bool load_symbol(HMODULE module, T &target, const char *name) {
    target = reinterpret_cast<T>(reinterpret_cast<void *>(GetProcAddress(module, name)));
    if (!target) g_vpl_error = std::string("Intel's video library has no ") + name;
    return target != nullptr;
}

bool load_vpl() {
    std::lock_guard<std::mutex> lock(g_vpl_lock);
    if (g_vpl_loaded) return true;
    if (!g_vpl_error.empty()) return false;
    Vpl &v = g_vpl;
    // System32's: the copy Intel's driver installs.
    v.dll = LoadLibraryExW(L"libvpl.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!v.dll) {
        g_vpl_error = "libvpl.dll (Intel's video library, installed with Intel's graphics driver) is not installed";
        return false;
    }
    bool ok = load_symbol(v.dll, v.Load, "MFXLoad") && load_symbol(v.dll, v.Unload, "MFXUnload")
              && load_symbol(v.dll, v.CreateConfig, "MFXCreateConfig")
              && load_symbol(v.dll, v.SetConfigFilterProperty, "MFXSetConfigFilterProperty")
              && load_symbol(v.dll, v.CreateSession, "MFXCreateSession") && load_symbol(v.dll, v.Close, "MFXClose")
              && load_symbol(v.dll, v.SetHandle, "MFXVideoCORE_SetHandle")
              && load_symbol(v.dll, v.EnumImplementations, "MFXEnumImplementations")
              && load_symbol(v.dll, v.ReleaseImplDescription, "MFXDispReleaseImplDescription")
              && load_symbol(v.dll, v.DecodeHeader, "MFXVideoDECODE_DecodeHeader")
              && load_symbol(v.dll, v.Init, "MFXVideoDECODE_Init")
              && load_symbol(v.dll, v.DecodeFrameAsync, "MFXVideoDECODE_DecodeFrameAsync")
              && load_symbol(v.dll, v.DecodeClose, "MFXVideoDECODE_Close");
    if (ok) g_vpl_loaded = true;
    return ok;
}

mfxU32 vpl_codec(int codec) {
    switch (codec) {
    case CODEC_H264: return MFX_CODEC_AVC;
    case CODEC_HEVC: return MFX_CODEC_HEVC;
    case CODEC_AV1: return MFX_CODEC_AV1;
    default: return 0;
    }
}

std::string status_text(mfxStatus status) {
    return "oneVPL status " + std::to_string(static_cast<int>(status));
}

bool set_filter(mfxLoader loader, const char *name, mfxVariantType type, mfxU32 value) {
    mfxConfig config = g_vpl.CreateConfig(loader);
    if (!config) return false;
    mfxVariant variant{};
    variant.Version.Version = MFX_VARIANT_VERSION;
    variant.Type = type;
    if (type == MFX_VARIANT_TYPE_U16) {
        variant.Data.U16 = static_cast<mfxU16>(value);
    } else {
        variant.Data.U32 = value;
    }
    return g_vpl.SetConfigFilterProperty(config, reinterpret_cast<const mfxU8 *>(name), variant) == MFX_ERR_NONE;
}

// Intel's GPU decoders, found once for the process. Loading the library and
// asking what it has takes about 0.6 s. Don't do it for each question: a
// comparison then does it four times before its first picture (for each
// video, once to ask whether it is decoded and once to open its decoder).
// The loader is kept, as sessions for any number of decoders are made from
// one, and so is what each implementation decodes, and on which GPU.
struct Decodes {
    mfxU32 codec, format, max_width, max_height;
};

struct Implementation {
    std::vector<Decodes> decodes;
    std::optional<LUID> adapter;  // its GPU, as Windows names it, where oneVPL says
};

struct Implementations {
    mfxLoader loader{};
    std::vector<Implementation> decoders;  // by implementation index
    std::string error;
};

std::optional<LUID> adapter_of(mfxLoader loader, mfxU32 index) {
    mfxExtendedDeviceId *gpu = nullptr;
    if (g_vpl.EnumImplementations(loader, index, MFX_IMPLCAPS_DEVICE_ID_EXTENDED, reinterpret_cast<mfxHDL *>(&gpu))
            != MFX_ERR_NONE
        || !gpu)
        return std::nullopt;
    std::optional<LUID> adapter;
    if (gpu->LUIDValid) {
        static_assert(sizeof(LUID) == sizeof gpu->DeviceLUID, "both are Windows' 8 bytes");
        memcpy(&adapter.emplace(), gpu->DeviceLUID, sizeof(LUID));
    }
    g_vpl.ReleaseImplDescription(loader, gpu);
    return adapter;
}

const Implementations &implementations() {
    static Implementations found;
    static std::once_flag once;
    std::call_once(once, [] {
        found.loader = g_vpl.Load();
        if (!found.loader) {
            found.error = "Intel's video library could not start";
            return;
        }
        bool filtered = set_filter(found.loader, "mfxImplDescription.Impl", MFX_VARIANT_TYPE_U32, MFX_IMPL_TYPE_HARDWARE)
                        && set_filter(found.loader, "mfxImplDescription.VendorID", MFX_VARIANT_TYPE_U32, 0x8086);
        // The decoded pictures are copied to system memory by the GPU, where it can.
        set_filter(found.loader, "DeviceCopy", MFX_VARIANT_TYPE_U16, MFX_GPUCOPY_ON);
        for (mfxU32 index = 0; filtered; index++) {
            mfxImplDescription *description = nullptr;
            if (g_vpl.EnumImplementations(found.loader, index, MFX_IMPLCAPS_IMPLDESCSTRUCTURE,
                                          reinterpret_cast<mfxHDL *>(&description)) != MFX_ERR_NONE
                || !description)
                break;
            std::vector<Decodes> list;
            const mfxDecoderDescription &decoders = description->Dec;
            for (int c = 0; c < decoders.NumCodecs; c++) {
                const auto &decoder = decoders.Codecs[c];
                for (int profile = 0; profile < decoder.NumProfiles; profile++) {
                    for (int m = 0; m < decoder.Profiles[profile].NumMemTypes; m++) {
                        const auto &memory = decoder.Profiles[profile].MemDesc[m];
                        for (int f = 0; f < memory.NumColorFormats; f++)
                            list.push_back({decoder.CodecID, memory.ColorFormats[f], memory.Width.Max, memory.Height.Max});
                    }
                }
            }
            g_vpl.ReleaseImplDescription(found.loader, description);
            found.decoders.push_back({std::move(list), adapter_of(found.loader, index)});
        }
        if (found.decoders.empty()) found.error = "no Intel GPU decoder";
    });
    return found;
}

// Has the session decode on a Direct3D device of ours, made without the
// driver's low-priority threads (video_device.h). Null where that cannot be:
// oneVPL then makes its own, and scaled pictures are scaled on the CPU
// (start_decoder).
ID3D11Device *give_device(mfxSession session, const std::optional<LUID> &adapter) {
    ID3D11Device *device = adapter ? video_device_on(*adapter) : nullptr;
    if (device && g_vpl.SetHandle(session, MFX_HANDLE_D3D11_DEVICE, device) != MFX_ERR_NONE) {
        device->Release();
        device = nullptr;
    }
    return device;
}

// The decoder's pictures of a video of ChromaFormat `chroma`.
mfxU32 surface_format(int bit_depth, int chroma) {
    if (chroma == CHROMA_444) return bit_depth > 8 ? MFX_FOURCC_Y410 : MFX_FOURCC_AYUV;
    if (chroma == CHROMA_422) return bit_depth > 8 ? MFX_FOURCC_Y210 : MFX_FOURCC_YUY2;
    return bit_depth > 8 ? MFX_FOURCC_P010 : MFX_FOURCC_NV12;
}

// oneVPL's number of a ChromaFormat.
mfxU16 chroma_format(int chroma) {
    return chroma == CHROMA_444   ? MFX_CHROMAFORMAT_YUV444
           : chroma == CHROMA_422 ? MFX_CHROMAFORMAT_YUV422
                                  : MFX_CHROMAFORMAT_YUV420;
}

// Whether a GPU's decoder takes `codec` with pictures in `format` at this size, from its published capabilities.
bool decodes(const Implementation &implementation, mfxU32 codec, mfxU32 format, int width, int height) {
    for (const Decodes &entry : implementation.decodes) {
        if (entry.codec == codec && entry.format == format && static_cast<mfxU32>(width) <= entry.max_width
            && static_cast<mfxU32>(height) <= entry.max_height)
            return true;
    }
    return false;
}

// A session on Intel's GPU decoder for the video of `p`, its pictures in
// `format` (the first implementation that decodes it), with the device given
// to it, or the reason there is none.
bool open_session(const Params &p, mfxU32 format, mfxSession *session, ID3D11Device **device, std::string &error) {
    *session = nullptr;
    const Implementations &found = implementations();
    if (!found.error.empty()) {
        error = found.error;
        return false;
    }
    mfxStatus status = MFX_ERR_UNSUPPORTED;
    for (size_t index = 0; index < found.decoders.size(); index++) {
        if (!decodes(found.decoders[index], vpl_codec(p.codec), format, p.width, p.height)) continue;
        // Sessions are made one at a time: the two videos' decoders are
        // opened from different threads.
        static std::mutex making;
        std::lock_guard<std::mutex> lock(making);
        status = g_vpl.CreateSession(found.loader, static_cast<mfxU32>(index), session);
        if (status == MFX_ERR_NONE) {
            *device = give_device(*session, found.decoders[index].adapter);
            return true;
        }
    }
    error = "no Intel GPU decoder for this video (" + status_text(status) + ")";
    *session = nullptr;
    return false;
}

// ----------------------------------------------------------------- decoder

// Timestamps travel through oneVPL unsigned, MFX_TIMESTAMP_UNKNOWN being all
// ones: moved well above zero, negative ones are safe too.
constexpr long long kPtsOffset = 1LL << 48;

// What a slot holds of a picture that is not 4:2:0, beside the decoder's own: made as soon as it is decoded, on the
// feeding thread, while the caller scores the pictures before it.
struct MadePicture {
    std::vector<uint8_t> chroma;  // 4:2:0, U then V (make_420_chroma)
    std::vector<uint8_t> scaled;  // the whole picture, the decoder's given back
};

struct Decoder : FrameQueue {
    Params params{};
    StreamFormat format{};  // the video's chroma and that of the pictures handed back: 4:2:0 but for nvf_open_stream
    std::vector<unsigned char> extradata;
    PlaneScaler scaler;  // when the pictures are scaled (on the CPU)
    PlaneScaler halver;  // when 4:2:0 chroma is made
    std::vector<MadePicture> made;  // by slot, of a video that is not 4:2:0
    std::vector<uint16_t> unpacked;  // a Y410 picture's planes, for the feeding thread to read
    gpu_scale::CheckedScaler scaled;  // the pictures decoded to video memory and scaled (started: there are some)
    mfxSession session = nullptr;
    ID3D11Device *device = nullptr;  // ours, the session decodes on it until it closes; null: oneVPL's own
    mfxVideoParam video{};
    bool header = false, initialized = false;
    std::vector<mfxU8> stream;  // the bitstream buffer oneVPL reads from
    mfxBitstream bitstream{};
    // Pictures decoded and not yet waited for, oldest first (feeding thread only).
    std::deque<mfxFrameSurface1 *> in_flight;

    std::vector<mfxFrameSurface1 *> slots;  // slot -> mapped picture, or null
    std::deque<int> free_slots;
    std::deque<int> returned;  // released by the caller; given back to oneVPL by the feeding thread

    bool packed() const { return format.chroma != CHROMA_420; }
    bool y410() const { return format.chroma == CHROMA_444 && params.bit_depth > 8; }
    // Whether 4:2:0 chroma is made of the video's 4:2:2 or 4:4:4.
    bool makes_chroma() const { return !params.luma_only && format.out_chroma != format.chroma; }
};

void give_back(mfxFrameSurface1 *surface) {
    surface->FrameInterface->Unmap(surface);
    surface->FrameInterface->Release(surface);
}

// Gives the pictures the caller has released back to oneVPL (feeding thread).
void recycle(Decoder *d) {
    std::vector<mfxFrameSurface1 *> back;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        while (!d->returned.empty()) {
            int slot = d->returned.front();
            d->returned.pop_front();
            if (d->slots[slot]) back.push_back(d->slots[slot]);  // a scaled picture is its buffer's
            d->slots[slot] = nullptr;
            d->free_slots.push_back(slot);
            d->changed.notify_all();
        }
    }
    for (mfxFrameSurface1 *surface : back) give_back(surface);
}

// A free slot, once there is one; -1 when decoding has stopped.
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

// A picture in video memory, scaled on the GPU into `out`, or why not.
bool scale_on_gpu(Decoder *d, mfxFrameSurface1 *surface, uint8_t *out, std::string &why) {
    mfxHDL resource = nullptr;
    mfxResourceType type{};
    if (surface->FrameInterface->GetNativeHandle(surface, &resource, &type) != MFX_ERR_NONE || !resource
        || type != MFX_RESOURCE_DX11_TEXTURE) {
        why = "Intel's decoder gave no Direct3D 11 texture";
        return false;
    }
    ID3D11Texture2D *texture = static_cast<ID3D11Texture2D *>(resource);
    D3D11_TEXTURE2D_DESC desc;
    texture->GetDesc(&desc);
    if (desc.ArraySize != 1) {
        why = "Intel's decoder keeps its pictures in one texture";  // which slice is not said
        return false;
    }
    return d->scaled.scale_texture(texture, 0, 0, 0, out, why);
}

// A picture in video memory, scaled on the CPU into `out`. False when it cannot be read.
bool scale_on_cpu(Decoder *d, mfxFrameSurface1 *surface, uint8_t *out) {
    const mfxStatus status = surface->FrameInterface->Map(surface, MFX_MAP_READ);
    if (status != MFX_ERR_NONE) {
        d->fail("Reading a decoded picture failed (" + status_text(status) + ")");
        return false;
    }
    const mfxFrameData &data = surface->Data;
    const size_t pitch = (static_cast<size_t>(data.PitchHigh) << 16) | data.PitchLow;
    const bool msb = d->params.bit_depth > 8 && surface->Info.Shift;
    scale_frame(d->params, d->scaler, data.Y, data.UV, pitch, msb, out);
    surface->FrameInterface->Unmap(surface);
    return true;
}

// A picture in video memory, scaled into its slot's buffer and queued for
// nvf_pop. False when decoding has stopped.
bool deliver_scaled(Decoder *d, mfxFrameSurface1 *surface) {
    const long long pts = static_cast<long long>(surface->Data.TimeStamp) - kPtsOffset;
    int slot = take_slot(d);
    if (slot < 0) {
        surface->FrameInterface->Release(surface);
        return false;
    }
    const bool scaled = d->scaled.scale(
        slot, [&](uint8_t *out, std::string &why) { return scale_on_gpu(d, surface, out, why); },
        [&](uint8_t *out) { return scale_on_cpu(d, surface, out); });
    surface->FrameInterface->Release(surface);
    if (!scaled) return false;
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ready.push_back({slot, pts});
    d->changed.notify_all();
    return true;
}

size_t pitch_of(const mfxFrameData &data) { return (static_cast<size_t>(data.PitchHigh) << 16) | data.PitchLow; }

// The crop of a mapped packed picture where it is (not Y410's).
CroppedPicture packed_crop(const Decoder *d, const mfxFrameSurface1 *surface) {
    const mfxFrameData &data = surface->Data;
    const uint8_t *const planes[3] = {data.Y, data.U, data.V};
    return crop_packed(d->params, planes, pitch_of(data), d->format.chroma, surface->Info.Shift ? 6 : 0);
}

// Makes what `slot` hands back of the mapped picture of a video that is not 4:2:0, as far as the CPU computes it: its
// 4:2:0 chroma, and a scaled picture whole.
void make_picture(Decoder *d, int slot, const mfxFrameSurface1 *surface) {
    const Params &p = d->params;
    if (!d->makes_chroma() && !is_scaled(p)) return;  // nvf_download copies it
    MadePicture &made = d->made[slot];
    CroppedPicture crop;
    if (d->y410()) {
        d->unpacked.resize(static_cast<size_t>(p.crop_w) * p.crop_h * (p.luma_only ? 1 : 3));
        unpack_y410(p, reinterpret_cast<const uint8_t *>(surface->Data.Y410), pitch_of(surface->Data), !p.luma_only, 0,
                    d->unpacked.data());
        crop = unpacked_picture(p, d->unpacked.data(), !p.luma_only);
    } else {
        crop = packed_crop(d, surface);
    }
    if (d->makes_chroma()) make_420_chroma(p, d->halver, crop, made.chroma);
    if (!is_scaled(p)) return;
    if (d->format.out_chroma != d->format.chroma)
        crop = with_420_chroma(p, crop, d->makes_chroma() ? &made.chroma : nullptr);
    made.scaled.resize(frame_bytes(p, d->format.out_chroma));
    scale_planar(p, d->scaler, crop, made.scaled.data());
}

// nvf_download of a video that is not 4:2:0; `surface`: the slot's, null for a scaled picture.
void download_packed(const Decoder *d, int slot, const mfxFrameSurface1 *surface, uint8_t *host) {
    const Params &p = d->params;
    const MadePicture &made = d->made[slot];
    if (is_scaled(p)) {
        memcpy(host, made.scaled.data(), made.scaled.size());
        return;
    }
    if (!d->y410()) {
        CroppedPicture crop = packed_crop(d, surface);
        if (d->format.out_chroma != d->format.chroma)
            crop = with_420_chroma(p, crop, d->makes_chroma() ? &made.chroma : nullptr);
        convert_planar(p, crop, host);
        return;
    }
    const int up = p.shift ? 0 : 6;
    uint16_t *out = reinterpret_cast<uint16_t *>(host);
    const bool chroma_kept = !p.luma_only && !d->makes_chroma();
    unpack_y410(p, reinterpret_cast<const uint8_t *>(surface->Data.Y410), pitch_of(surface->Data), chroma_kept, up, out);
    if (d->makes_chroma()) {  // U and V in the low bits, packed as they are handed back
        const uint16_t *chroma = reinterpret_cast<const uint16_t *>(made.chroma.data());
        if (shift_row(chroma, out + static_cast<size_t>(p.crop_w) * p.crop_h, made.chroma.size() / 2, 0, up))
            stream_fence();
    }
}

// Waits for the oldest picture in flight, maps it and queues it for nvf_pop,
// once a slot is free. False when decoding has stopped.
bool deliver_oldest(Decoder *d) {
    mfxFrameSurface1 *surface = d->in_flight.front();
    d->in_flight.pop_front();
    mfxStatus status;
    do {
        status = surface->FrameInterface->Synchronize(surface, 1000);
    } while (status == MFX_WRN_IN_EXECUTION && !d->stopped());
    if (status != MFX_ERR_NONE) {
        surface->FrameInterface->Release(surface);
        if (!d->stopped()) d->fail("Intel's GPU decoder failed (" + status_text(status) + ")");
        return false;
    }
    const mfxFrameInfo &info = surface->Info;
    if (surface->Data.Corrupted) {
        surface->FrameInterface->Release(surface);
        // FFmpeg would conceal the damage its own way.
        d->fail("Intel's GPU decoder found an error in the video");
        return false;
    }
    if (info.CropX != 0 || info.CropY != 0 || info.CropW != d->params.width || info.CropH != d->params.height) {
        const Failure wrong = wrong_size(info.CropW, info.CropH, d->params);
        surface->FrameInterface->Release(surface);
        d->fail(wrong);
        return false;
    }
    if (surface->Data.TimeStamp == static_cast<mfxU64>(MFX_TIMESTAMP_UNKNOWN)) {
        surface->FrameInterface->Release(surface);
        d->fail("Intel's GPU decoder lost a picture's timestamp");
        return false;
    }
    if (d->scaled.started()) return deliver_scaled(d, surface);
    status = surface->FrameInterface->Map(surface, MFX_MAP_READ);
    if (status != MFX_ERR_NONE) {
        surface->FrameInterface->Release(surface);
        d->fail("Reading a decoded picture failed (" + status_text(status) + ")");
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        give_back(surface);
        return false;
    }
    const long long pts = static_cast<long long>(surface->Data.TimeStamp) - kPtsOffset;
    if (d->packed()) {
        make_picture(d, slot, surface);
        if (is_scaled(d->params)) {  // not read again
            give_back(surface);
            surface = nullptr;
        }
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->slots[slot] = surface;
    d->ready.push_back({slot, pts});
    d->changed.notify_all();
    return true;
}

// The stream's format, once oneVPL has found its header; then the decoder.
bool start_decoder(Decoder *d) {
    mfxVideoParam &v = d->video;
    v = mfxVideoParam{};
    v.mfx.CodecId = vpl_codec(d->params.codec);
    mfxStatus status = g_vpl.DecodeHeader(d->session, &d->bitstream, &v);
    if (status == MFX_ERR_MORE_DATA) return true;  // no header yet: more packets
    if (status != MFX_ERR_NONE) {
        d->fail("Intel's GPU decoder could not read the video's header (" + status_text(status) + ")");
        return false;
    }
    const mfxFrameInfo &f = v.mfx.FrameInfo;
    int depth = f.BitDepthLuma ? f.BitDepthLuma : 8;
    char text[200];
    if (f.ChromaFormat != chroma_format(d->format.chroma)) {
        d->fail({FAILURE_FILE_UNSUITED, "the video's chroma is not laid out as its file says"});
        return false;
    }
    if (depth != d->params.bit_depth || (f.BitDepthChroma && f.BitDepthChroma != f.BitDepthLuma)) {
        snprintf(text, sizeof text, "the video decodes at %d bits, not %d", depth, d->params.bit_depth);
        d->fail({FAILURE_FILE_UNSUITED, text});
        return false;
    }
    if (d->packed() && f.FourCC != surface_format(depth, d->format.chroma)) {
        d->fail({FAILURE_FILE_UNSUITED, "Intel's GPU decoder gives its pictures in another layout"});
        return false;
    }
    if (f.PicStruct != MFX_PICSTRUCT_PROGRESSIVE && f.PicStruct != MFX_PICSTRUCT_UNKNOWN) {
        d->fail({FAILURE_FILE_UNSUITED, "the video is interlaced"});
        return false;
    }
    if (f.CropX != 0 || f.CropY != 0 || f.CropW != d->params.width || f.CropH != d->params.height) {
        snprintf(text, sizeof text, "the decoder's picture (%ux%u, showing %u,%u %ux%u) is not the %dx%d video",
                 f.Width, f.Height, f.CropX, f.CropY, f.CropW, f.CropH, d->params.width, d->params.height);
        d->fail({FAILURE_SIZE_CHANGES, text});
        return false;
    }
    // DecodeHeader asks for AV1's film grain to be added when the stream has
    // it; zero leaves it out (the pictures are then the reconstructed ones).
    if (d->params.film_grain == 0) v.mfx.FilmGrain = 0;
    // Scaled pictures stay on the GPU, to be scaled there: 4:2:0 ones, which
    // the scaler takes, and on our device only, as its shaders make the driver
    // start its low-priority threads on oneVPL's own (video_device.h).
    bool on_gpu = is_scaled(d->params) && d->params.cpu_scaling != 1 && !d->packed();
    if (on_gpu && !d->device) {
        on_gpu = false;
        d->scaled.set_note("Intel's decoder does not work on the app's Direct3D device");
    }
    v.IOPattern = on_gpu ? MFX_IOPATTERN_OUT_VIDEO_MEMORY : MFX_IOPATTERN_OUT_SYSTEM_MEMORY;
    v.AsyncDepth = 4;
    status = g_vpl.Init(d->session, &v);
    if (status < MFX_ERR_NONE && on_gpu) {  // no video memory: as unscaled pictures are decoded
        g_vpl.DecodeClose(d->session);
        on_gpu = false;
        d->scaled.set_note("Intel's decoder would not keep its pictures on the GPU (" + status_text(status) + ")");
        v.IOPattern = MFX_IOPATTERN_OUT_SYSTEM_MEMORY;
        status = g_vpl.Init(d->session, &v);
    }
    if (on_gpu) d->scaled.start(d->params);
    if (status < MFX_ERR_NONE) {
        d->fail("Starting Intel's GPU decoder failed (" + status_text(status) + ")");
        return false;
    }
    d->header = d->initialized = true;
    return true;
}

// What changes in the video, once oneVPL says that its decoder does not fit it any more: the new header, next in the
// bitstream, tells its size.
Failure video_changes(Decoder *d) {
    const std::string format_changes = "the video's format changes partway through";
    mfxVideoParam now{};
    now.mfx.CodecId = vpl_codec(d->params.codec);
    if (g_vpl.DecodeHeader(d->session, &d->bitstream, &now) != MFX_ERR_NONE)
        return {FAILURE_SIZE_CHANGES, format_changes};  // not known which: decoded in software as well
    const mfxFrameInfo &f = now.mfx.FrameInfo;
    if (f.CropW != d->params.width || f.CropH != d->params.height) return wrong_size(f.CropW, f.CropH, d->params);
    return {FAILURE_FORMAT_CHANGES, format_changes};
}

// Decodes what the bitstream buffer holds (null: drains the decoder).
// False once decoding has stopped.
bool decode(Decoder *d, mfxBitstream *bitstream) {
    while (true) {
        if (d->stopped()) return false;
        recycle(d);
        mfxFrameSurface1 *out = nullptr;
        mfxSyncPoint sync = nullptr;
        mfxStatus status = g_vpl.DecodeFrameAsync(d->session, bitstream, nullptr, &out, &sync);
        if (status == MFX_WRN_DEVICE_BUSY) {
            // The GPU is busy: give it the pictures waited for so far, then retry.
            if (!d->in_flight.empty()) {
                if (!deliver_oldest(d)) return false;
            } else {
                Sleep(1);
            }
            continue;
        }
        if (status == MFX_WRN_VIDEO_PARAM_CHANGED) continue;  // a repeated sequence header
        if (status == MFX_ERR_MORE_DATA) return true;
        if (status == MFX_ERR_MORE_SURFACE) {
            // Every picture is held: hand one over and try again.
            if (d->in_flight.empty()) {
                d->fail("Intel's GPU decoder ran out of pictures");
                return false;
            }
            if (!deliver_oldest(d)) return false;
            continue;
        }
        if (status == MFX_ERR_INCOMPATIBLE_VIDEO_PARAM) {
            d->fail(video_changes(d));
            return false;
        }
        if (status < MFX_ERR_NONE) {
            d->fail("Intel's GPU decoder failed (" + status_text(status) + ")");
            return false;
        }
        if (out && sync) {
            d->in_flight.push_back(out);
            // A few pictures ahead, as FFmpeg's QSV decoder keeps them.
            while (static_cast<int>(d->in_flight.size()) > 3) {
                if (!deliver_oldest(d)) return false;
            }
        }
    }
}

void destroy(Decoder *d) {
    for (mfxFrameSurface1 *surface : d->in_flight) surface->FrameInterface->Release(surface);
    for (mfxFrameSurface1 *surface : d->slots) {
        if (surface) give_back(surface);
    }
    if (d->session) {
        if (d->initialized) g_vpl.DecodeClose(d->session);
        g_vpl.Close(d->session);
    }
    ID3D11Device *device = d->device;
    delete d;
    if (device) device->Release();  // the last: the scaler works on it too
}

}  // namespace

// --------------------------------------------------------------------- API

// nvf_open for a video whose chroma `format` says, handed back as it is or
// 4:2:0.
NVF_API void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    if (!load_vpl()) {
        copy_text(error, error_size, g_vpl_error);
        return nullptr;
    }
    const char *problem = params_problem(*params);
    if (!problem && (!vpl_codec(params->codec)
                     || (format->out_chroma != format->chroma && format->out_chroma != CHROMA_420)))
        problem = "invalid decoder parameters";
    if (problem) {
        copy_text(error, error_size, problem);
        return nullptr;
    }
    Decoder *d = new Decoder();
    d->params = *params;
    d->format = *format;
    if (d->packed()) d->made.resize(params->pool);
    if (d->makes_chroma()) prepare_halver(d->params, d->halver, format->chroma);
    if (params->extradata && params->extradata_size > 0)
        d->extradata.assign(params->extradata, params->extradata + params->extradata_size);
    d->params.extradata = nullptr;
    if (is_scaled(d->params) && !prepare_scaler(d->params, d->scaler, format->out_chroma)) {
        copy_text(error, error_size, LEFT_TO_FFMPEG_DOWNSCALE);
        destroy(d);
        return nullptr;
    }
    std::string text;
    const mfxU32 pictures = surface_format(params->bit_depth, format->chroma);
    if (!open_session(*params, pictures, &d->session, &d->device, text)) {
        copy_text(error, error_size, text);
        destroy(d);
        return nullptr;
    }
    d->slots.assign(params->pool, nullptr);
    for (int slot = 0; slot < params->pool; slot++) d->free_slots.push_back(slot);
    return d;
}

// A decoder for one 4:2:0 video, or null with the reason in `error`.
NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    const StreamFormat format{};
    return nvf_open_stream(params, &format, error, error_size);
}

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    // What oneVPL left of the last packet, then this one (with AV1's sequence
    // header before the first, as NVIDIA's parser is given it).
    mfxBitstream &bs = d->bitstream;
    size_t left = bs.DataLength;
    if (left && bs.DataOffset) memmove(d->stream.data(), d->stream.data() + bs.DataOffset, left);
    size_t extra = d->extradata.empty() || d->header ? 0 : d->extradata.size();
    size_t need = left + extra + static_cast<size_t>(size);
    if (d->stream.size() < need) d->stream.resize(need + (need >> 1));
    if (extra) {
        memcpy(d->stream.data() + left, d->extradata.data(), extra);
        d->extradata.clear();
    }
    memcpy(d->stream.data() + left + extra, data, static_cast<size_t>(size));
    bs.Data = d->stream.data();
    bs.DataOffset = 0;
    bs.DataLength = static_cast<mfxU32>(need);
    bs.MaxLength = static_cast<mfxU32>(d->stream.size());
    bs.TimeStamp = static_cast<mfxU64>(pts + kPtsOffset);
    bs.DataFlag = MFX_BITSTREAM_COMPLETE_FRAME;
    if (!d->initialized && (!start_decoder(d) || !d->initialized)) return d->stopped() ? NVF_ERROR : 0;
    decode(d, &bs);
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped() && d->initialized && decode(d, nullptr)) {
        while (!d->in_flight.empty()) {
            if (!deliver_oldest(d)) break;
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

// Copies the slot's picture, cropped (and scaled) and planes packed, into `host`.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->scaled.started()) {  // scaled when it was decoded
        d->scaled.copy(slot, host);
        return 0;
    }
    mfxFrameSurface1 *surface;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        surface = d->slots[slot];
    }
    if (d->packed()) {
        if (!surface && !is_scaled(d->params)) return NVF_ERROR;
        download_packed(d, slot, surface, static_cast<uint8_t *>(host));
        return 0;
    }
    if (!surface) return NVF_ERROR;
    const mfxFrameData &data = surface->Data;
    size_t pitch = (static_cast<size_t>(data.PitchHigh) << 16) | data.PitchLow;
    bool msb = d->params.bit_depth > 8 && surface->Info.Shift;
    if (is_scaled(d->params)) {
        scale_frame(d->params, d->scaler, data.Y, data.UV, pitch, msb, static_cast<uint8_t *>(host));
    } else {
        convert_frame(d->params, data.Y, data.UV, pitch, msb, static_cast<uint8_t *>(host));
    }
    return 0;
}

// The stream's own U and V of a slot's 4:2:2 or 4:4:4 picture, cropped, packed, as nvf_download would give them.
NVF_API int nvf_download_own_chroma(void *handle, int slot, void *u, void *v) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->packed() || is_scaled(d->params)) return NVF_ERROR;
    mfxFrameSurface1 *surface;
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        surface = d->slots[slot];
    }
    if (!surface) return NVF_ERROR;
    if (d->y410()) {
        unpack_y410_chroma(d->params, reinterpret_cast<const uint8_t *>(surface->Data.Y410), pitch_of(surface->Data),
                           d->params.shift ? 0 : 6, static_cast<uint16_t *>(u), static_cast<uint16_t *>(v));
    } else {
        convert_chroma(d->params, packed_crop(d, surface), static_cast<uint8_t *>(u), static_cast<uint8_t *>(v));
    }
    return 0;
}

NVF_API int nvf_copy_luma(void *, int, unsigned long long, long long) {
    return NVF_ERROR;  // pictures in system memory: there is no GPU copy to make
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

// Why the pictures are scaled on the CPU, when the GPU was to scale them.
NVF_API int nvf_scale_note(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->scaled.note_text(out, size);
}

// Whether Intel's GPU decoder decodes `codec` with ChromaFormat `chroma` at
// `bit_depth` and this size, from the decoder's published capabilities: a
// profile of the codec with the output format for them (surface_format) at
// this size. A depth no profile offers (10-bit H.264) is refused here, before
// a pass starts. 1, or 0 with the reason in `error`; -1 with it where no
// decoder could be asked.
NVF_API int nvf_supports_stream(int, int codec, int bit_depth, int chroma, int width, int height, char *error,
                                int error_size) {
    if (!load_vpl()) {
        copy_text(error, error_size, g_vpl_error);
        return -1;
    }
    mfxU32 id = vpl_codec(codec);
    if (!id) {
        copy_text(error, error_size, "not a codec Intel's decoder is asked for");
        return 0;
    }
    const Implementations &found = implementations();
    if (!found.error.empty()) {
        copy_text(error, error_size, found.error);
        return -1;
    }
    const mfxU32 format = surface_format(bit_depth, chroma);
    bool supported = false;
    for (const Implementation &implementation : found.decoders) {
        supported = supported || decodes(implementation, id, format, width, height);
    }
    if (!supported) {
        char text[160];
        snprintf(text, sizeof text, "Intel's GPU decoder does not decode this codec%s at %d bits and %dx%d",
                 chroma == CHROMA_420 ? "" : chroma == CHROMA_422 ? " in 4:2:2" : " in 4:4:4", bit_depth, width, height);
        copy_text(error, error_size, text);
    }
    return supported ? 1 : 0;
}

// The same for 4:2:0 video: 1, or 0 with the reason in `error`.
NVF_API int nvf_supports(int device, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    return nvf_supports_stream(device, codec, bit_depth, CHROMA_420, width, height, error, error_size) == 1;
}

// A stream owns its enhancement history. Base frames must reach the decoder in
// display order, including the frames decoded but not displayed during a seek.
#pragma once

#include <LCEVC/lcevc_dec.h>
#include "lcevc_tracks.h"
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace vml_lcevc {

// The native frame library binds these at runtime. Video Compare uses the same
// FFmpeg ABI directly. Never allocate a frame with a different copy of libavutil.
struct Frames {
    decltype(&::av_frame_alloc) alloc;
    decltype(&::av_frame_free) free;
    decltype(&::av_frame_get_buffer) buffer;
    decltype(&::av_frame_copy_props) props;
    decltype(&::av_frame_unref) unref;
    decltype(&::av_frame_move_ref) move;
    decltype(&::av_frame_remove_side_data) remove;
    decltype(&::av_frame_apply_cropping) crop;
    std::filesystem::path (*folder)() = nullptr;
};

inline const AVFrameSideData* enhancement(const AVFrame& frame) {
    for (int i = 0; i < frame.nb_side_data; ++i) {
        if (frame.side_data[i]->type == AV_FRAME_DATA_LCEVC) return frame.side_data[i];
    }
    return nullptr;
}

namespace detail {

class Api {
#ifdef _WIN32
    HMODULE module_ = nullptr;
#else
    void* module_ = nullptr;
#endif
    template<class T>
    void bind(T& target, const char* name) {
#ifdef _WIN32
        target = reinterpret_cast<T>(reinterpret_cast<void*>(GetProcAddress(module_, name)));
#else
        target = reinterpret_cast<T>(dlsym(module_, name));
#endif
        if (!target) throw std::runtime_error(std::string("LCEVC decoder lacks ") + name);
    }

public:
#define VML_LCEVC_FUNCTIONS(X) \
    X(CreateDecoder) X(ConfigureDecoderString) X(InitializeDecoder) X(DestroyDecoder) \
    X(DefaultPictureDesc) X(GetPictureDesc) X(AllocPictureExternal) X(FreePicture) X(SendDecoderEnhancementData) \
    X(SendDecoderBase) X(PeekDecoderPictureDesc) X(SendDecoderPicture) X(SynchronizeDecoder) \
    X(ReceiveDecoderPicture) X(ReceiveDecoderBase)
#define VML_DECLARE(name) decltype(&::LCEVC_##name) name = nullptr;
    VML_LCEVC_FUNCTIONS(VML_DECLARE)
#undef VML_DECLARE

    explicit Api(const Frames& frames) {
        // Load only on encountering an enhancement stream. The SDK discovers
        // the pipeline modules beside its API library.
#ifdef _WIN32
        auto dir = frames.folder ? frames.folder() : std::filesystem::path{};
        HMODULE avutil = nullptr;
        wchar_t path[32768];
        if (dir.empty() && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(frames.alloc), &avutil) &&
            GetModuleFileNameW(avutil, path, 32768)) {
            dir = std::filesystem::path(path).parent_path();
        }
        if (!dir.empty()) {
            // The SDK loads its backends by basename. Keep them resident alongside the API
            // for the process lifetime without changing the application's DLL search path.
            for (auto plugin : {L"lcevc_dec_pipeline_cpu.dll", L"lcevc_dec_pipeline_vulkan.dll"})
                LoadLibraryExW((dir / plugin).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            const auto file = dir / L"lcevc_dec_api.dll";
            module_ = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
#else
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(frames.alloc), &info)) {
#ifdef __APPLE__
            const char* name = "liblcevc_dec_api.4.dylib";
#else
            const char* name = "liblcevc_dec_api.so.4";
#endif
            const auto file = std::filesystem::path(info.dli_fname).parent_path() / name;
            module_ = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        }
#endif
        if (!module_) throw std::runtime_error("The LCEVC decoder is missing from the FFmpeg folder");
#define VML_BIND(name) bind(name, "LCEVC_" #name);
        VML_LCEVC_FUNCTIONS(VML_BIND)
#undef VML_BIND
#undef VML_LCEVC_FUNCTIONS
    }
};

struct Format {
    AVPixelFormat pixel;
    LCEVC_ColorFormat sdk;
};

constexpr Format formats[] = {
    {AV_PIX_FMT_YUV420P, LCEVC_I420_8}, {AV_PIX_FMT_YUV420P10LE, LCEVC_I420_10_LE},
    {AV_PIX_FMT_YUV420P12LE, LCEVC_I420_12_LE}, {AV_PIX_FMT_YUV422P, LCEVC_I422_8},
    {AV_PIX_FMT_YUV422P10LE, LCEVC_I422_10_LE}, {AV_PIX_FMT_YUV422P12LE, LCEVC_I422_12_LE},
    {AV_PIX_FMT_YUV444P, LCEVC_I444_8}, {AV_PIX_FMT_YUV444P10LE, LCEVC_I444_10_LE},
    {AV_PIX_FMT_YUV444P12LE, LCEVC_I444_12_LE}
};

// SDK 4.3.2 Vulkan on Radeon shifts both chroma planes by two samples
// per row on a 428-pixel I420 base, even with padded strides. Keep
// partial 32-bit words out of that path (214 active bytes per row here).
constexpr bool vulkan_rows(AVPixelFormat format, int width) {
    if (width <= 0) return false;
    switch (format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUV422P: return width % 8 == 0;
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUV420P10LE:
    case AV_PIX_FMT_YUV420P12LE:
    case AV_PIX_FMT_YUV422P10LE:
    case AV_PIX_FMT_YUV422P12LE: return width % 4 == 0;
    case AV_PIX_FMT_YUV444P10LE:
    case AV_PIX_FMT_YUV444P12LE: return width % 2 == 0;
    default: return false;
    }
}

inline void check(LCEVC_ReturnCode code, const char* step) {
    if (code != LCEVC_Success)
        throw std::runtime_error(std::string("LCEVC ") + step + " failed (" + std::to_string(int(code)) + ")");
}

class Stream {
    const Api& api_;
    LCEVC_DecoderHandle handle_{};
    uint64_t next_ = 0;

    LCEVC_PictureHandle picture(const LCEVC_PictureDesc& desc, AVFrame& frame) {
        LCEVC_PicturePlaneDesc planes[4]{};
        for (int i = 0; i < 3; ++i) {
            if (!frame.data[i] || frame.linesize[i] <= 0) throw std::runtime_error("Unsupported LCEVC plane layout");
            planes[i] = {frame.data[i], static_cast<uint32_t>(frame.linesize[i])};
        }
        LCEVC_PictureHandle result{};
        check(api_.AllocPictureExternal(handle_, &desc, nullptr, planes, &result), "picture allocation");
        return result;
    }

public:
    explicit Stream(const Api& api) : api_(api) {}
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { if (handle_.hdl) api_.DestroyDecoder(handle_); }

    void start(const char* pipeline) {
        check(api_.CreateDecoder(&handle_, {}), "creation");
        check(api_.ConfigureDecoderString(handle_, "pipeline", pipeline), pipeline);
        check(api_.InitializeDecoder(handle_), "initialization");
    }

    void decode(const Frames& av, AVFrame& base, const AVFrameSideData& data, AVFrame& out) {
        const uint64_t id = next_++;
        if (!data.size || data.size > UINT32_MAX) throw std::runtime_error("Invalid LCEVC enhancement size");
        LCEVC_PictureDesc input{}, output{};
        for (auto format : formats) {
            if (format.pixel == base.format) {
                check(api_.DefaultPictureDesc(&input, format.sdk, base.width, base.height), "base description");
                break;
            }
        }
        if (!input.width) throw std::runtime_error("Unsupported LCEVC base pixel format");
        const auto source = picture(input, base);
        check(api_.SendDecoderEnhancementData(handle_, id, data.data, static_cast<uint32_t>(data.size)), "enhancement");
        check(api_.SendDecoderBase(handle_, id, source, UINT32_MAX, nullptr), "base frame");
        check(api_.PeekDecoderPictureDesc(handle_, id, &output), "output description");
        for (auto format : formats) {
            if (format.sdk == output.colorFormat) out.format = format.pixel;
        }
        if (out.format == AV_PIX_FMT_NONE || !output.width || !output.height ||
            output.width > INT32_MAX || output.height > INT32_MAX)
            throw std::runtime_error("Unsupported LCEVC output format");
        out.width = static_cast<int>(output.width);
        out.height = static_cast<int>(output.height);
        if (av.buffer(&out, 32) < 0 || av.props(&out, &base) < 0) throw std::bad_alloc();
        av.remove(&out, AV_FRAME_DATA_LCEVC);
        const auto destination = picture(output, out);
        check(api_.SendDecoderPicture(handle_, destination), "output buffer");
        // Both pictures borrow FFmpeg storage. Finish writes and recover both
        // handles before returning either buffer to a downstream consumer.
        check(api_.SynchronizeDecoder(handle_, false), "synchronization");
        LCEVC_DecodeInformation decoded{};
        LCEVC_PictureHandle result{}, released{};
        check(api_.ReceiveDecoderPicture(handle_, &result, &decoded), "output");
        check(api_.ReceiveDecoderBase(handle_, &released), "base release");
        if (result.hdl != destination.hdl || released.hdl != source.hdl || decoded.timestamp != id ||
            !decoded.hasBase || !decoded.enhanced || decoded.skipped)
            throw std::runtime_error("LCEVC did not reconstruct the requested picture");
        // The conformance window is only final once the output picture is complete.
        check(api_.GetPictureDesc(handle_, result, &output), "display window");
        check(api_.FreePicture(handle_, result), "output release");
        check(api_.FreePicture(handle_, released), "input release");
        out.crop_left = output.cropLeft;
        out.crop_top = output.cropTop;
        out.crop_right = output.cropRight;
        out.crop_bottom = output.cropBottom;
        if (av.crop(&out, AV_FRAME_CROP_UNALIGNED) < 0)
            throw std::runtime_error("Invalid LCEVC display window");
    }
};
} // namespace detail

class Decoder {
    std::unique_ptr<detail::Stream> stream_;

    // Separate tracks and Matroska BlockAdditional arrive in decode order.
    // Preserve each payload until its corresponding displayed frame is returned.
    std::map<int64_t, Bytes> pending_;
public:
    bool pending() const { return !pending_.empty(); }

    void packet(const AVPacket& packet, int64_t stamp, bool vvc) {
        for (int i = 0; i < packet.side_data_elems; ++i) {
            const auto& item = packet.side_data[i];
            if (item.type == AV_PKT_DATA_LCEVC) {
                pending_[stamp].assign(item.data, item.data + item.size);
                return;
            }
        }
        if (!vvc || packet.size < 12) return;
        // VVdeC does not export registered T.35 SEI. Read the prefix SEI
        // before the base decoder consumes the Annex B access unit.
        const uint8_t* end = packet.data + packet.size;
        for (auto p = packet.data; end - p >= 10; ++p) {
            if (p[0] || p[1] || p[2] != 1) continue;
            const int type = p[4] >> 3;
            if (type <= 11) return;  // First slice. Never scan compressed picture bytes.
            if (type != 23) continue;
            Bytes rbsp;
            int zeros = 0;
            for (auto q = p + 5; q < end; ++q) {
                if (zeros >= 2) {
                    if (*q == 1) break;
                    if (*q == 3) {
                        zeros = 0;
                        continue;
                    }
                }
                zeros = *q == 0 ? zeros + 1 : 0;
                rbsp.push_back(*q);
            }
            size_t at = 0;
            auto number = [&]() {
                size_t value = 0;
                while (at < rbsp.size()) {
                    const auto byte = rbsp[at++];
                    value += byte;
                    if (byte != 255) break;
                }
                return value;
            };
            while (at < rbsp.size()) {
                const auto payload_type = number();
                const auto length = number();
                if (length > rbsp.size() - at) break;
                if (payload_type == 4 && length > 4 && rbsp[at] == 0xb4 && rbsp[at+1] == 0 &&
                    rbsp[at+2] == 0x50 && rbsp[at+3] == 0) {
                    pending_[stamp].assign(rbsp.data() + at + 4, rbsp.data() + at + length);
                    return;
                }
                at += length;
            }
        }
    }
    bool active() const { return stream_ != nullptr; }
    void reset() { stream_.reset(); pending_.clear(); }

    bool apply(const Frames& av, AVFrame& frame, std::string& why, bool required = false,
               const AVFrameSideData* supplied = nullptr) {
        const auto* data = supplied ? supplied : enhancement(frame);
        AVFrameSideData payload{};
        if (!data && pending_.empty() && !required && !stream_) return true;
        auto queued = pending_.extract(frame.pts);
        if (!queued.empty() && !data) {
            payload.data = queued.mapped().data();
            payload.size = queued.mapped().size();
            data = &payload;
        }
        if (!data) {
            why = "Missing LCEVC enhancement data";
            return false;
        }
        AVFrame* output = nullptr;
        try {
            static const detail::Api api(av);
            output = av.alloc();
            if (!output) throw std::bad_alloc();
            if (stream_) {
                stream_->decode(av, frame, *data, *output);
            } else {
                // The first picture also checks device/format compatibility. A new
                // backend cannot recover temporal state in the middle of a GOP.
                auto first = [&](const char* pipeline) {
                    auto candidate = std::make_unique<detail::Stream>(api);
                    candidate->start(pipeline);
                    candidate->decode(av, frame, *data, *output);
                    stream_ = std::move(candidate);
                };
#ifndef __APPLE__
                try {
                    if (detail::vulkan_rows(static_cast<AVPixelFormat>(frame.format), frame.width)) first("vulkan");
                } catch (const std::runtime_error&) {
                    av.unref(output);  // Keep the other packets waiting in display order.
                }
#endif
                if (!stream_) first("cpu");
            }
            av.unref(&frame);
            av.move(&frame, output);
            av.free(&output);
            return true;
        } catch (const std::exception& error) {
            reset();
            if (output) av.free(&output);
            why = error.what();
            return false;
        }
    }
};
} // namespace vml_lcevc

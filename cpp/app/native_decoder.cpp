#include "native_decoder.h"

#ifdef _WIN32
#include <d3d11.h>
#include <wrl/client.h>
#else
#include <CoreVideo/CoreVideo.h>
#endif

#include <QStringList>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "ffmpeg_api.h"
#include "grain_decoding.h"
#include "native_dav1d.h"
#include "native_device.h"
#include "native_probe.h"
#include "vml/annex_b.h"
#include "vml/app_log.h"
#include "vml/av2_stream.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/platform/system.h"
#include "vml/raw_keyframes.h"
#include "vml/seek_timing.h"
#include "vml/video_playback.h"

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

namespace vml::app {

namespace {

// The most frames of one video held outside its decoder: those ready to be
// taken, the playback pool's, and the presenter's, those waiting and the one
// being drawn, which after a seek are no longer among the pool's. While a
// video plays, the pool's and the ready frame are all that is held.
constexpr int held_frames = static_cast<int>(decoder_ready_frames + pool_kept_frames + presenter_waiting_frames + 1);

// A seek in a raw stream to a frame up to this far ahead decodes on to it:
// sooner than starting again at a keyframe (VVdeC decodes a 4K VVC stream at
// about 13 s of video a second here), and it reads no headers past where
// decoding is.
constexpr std::int64_t counted_decode_on_ns = 5'000'000'000;

QString error_text(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return QString::fromUtf8(text.data());
}

// Whether FFmpeg decodes `codec` on the GPU with `device`'s video decoding,
// giving its pictures as `pictures`, on a device the app hands it. Each
// platform's decodes_on_gpu below names its own device and pictures.
bool decodes_with(const AVCodec* codec, AVHWDeviceType device, AVPixelFormat pictures) {
    for (int index = 0;; ++index) {
        const AVCodecHWConfig* config = avcodec_get_hw_config(codec, index);
        if (config == nullptr) {
            return false;
        }
        if (config->device_type == device && config->pix_fmt == pictures &&
            (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0) {
            return true;
        }
    }
}

#ifdef _WIN32
// The most pictures an HEVC stream's decoder keeps at once (its decoded
// picture buffer, MaxDpbSize), from its level and picture size as H.265's
// Annex A.4.2 limits them; 16, the most the standard allows, where the
// level is not one it lists or allows no picture that large (the level is
// then wrong, and limits nothing).
int hevc_buffered_pictures(const AVCodecContext& context) {
    // The level's largest picture in luma samples (Table A.8), by
    // general_level_idc (30 times the level).
    static const std::map<int, long long> max_luma_samples{
        {30, 36864},     {60, 122880},    {63, 245760},    {90, 552960},    {93, 983040},
        {120, 2228224},  {123, 2228224},  {150, 8912896},  {153, 8912896},  {156, 8912896},
        {180, 35651584}, {183, 35651584}, {186, 35651584},
    };
    const auto level = max_luma_samples.find(context.level);
    const long long picture = static_cast<long long>(context.coded_width) * context.coded_height;
    if (level == max_luma_samples.end() || picture > level->second) {
        return 16;
    }
    const long long most = level->second;
    const int buffers = context.profile == AV_PROFILE_HEVC_SCC ? 7 : 6;  // maxDpbPicBuf
    if (picture <= most / 4) {
        return std::min(4 * buffers, 16);
    }
    if (picture <= most / 2) {
        return std::min(2 * buffers, 16);
    }
    if (picture <= 3 * most / 4) {
        return std::min(4 * buffers / 3, 16);
    }
    return buffers;
}

// The surfaces an HEVC or AV1 decoder uses at most: the pictures it refers
// to and the one being decoded, which FFmpeg makes before it lets go of the
// pictures no longer referred to. An HEVC stream's level limits the pictures
// it keeps, the one being decoded among them (a 4K one at level 5.1, 6); AV1
// refers to 8. Nothing for other codecs: FFmpeg's H.264 decoder can hold
// back more frames than the level allows when a stream does not say how far
// its frames are reordered, and its VP9 decoder keeps earlier frames beside
// the ones referred to.
std::optional<int> decoder_surfaces(const AVCodecContext& context) {
    switch (context.codec_id) {
    case AV_CODEC_ID_HEVC:
        return 1 + hevc_buffered_pictures(context);
    case AV_CODEC_ID_AV1:
        return 1 + 8;
    default:
        return std::nullopt;
    }
}

// Gives `context` a pool of `surfaces` Direct3D 11 surfaces, set up as
// FFmpeg sets up its own. Where it cannot, FFmpeg makes its own, larger.
void make_pool(AVCodecContext* context, int surfaces) {
    AVBufferRef* frames = nullptr;
    if (avcodec_get_hw_frames_parameters(context, context->hw_device_ctx, AV_PIX_FMT_D3D11, &frames) < 0) {
        return;
    }
    reinterpret_cast<AVHWFramesContext*>(frames->data)->initial_pool_size = surfaces;
    if (av_hwframe_ctx_init(frames) < 0) {
        av_buffer_unref(&frames);
        return;
    }
    av_buffer_unref(&context->hw_frames_ctx);
    context->hw_frames_ctx = frames;
}

// FFmpeg's choice of pictures: Direct3D 11's, or none (the decoder then
// fails, and the video is decoded in software). The stream is known by now
// (its level and size), and FFmpeg makes its surfaces after this returns:
// as many as the decoder uses and held_frames more. FFmpeg's own pool,
// which other codecs get, has four work surfaces, of which decoding needs
// one, and one for each picture a stream can refer to, 16 for H.264 and
// HEVC and 8 for AV1 and VP9 (decode.c, ff_decode_get_hw_frames_ctx;
// dxva2.c, ff_dxva2_common_frame_params), and held_frames more
// (extra_hw_frames).
AVPixelFormat direct3d_format(AVCodecContext* context, const AVPixelFormat* formats) {
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_D3D11) {
            if (const std::optional<int> used = decoder_surfaces(*context)) {
                make_pool(context, *used + held_frames);
            }
            return *format;
        }
    }
    return AV_PIX_FMT_NONE;
}

// Whether FFmpeg decodes `codec` with Direct3D 11's video decoding.
bool decodes_on_gpu(const AVCodec* codec) { return decodes_with(codec, AV_HWDEVICE_TYPE_D3D11VA, AV_PIX_FMT_D3D11); }

// Textures for frames (a picture decoded in software, a picture scaled
// down), each reused once let go. All those made are kept until the size or
// format asked for changes: they number at most the frames held at once
// (held_frames).
class UploadTextures : public std::enable_shared_from_this<UploadTextures> {
public:
    UploadTextures(ComPtr<ID3D11Device> device, UINT bind = D3D11_BIND_SHADER_RESOURCE)
        : device_(std::move(device)), bind_(bind) {}

    // A texture of `width` x `height` in `format`, held until the returned
    // pointer goes.
    std::shared_ptr<ID3D11Texture2D> take(int width, int height, DXGI_FORMAT format) {
        ComPtr<ID3D11Texture2D> texture;
        {
            const std::lock_guard lock(mutex_);
            if (width != width_ || height != height_ || format != format_) {
                spare_.clear();
                width_ = width;
                height_ = height;
                format_ = format;
            }
            if (!spare_.empty()) {
                texture = std::move(spare_.back());
                spare_.pop_back();
            }
        }
        if (!texture) {
            D3D11_TEXTURE2D_DESC description{};
            description.Width = static_cast<UINT>(width);
            description.Height = static_cast<UINT>(height);
            description.MipLevels = 1;
            description.ArraySize = 1;
            description.Format = format;
            description.SampleDesc.Count = 1;
            description.Usage = D3D11_USAGE_DEFAULT;
            description.BindFlags = bind_;
            if (FAILED(device_->CreateTexture2D(&description, nullptr, &texture))) {
                return nullptr;
            }
        }
        ID3D11Texture2D* raw = texture.Detach();
        return {raw, [owner = shared_from_this(), width, height, format](ID3D11Texture2D* given) {
                    owner->give_back(given, width, height, format);
                }};
    }

private:
    void give_back(ID3D11Texture2D* texture, int width, int height, DXGI_FORMAT format) {
        ComPtr<ID3D11Texture2D> owned;
        owned.Attach(texture);
        const std::lock_guard lock(mutex_);
        if (width == width_ && height == height_ && format == format_) {
            spare_.push_back(std::move(owned));
        }
    }

    ComPtr<ID3D11Device> device_;
    UINT bind_;
    std::mutex mutex_;
    std::vector<ComPtr<ID3D11Texture2D>> spare_;
    int width_ = 0;
    int height_ = 0;
    DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
};

// Scales the source's pictures down to the test video's size with Direct3D
// 11's video processor, cropped first, keeping their format and colours.
//
// The processor is given only the part of each picture it scales: the crop,
// copied on the GPU into a texture of its own size (on NV12's and P010's
// even sizes, so up to a column and a row more). NVIDIA's processor (driver
// 621.24), scaling down, filters what lies left and right of the source
// rectangle into the output's first and last columns: a decoder's padding
// past the picture (FFmpeg's D3D11VA aligns HEVC's textures to 128), or the
// black bars a crop leaves out. And it takes no texture bound only for
// shaders, as a picture decoded in software is uploaded (E_INVALIDARG for
// the input view).
class Downscaler {
public:
    // Pictures `crop` of a `picture` (width and height from its texture's
    // top left, even), to `output` in `format`; throws std::runtime_error
    // when the GPU cannot. Its colour space is left as it is, the same in
    // and out, so that only the size changes. Don't tell it HDR10's on both
    // sides: NVIDIA's processor (driver 616.92) then writes no picture at all.
    Downscaler(ID3D11Device* device, ID3D11DeviceContext* context, Size picture, RECT crop, Size output,
               DXGI_FORMAT format)
        : context_(context), picture_(picture), crop_(crop), output_(output), format_(format) {
        // The crop, widened to even edges, inside the picture: what is copied.
        box_ = D3D11_BOX{static_cast<UINT>(std::max(0L, crop.left) & ~1L),
                         static_cast<UINT>(std::max(0L, crop.top) & ~1L),
                         0,
                         static_cast<UINT>(std::min<long>(picture.first, (crop.right + 1) & ~1L)),
                         static_cast<UINT>(std::min<long>(picture.second, (crop.bottom + 1) & ~1L)),
                         1};
        if (box_.right <= box_.left || box_.bottom <= box_.top) {
            throw std::runtime_error("an empty crop");
        }
        // The crop in the copy.
        source_ = RECT{crop.left - static_cast<LONG>(box_.left), crop.top - static_cast<LONG>(box_.top),
                       crop.right - static_cast<LONG>(box_.left), crop.bottom - static_cast<LONG>(box_.top)};
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&video_device_))) ||
            FAILED(context->QueryInterface(IID_PPV_ARGS(&video_context_)))) {
            throw std::runtime_error("no Direct3D 11 video processing");
        }
        D3D11_VIDEO_PROCESSOR_CONTENT_DESC content{};
        content.InputFrameFormat = D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE;
        content.InputWidth = box_.right - box_.left;
        content.InputHeight = box_.bottom - box_.top;
        content.OutputWidth = static_cast<UINT>(output.first);
        content.OutputHeight = static_cast<UINT>(output.second);
        content.InputFrameRate = {1, 1};
        content.OutputFrameRate = {1, 1};
        content.Usage = D3D11_VIDEO_USAGE_PLAYBACK_NORMAL;
        if (FAILED(video_device_->CreateVideoProcessorEnumerator(&content, &enumerator_)) ||
            FAILED(video_device_->CreateVideoProcessor(enumerator_.Get(), 0, &processor_))) {
            throw std::runtime_error("no Direct3D 11 video processor for this scaling");
        }
        outputs_ = std::make_shared<UploadTextures>(ComPtr<ID3D11Device>(device),
                                                    D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
        inputs_ = std::make_shared<UploadTextures>(ComPtr<ID3D11Device>(device),
                                                   D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
    }

    // Whether it was made for pictures like these: a stream may change its
    // size or depth without its decoder being made again.
    bool fits(Size picture, RECT crop, DXGI_FORMAT format) const {
        return picture == picture_ && format == format_ && crop.left == crop_.left && crop.top == crop_.top &&
               crop.right == crop_.right && crop.bottom == crop_.bottom;
    }

    // `texture`'s picture `subresource`, scaled; with the device's lock held.
    std::shared_ptr<ID3D11Texture2D> scale(ID3D11Texture2D* texture, unsigned subresource) {
        std::shared_ptr<ID3D11Texture2D> output = outputs_->take(output_.first, output_.second, format_);
        if (!output) {
            return nullptr;
        }
        D3D11_TEXTURE2D_DESC description{};
        texture->GetDesc(&description);
        std::shared_ptr<ID3D11Texture2D> copy;
        if (box_.left != 0 || box_.top != 0 || description.Width != box_.right || description.Height != box_.bottom ||
            (description.BindFlags & (D3D11_BIND_DECODER | D3D11_BIND_RENDER_TARGET)) == 0) {
            copy = inputs_->take(static_cast<int>(box_.right - box_.left), static_cast<int>(box_.bottom - box_.top),
                                 format_);
            if (!copy) {
                return nullptr;
            }
            context_->CopySubresourceRegion(copy.get(), 0, 0, 0, 0, texture, subresource, &box_);
            texture = copy.get();
            subresource = 0;
        }
        D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC input_view{};
        input_view.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
        input_view.Texture2D.ArraySlice = subresource;
        D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC output_view{};
        output_view.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
        ComPtr<ID3D11VideoProcessorInputView> input;
        ComPtr<ID3D11VideoProcessorOutputView> target;
        if (FAILED(video_device_->CreateVideoProcessorInputView(texture, enumerator_.Get(), &input_view, &input)) ||
            FAILED(video_device_->CreateVideoProcessorOutputView(output.get(), enumerator_.Get(), &output_view,
                                                                  &target))) {
            return nullptr;
        }
        const RECT whole{0, 0, output_.first, output_.second};
        video_context_->VideoProcessorSetStreamFrameFormat(processor_.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        video_context_->VideoProcessorSetStreamAutoProcessingMode(processor_.Get(), 0, FALSE);
        video_context_->VideoProcessorSetStreamSourceRect(processor_.Get(), 0, TRUE, &source_);
        video_context_->VideoProcessorSetStreamDestRect(processor_.Get(), 0, TRUE, &whole);
        video_context_->VideoProcessorSetOutputTargetRect(processor_.Get(), TRUE, &whole);
        D3D11_VIDEO_PROCESSOR_STREAM stream{};
        stream.Enable = TRUE;
        stream.pInputSurface = input.Get();
        if (FAILED(video_context_->VideoProcessorBlt(processor_.Get(), target.Get(), 0, 1, &stream))) {
            return nullptr;
        }
        return output;
    }

private:
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11VideoDevice> video_device_;
    ComPtr<ID3D11VideoContext> video_context_;
    ComPtr<ID3D11VideoProcessorEnumerator> enumerator_;
    ComPtr<ID3D11VideoProcessor> processor_;
    std::shared_ptr<UploadTextures> outputs_;
    // The crops copied to their own size, for the processor.
    std::shared_ptr<UploadTextures> inputs_;
    Size picture_;
    RECT crop_;
    Size output_;
    DXGI_FORMAT format_ = DXGI_FORMAT_NV12;
    D3D11_BOX box_{};
    RECT source_{};
};
#else
// FFmpeg's choice of pictures on macOS: VideoToolbox's, for 4:2:0 video of 8
// or 10 bits, which it gives in NV12's or P010's layout, as the presenter
// draws them; else none (the decoder then fails, and the video is decoded in
// software, as on Windows for a GPU without the video's decoder).
AVPixelFormat videotoolbox_format(AVCodecContext* context, const AVPixelFormat* formats) {
    const AVPixelFormat software = context->sw_pix_fmt;
    const bool drawn = software == AV_PIX_FMT_YUV420P || software == AV_PIX_FMT_YUVJ420P ||
                       software == AV_PIX_FMT_YUV420P10LE || software == AV_PIX_FMT_NV12 ||
                       software == AV_PIX_FMT_P010LE;
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_VIDEOTOOLBOX && drawn) {
            return *format;
        }
    }
    return AV_PIX_FMT_NONE;
}

// Whether FFmpeg decodes `codec` with VideoToolbox.
bool decodes_on_gpu(const AVCodec* codec) {
    return decodes_with(codec, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, AV_PIX_FMT_VIDEOTOOLBOX);
}
#endif

}  // namespace

namespace {

enum class CountedCodec { hevc, vvc, h264 };

// The keyframes of an HEVC, VVC or H.264 video in a container whose packets
// repeat timestamps (always_counted_), whose frames are counted from its start:
// each keyframe's place in the file, its time and the number of the first
// frame a decoder starting there gives. Counted from the packets' NAL
// headers, as a raw stream's are (raw_keyframes.h; H264Keyframes for
// H.264, whose leading pictures are told by their times), without decoding; read
// as far as a seek needs, once for the process. Without it, each seek back
// decoded the file again from its start.
class ContainerKeyframes {
public:
    struct Start {
        std::int64_t place = 0;  // the keyframe packet's place in the file
        std::int64_t time = 0;   // its time, in its stream's time base
        std::int64_t first_output = 0;
    };

    ContainerKeyframes(std::filesystem::path path, CountedCodec codec)
        : path_(std::move(path)), counting_("", codec == CountedCodec::vvc ? RawCodec::vvc : RawCodec::hevc), codec_(codec) {}
    ~ContainerKeyframes() { close(); }
    ContainerKeyframes(const ContainerKeyframes&) = delete;
    ContainerKeyframes& operator=(const ContainerKeyframes&) = delete;

    // The last keyframe from which decoding gives frame `frame`, reading the
    // file's packets further as needed. Nothing when they cannot be read or
    // counted, or `stop` says to stop (asked between packets, and by FFmpeg
    // between its reads of the file).
    std::optional<Start> start_for(std::int64_t frame, const std::function<bool()>& stop) {
        const std::lock_guard lock(mutex_);
        stop_ = &stop;
        const auto known = [&] {
            const std::vector<RawKeyframe>& keys = found_keys();
            return !keys.empty() && keys.back().first_output > frame;
        };
        bool stopped = false;
        while (!failed_ && !ended_ && usable() && !known()) {
            if (stop() || !read_packet()) {
                stopped = true;
                break;
            }
        }
        // Open only while read: an open file could not be deleted or
        // written again on Windows.
        close();
        stop_ = nullptr;
        if (stopped || failed_ || !usable()) {
            return std::nullopt;
        }
        const std::vector<RawKeyframe>& keys = found_keys();
        const auto after = std::upper_bound(keys.begin(), keys.end(), frame, [](std::int64_t number, const RawKeyframe& key) {
            return number < key.first_output;
        });
        if (after == keys.begin()) {
            return std::nullopt;
        }
        const RawKeyframe& key = *std::prev(after);
        const auto time = times_.find(key.offset);
        if (time == times_.end()) {
            return std::nullopt;
        }
        return Start{key.offset, time->second, key.first_output};
    }

    // The first frame given from the keyframe packet at `place`, where it is
    // one counted (a seek can land on an earlier keyframe than asked).
    std::optional<std::int64_t> first_output_at(std::int64_t place) {
        const std::lock_guard lock(mutex_);
        const std::vector<RawKeyframe>& keys = found_keys();
        const auto found = std::lower_bound(keys.begin(), keys.end(), place,
                                            [](const RawKeyframe& key, std::int64_t at) { return key.offset < at; });
        if (found == keys.end() || found->offset != place) {
            return std::nullopt;
        }
        return found->first_output;
    }

private:
    const std::vector<RawKeyframe>& found_keys() const {
        return codec_ == CountedCodec::h264 ? h264_.keyframes() : counting_.keyframes();
    }
    bool usable() const { return codec_ == CountedCodec::h264 ? h264_.usable() : counting_.usable(); }

    void close() {
        av_packet_free(&packet_);
        avformat_close_input(&format_);
    }

    // Opens the file, and where some of it was read, goes back to where
    // that stopped: sought to the last keyframe read, then read on past
    // the last packet counted, which must come before any other after it.
    bool open() {
        if (!open_file()) {
            return false;
        }
        if (last_place_ < 0) {
            return true;
        }
        if (av_seek_frame(format_, stream_, last_key_time_, AVSEEK_FLAG_BACKWARD) < 0) {
            return false;
        }
        while (av_read_frame(format_, packet_) >= 0) {
            const bool video = packet_->stream_index == stream_;
            const std::int64_t place = packet_->pos;
            av_packet_unref(packet_);
            if (video && place == last_place_) {
                return true;
            }
            if (video && place > last_place_) {
                return false;
            }
        }
        return false;
    }

    bool open_file() {
        if (!open_media(format_, path_, AVIOInterruptCB{&ContainerKeyframes::interrupted, this})) {
            return false;
        }
        stream_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (stream_ < 0) {
            return false;
        }
        read_only(*format_, stream_);
        // The NAL units' length fields: their size is in the stream's
        // configuration record (avcC, hvcC, vvcC); none means start codes,
        // not read here.
        const AVCodecParameters* parameters = format_->streams[stream_]->codecpar;
        const int least = codec_ == CountedCodec::h264 ? 7 : 23;
        if (parameters->extradata == nullptr || parameters->extradata_size < least) {
            return false;
        }
        const std::uint8_t* record = parameters->extradata;
        if (codec_ == CountedCodec::h264) {
            // Fields coded apart may come a packet each: one picture a
            // packet is counted, so only frames are.
            if (record[0] != 1 || (parameters->field_order != AV_FIELD_PROGRESSIVE &&
                                   parameters->field_order != AV_FIELD_UNKNOWN)) {
                return false;
            }
            length_size_ = (record[4] & 3) + 1;
        } else if (codec_ == CountedCodec::hevc) {
            if (record[0] != 1) {
                return false;
            }
            length_size_ = (record[21] & 3) + 1;
        } else {
            length_size_ = ((record[0] >> 1) & 3) + 1;
        }
        packet_ = av_packet_alloc();
        return packet_ != nullptr;
    }

    // FFmpeg's reading asks it whether to stop: the opening of a file on a
    // slow share would otherwise hold up Cancel and the next seek.
    static int interrupted(void* self) { return (*static_cast<ContainerKeyframes*>(self)->stop_)() ? 1 : 0; }

    // Reads the next packet of the video and counts its pictures. False when
    // told to stop, with no conclusion drawn from what it read: a read cut
    // short looks like a file that failed or ended, or gives half a packet,
    // and the map is kept for the life of the process. The next seek reads
    // on from the last packet counted (open).
    bool read_packet() {
        const bool opened = format_ != nullptr || open();
        const int result = opened ? av_read_frame(format_, packet_) : AVERROR_UNKNOWN;
        if ((*stop_)()) {
            return false;
        }
        if (result == AVERROR_EOF) {
            ended_ = true;
            if (codec_ == CountedCodec::h264) {
                h264_.finish();
            } else {
                counting_.finish();
            }
            return true;
        }
        if (result < 0) {
            failed_ = true;
            return true;
        }
        if (packet_->stream_index == stream_) {
            if (packet_->pos < 0) {
                failed_ = true;  // a keyframe could not be told when sought to
            } else {
                if ((packet_->flags & AV_PKT_FLAG_KEY) != 0 && packet_->pts != AV_NOPTS_VALUE) {
                    times_[packet_->pos] = packet_->pts;
                    last_key_time_ = packet_->pts;
                }
                last_place_ = packet_->pos;
                if (codec_ == CountedCodec::h264) {
                    count_h264();
                } else {
                    counting_.add_packet(packet_->pos, packet_->data, static_cast<std::size_t>(packet_->size),
                                         length_size_);
                }
            }
        }
        av_packet_unref(packet_);
        return true;
    }

    // An H.264 packet: its NAL units after start codes, as H264Keyframes
    // reads them, and its time.
    void count_h264() {
        if (packet_->pts == AV_NOPTS_VALUE) {
            failed_ = true;  // its leading pictures could not be told
            return;
        }
        std::vector<std::uint8_t> annex_b;
        annex_b.reserve(static_cast<std::size_t>(packet_->size) + 16);
        const std::uint8_t* data = packet_->data;
        const std::size_t size = static_cast<std::size_t>(packet_->size);
        std::size_t at = 0;
        while (at + static_cast<std::size_t>(length_size_) <= size) {
            std::size_t length = 0;
            for (int byte = 0; byte < length_size_; ++byte) {
                length = length << 8 | data[at + static_cast<std::size_t>(byte)];
            }
            at += static_cast<std::size_t>(length_size_);
            if (length == 0 || at + length > size) {
                break;
            }
            annex_b.insert(annex_b.end(), {0, 0, 0, 1});
            annex_b.insert(annex_b.end(), data + at, data + at + length);
            at += length;
        }
        h264_.add_packet(packet_->pos, packet_->pts, annex_b);
    }

    std::filesystem::path path_;
    std::mutex mutex_;
    const std::function<bool()>* stop_ = nullptr;  // the caller's, while start_for runs
    RawKeyframes counting_;
    H264Keyframes h264_;
    CountedCodec codec_;
    AVFormatContext* format_ = nullptr;
    AVPacket* packet_ = nullptr;
    int stream_ = -1;
    int length_size_ = 4;
    std::map<std::int64_t, std::int64_t> times_;  // each keyframe packet's time, by its place
    // The last packet counted, and the time of the last keyframe at or before it, to read on from.
    std::int64_t last_place_ = -1;
    std::int64_t last_key_time_ = 0;
    bool ended_ = false;
    bool failed_ = false;
};

// The keyframes of the video at `path`, shared for the life of the process
// by the file's path, size and time (a file written again is read again).
std::shared_ptr<ContainerKeyframes> container_keyframes(const std::filesystem::path& path, CountedCodec codec) {
    const std::string key = platform::file_key(path) + '|' + std::to_string(static_cast<int>(codec));
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<ContainerKeyframes>> maps;
    const std::lock_guard lock(mutex);
    std::shared_ptr<ContainerKeyframes>& map = maps[key];
    if (!map) {
        map = std::make_shared<ContainerKeyframes>(path, codec);
    }
    return map;
}

// A decoder of `stream`, not started yet: on the GPU `gpu`, or in software
// without one. `exported`: the side data its frames carry (export_side_data).
// Nothing when out of memory.
AVCodecContext* make_decoder(const AVCodec* codec, const AVStream& stream, AVBufferRef* gpu, int exported) {
    AVCodecContext* made = avcodec_alloc_context3(codec);
    if (made == nullptr) {
        return nullptr;
    }
    avcodec_parameters_to_context(made, stream.codecpar);
    made->pkt_timebase = stream.time_base;
    made->export_side_data |= exported;
    if (gpu != nullptr) {
        made->hw_device_ctx = av_buffer_ref(gpu);
#ifdef _WIN32
        made->get_format = direct3d_format;
#else
        made->get_format = videotoolbox_format;
#endif
        made->extra_hw_frames = held_frames;
    } else {
        made->thread_count = 0;  // as many as the CPU has
    }
    return made;
}

}  // namespace

// What one opening of the video holds: the file read, the decoder, and for
// software decoding the upload's staging texture and converter.
struct FfmpegNativeVideo::Decoding {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    // AV1's or AV2's decoder in software (dav1d, splot), in place of `codec`.
    std::unique_ptr<SoftwareVideo> software;
    // An AV2 video's temporal units, read by the app (av2_stream.h) in place
    // of `format`: FFmpeg cannot read AV2, and avmenc's IVF frames and WebM
    // blocks hold several pictures, which splot is given a unit at a time so
    // that each is timed by its number. Its closed-loop keyframes, to seek to
    // (av2::closed_keyframes: found once for the process).
    std::optional<av2::Reader> av2_reader;
    std::shared_ptr<const std::vector<av2::TemporalUnit>> av2_keyframes;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwsContext* converter = nullptr;
    int stream = -1;
    AVRational time_base{};
    // One frame's time (ns), from the stream's frame rate.
    std::int64_t frame_ns = 0;
    bool hardware = false;
    std::string codec_name;
#ifdef _WIN32
    ComPtr<ID3D11Texture2D> staging;
    std::shared_ptr<UploadTextures> uploads;
    std::unique_ptr<Downscaler> downscaler;
#endif
    // Whether the source could not be scaled down (it is then shown at its
    // own size).
    bool downscale_failed = false;
    // Whether the packets ran out, so that the decoder is being emptied.
    bool draining = false;

    Decoding() = default;
    Decoding(const Decoding&) = delete;
    Decoding& operator=(const Decoding&) = delete;
    ~Decoding() {
        sws_freeContext(converter);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&format);
    }

    // As avcodec_send_packet, avcodec_receive_frame and avcodec_flush_buffers,
    // with whichever decoder decodes.
    // As av_read_frame: the next packet, from the file or the AV2 reader (a
    // unit, timed by its number, in a time base of one frame).
    int read(AVPacket* into) {
        if (!av2_reader) {
            const int result = av_read_frame(format, into);
            if (result >= 0 && into->stream_index == stream && references_outlive_flush()) {
                keep_configuration(*into);
            }
            return result;
        }
        const std::optional<av2::TemporalUnit> unit = av2_reader->next();
        if (!unit) {
            return AVERROR_EOF;
        }
        if (av_new_packet(into, static_cast<int>(unit->data.size())) < 0) {
            return AVERROR(ENOMEM);
        }
        std::memcpy(into->data, unit->data.data(), unit->data.size());
        into->pts = into->dts = unit->number;
        into->stream_index = stream;
        if (unit->kind.closed_key) {
            into->flags |= AV_PKT_FLAG_KEY;
        }
        return 0;
    }
    int send(const AVPacket* given) {
        if (software) {
            return software->send(given);
        }
        if (given != nullptr && std::exchange(flushed_, false)) {
            start_after_flush(*given);
        } else if (given != nullptr && shown_before_start(*given)) {
            return 0;
        }
        return avcodec_send_packet(codec, given);
    }
    int receive(AVFrame* into) { return software ? software->receive(into) : avcodec_receive_frame(codec, into); }
    // After a seek: nothing from before it is used or given.
    void flush() {
        if (software) {
            software->flush();
            return;
        }
        avcodec_flush_buffers(codec);
        flushed_ = true;
        // FFmpeg's HEVC decoder keeps the frames it had ready (9.0.2's
        // hevc_decode_flush leaves output_fifo): the first after a seek was
        // then one from before it.
        while (avcodec_receive_frame(codec, frame) >= 0) {
            av_frame_unref(frame);
        }
    }
    // Lets the frame last received go.
    void unref_frame() {
        av_frame_unref(frame);
        if (software) {
            software->release();
        }
    }

private:
    // Whether the GPU's decoder can use pictures from before a seek. H.264
    // takes a picture's references from those kept, in their order, and only
    // an IDR picture empties them: sought to another keyframe (an open GOP's
    // I picture), the wrong ones were used. HEVC names each reference, and
    // VP9 and AV1 start anew at a keyframe.
    bool references_outlive_flush() const {
        return NativeDevice::keeps_references && hardware && codec->codec_id == AV_CODEC_ID_H264;
    }
    // `first`: the first packet after a seek. Where it is no IDR picture, a
    // new decoder takes it; from an IDR picture the one there is right, and a
    // seek some milliseconds sooner there (VideoToolbox's start).
    void start_after_flush(const AVPacket& first) {
        start_pts_ = AV_NOPTS_VALUE;
        if (!references_outlive_flush() ||
            h264_idr_picture({first.data, static_cast<std::size_t>(first.size)}, length_bytes())) {
            return;
        }
        renew_decoder();
        start_pts_ = first.pts;
        start_dts_ = first.dts;
    }
    // Whether `given` is one of the pictures that follow the keyframe started
    // at but are shown before it. Their references came before the seek, and
    // VideoToolbox gave up at them; a seek starts at or before the frame
    // sought, so none of them is it. They come right after the keyframe (and
    // its second field, timed as it or not at all): the first picture shown
    // after it ends them, or one timed before the keyframe's own decoding,
    // as where a stream's times jump back.
    bool shown_before_start(const AVPacket& given) {
        if (start_pts_ == AV_NOPTS_VALUE || given.pts == AV_NOPTS_VALUE || given.pts == start_pts_) {
            return false;
        }
        const bool before = given.pts < start_pts_ && (start_dts_ == AV_NOPTS_VALUE || given.pts >= start_dts_);
        if (!before) {
            start_pts_ = AV_NOPTS_VALUE;
        }
        return before;
    }
    // A new decoder in place of `codec`, set up alike.
    void renew_decoder() {
        AVCodecContext* made =
            make_decoder(codec->codec, *format->streams[stream], codec->hw_device_ctx, codec->export_side_data);
        if (made == nullptr || avcodec_open2(made, made->codec, nullptr) < 0) {
            avcodec_free_context(&made);
            app_log::write(app_log::Level::warning, "vml.playback",
                           "Video Compare: no new decoder could be started after a seek: pictures can be wrong until "
                           "the next IDR picture");
            return;
        }
        avcodec_free_context(&codec);
        codec = made;
    }
    // Keeps the stream's extradata, which a new decoder is given, that of the
    // part being read. A video joined from several has one for each part,
    // which FFmpeg gives with the part's first packet, and not again after a
    // seek within it. An MPEG-TS has none (the app's FFmpeg is built without
    // extract_extradata): its SPS and PPS are in the packets, in some files
    // in the first alone.
    void keep_configuration(const AVPacket& given) {
        std::size_t size = 0;
        const std::uint8_t* side = av_packet_get_side_data(&given, AV_PKT_DATA_NEW_EXTRADATA, &size);
        std::span<const std::uint8_t> next(side, side != nullptr ? size : 0);
        if (next.empty() && length_bytes() == 0) {
            next = h264_sets_before_picture({given.data, static_cast<std::size_t>(given.size)});
        }
        if (next.empty()) {
            return;
        }
        auto* copy = static_cast<std::uint8_t*>(av_mallocz(next.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (copy == nullptr) {
            return;
        }
        std::ranges::copy(next, copy);
        AVCodecParameters& kept = *format->streams[stream]->codecpar;
        av_freep(&kept.extradata);
        kept.extradata = copy;
        kept.extradata_size = static_cast<int>(next.size());
    }
    // How many bytes the length before each of H.264's NAL units has (an avcC record says it); 0: start codes.
    int length_bytes() const {
        const AVCodecParameters& now = *format->streams[stream]->codecpar;
        return now.extradata_size > 4 && now.extradata[0] == 1 ? (now.extradata[4] & 3) + 1 : 0;
    }

    bool flushed_ = false;  // and no packet decoded since
    // The keyframe's times a new decoder was started at, while the pictures shown before it can follow.
    std::int64_t start_pts_ = AV_NOPTS_VALUE;
    std::int64_t start_dts_ = AV_NOPTS_VALUE;
};

FfmpegNativeVideo::FfmpegNativeVideo(std::shared_ptr<NativeDevice> device, FrameComparison comparison, FrameSide side,
                                     const PreviewColorSettings& colors, int position_ms, QObject* parent)
    : NativeVideo(parent), device_(std::move(device)), comparison_(std::move(comparison)), side_(side) {
    const VideoInfo& info = frame_video_info(comparison_, side_);
    shaded_ = native_shading_mode(info, colors);
    if (shaded_ != NativeShading::none) {
        shading_ = shading_parameters(*hdr_kind(info), info.color_primaries, shaded_ == NativeShading::hdr);
    }
    // The source played scaled down (source_playback_comparison): its crop
    // made the comparison's smaller size.
    if (side_ == FrameSide::source) {
        scale_to_ = source_scaled_size(comparison_);
    }
    // How far the test video's frames are from the reference's (the leads,
    // side_lead): its times are counted on the reference's, the frames before
    // the reference's first never given, those after it from their time.
    const long long lead = side_lead(comparison_, side_);
    if (lead != 0 && comparison_.fps > 0) {
        lead_ns_ = std::llround(static_cast<double>(lead) * 1e9 / comparison_.fps);
    }
    // Opened at the video's first frame, which says where frames are counted
    // from, and then sought (also to 0 with a lead).
    if (position_ms > 0 || lead_ns_ != 0) {
        mailbox_.seek(position_ms);
    }
}

FfmpegNativeVideo::~FfmpegNativeVideo() {
    cancel();
    wait();
}

namespace {

// An AV2 video's decoding: its units from the app's reader, splot in
// software (no GPU decodes AV2), at `fps` (the video's: av2_probe.h), and its
// closed-loop keyframes found to seek to.
std::unique_ptr<FfmpegNativeVideo::Decoding> open_av2(const std::filesystem::path& path, bool hardware, double fps,
                                                       QString& error, const GrainDecoding& grain) {
    if (hardware) {
        error = QStringLiteral("no GPU decoder for av2");
        return nullptr;
    }
    auto decoding = std::make_unique<FfmpegNativeVideo::Decoding>();
    decoding->packet = av_packet_alloc();
    decoding->frame = av_frame_alloc();
    if (decoding->packet == nullptr || decoding->frame == nullptr) {
        error = QStringLiteral("Out of memory");
        return nullptr;
    }
    try {
        decoding->software = std::make_unique<SplotVideo>(grain.apply_grain);
        decoding->av2_keyframes = av2::closed_keyframes(path);
        decoding->av2_reader.emplace(path);
    } catch (const std::exception& problem) {
        error = QStringLiteral("AV2 cannot be decoded: %1").arg(QString::fromUtf8(problem.what()));
        return nullptr;
    }
    const Rational rate = limit_denominator(fps > 0 ? fps : 25.0);
    decoding->stream = 0;
    decoding->time_base = AVRational{static_cast<int>(rate.denominator), static_cast<int>(rate.numerator)};
    decoding->frame_ns = av_rescale(1'000'000'000, rate.denominator, rate.numerator);
    decoding->codec_name = "splot";
    return decoding;
}

// Opens `path` and its video's decoder: with the GPU's video decoding on
// `device` (`hardware`: Direct3D 11's, VideoToolbox's on macOS), or in
// software (FFmpeg's decoders, dav1d for AV1); its reading stops when
// `interrupt` says so. Its film grain is added or left out as `grain` says,
// as the scores are made: a VVC video by VVdeC, in software (`vvdec_missing`
// set where this FFmpeg has no VVdeC and the H.274 grain only VVdeC adds is
// then left out). Returns nothing, with `error` set, when it cannot.
// An AV2 video, which FFmpeg cannot read, is opened by open_av2 at `fps`,
// the frame rate its probe found.
std::unique_ptr<FfmpegNativeVideo::Decoding> open_video(const std::filesystem::path& path, NativeDevice& device,
                                                         bool hardware, const AVIOInterruptCB& interrupt,
                                                         QString& error, const GrainDecoding& grain,
                                                         bool& vvdec_missing, double fps) {
    if (av2::container_of(path)) {
        return open_av2(path, hardware, fps, error, grain);  // FFmpeg cannot read AV2
    }
    auto decoding = std::make_unique<FfmpegNativeVideo::Decoding>();
    if (const MediaOpening opening = open_media(decoding->format, path, interrupt); !opening) {
        using Step = MediaOpening::Step;
        error = opening.step == Step::out_of_memory ? QStringLiteral("Out of memory")
                : opening.step == Step::not_opened
                    ? QStringLiteral("Could not open the video: %1").arg(error_text(opening.error))
                    : QStringLiteral("Could not read the video: %1").arg(error_text(opening.error));
        return nullptr;
    }
    const AVCodec* codec = nullptr;
    decoding->stream = av_find_best_stream(decoding->format, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (decoding->stream < 0 || codec == nullptr) {
        error = QStringLiteral("The bundled FFmpeg cannot decode this video");
        return nullptr;
    }
    // Only the video is read: the soundtrack plays on its own.
    read_only(*decoding->format, decoding->stream);
    const AVStream* stream = decoding->format->streams[decoding->stream];
    decoding->time_base = stream->time_base;
    const AVRational rate = stream->avg_frame_rate.num > 0 ? stream->avg_frame_rate : stream->r_frame_rate;
    decoding->frame_ns = rate.num > 0 ? av_rescale(1'000'000'000, rate.den, rate.num) : 41'666'667;
    decoding->codec_name = codec->name;
    if (hardware && !decodes_on_gpu(codec)) {
#ifdef _WIN32
        error = QStringLiteral("no Direct3D 11 decoder for %1").arg(QString::fromUtf8(codec->name));
#else
        error = QStringLiteral("no VideoToolbox decoder for %1").arg(QString::fromUtf8(codec->name));
#endif
        return nullptr;
    }
    decoding->packet = av_packet_alloc();
    decoding->frame = av_frame_alloc();
    if (decoding->packet == nullptr || decoding->frame == nullptr) {
        error = QStringLiteral("Out of memory");
        return nullptr;
    }
    if (!hardware && codec->id == AV_CODEC_ID_AV1) {
        // FFmpeg's own AV1 decoder only drives a GPU's: in software, dav1d
        // decodes it.
        try {
            decoding->software = std::make_unique<Dav1dVideo>(*stream->codecpar, grain.apply_grain);
        } catch (const std::exception& problem) {
            error = QStringLiteral("AV1 cannot be decoded in software: %1").arg(QString::fromUtf8(problem.what()));
            return nullptr;
        }
        decoding->codec_name = "libdav1d";
        return decoding;
    }
    bool export_grain = grain.export_grain;
    vvdec_missing = false;
    AVDictionary* options = nullptr;
    if (!hardware && grain.decoder != nullptr) {
        if (const AVCodec* named = avcodec_find_decoder_by_name(grain.decoder)) {
            codec = named;
            decoding->codec_name = codec->name;
            // VVdeC decodes with every thread the CPU has (thread_count 0 below).
            av_dict_set_int(&options, "parse_delay", video_compare_parse_delay(std::thread::hardware_concurrency()), 0);
        } else if (grain.only_decoder_adds) {
            vvdec_missing = true;  // FFmpeg's own decoder, the grain only VVdeC adds left out
            export_grain = true;
        }  // else FFmpeg's own decoder, adding or leaving out its grain as the scores have it
    }
    decoding->codec = make_decoder(codec, *stream, hardware ? device.hardware() : nullptr,
                                   export_grain ? AV_CODEC_EXPORT_DATA_FILM_GRAIN : 0);
    if (decoding->codec == nullptr) {
        av_dict_free(&options);
        error = QStringLiteral("Out of memory");
        return nullptr;
    }
    const int result = avcodec_open2(decoding->codec, codec, &options);
    av_dict_free(&options);
    if (result < 0) {
        error = QStringLiteral("Could not start the decoder: %1").arg(error_text(result));
        return nullptr;
    }
    decoding->hardware = hardware;
    return decoding;
}

// A picture's time on the stream's timeline (ns), or nothing.
std::optional<std::int64_t> picture_time(const FfmpegNativeVideo::Decoding& decoding, const AVFrame* frame) {
    std::int64_t stamp = frame->best_effort_timestamp;
    if (stamp == AV_NOPTS_VALUE) {
        stamp = frame->pts;
    }
    if (stamp == AV_NOPTS_VALUE) {
        return std::nullopt;
    }
    return av_rescale_q(stamp, decoding.time_base, AVRational{1, 1'000'000'000});
}

// Copies rows of `bytes` each.
void copy_rows(std::uint8_t* target, std::size_t target_pitch, const std::uint8_t* source, std::ptrdiff_t source_pitch,
               std::size_t bytes, int rows) {
    for (int row = 0; row < rows; ++row) {
        std::memcpy(target + target_pitch * static_cast<std::size_t>(row), source + source_pitch * row, bytes);
    }
}

// Writes `frame`'s picture, in 4:2:0 with three planes or two, into NV12's
// or P010's two planes at `luma` and `chroma`, `pitch` and `chroma_pitch`
// bytes a row (write_planes, below, fills their even sizes' edge).
bool copy_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                 std::size_t chroma_pitch) {
    const int width = frame->width;
    const int height = frame->height;
    const int chroma_width = (width + 1) / 2;
    const int chroma_height = (height + 1) / 2;
    const auto format = static_cast<AVPixelFormat>(frame->format);
    if (format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_P010LE) {
        const std::size_t sample = format == AV_PIX_FMT_NV12 ? 1 : 2;
        copy_rows(luma, pitch, frame->data[0], frame->linesize[0], sample * width, height);
        copy_rows(chroma, chroma_pitch, frame->data[1], frame->linesize[1], sample * 2 * chroma_width, chroma_height);
        return true;
    }
    if (format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_YUVJ420P) {
        copy_rows(luma, pitch, frame->data[0], frame->linesize[0], width, height);
        for (int row = 0; row < chroma_height; ++row) {
            std::uint8_t* out = chroma + chroma_pitch * static_cast<std::size_t>(row);
            const std::uint8_t* u = frame->data[1] + static_cast<std::ptrdiff_t>(frame->linesize[1]) * row;
            const std::uint8_t* v = frame->data[2] + static_cast<std::ptrdiff_t>(frame->linesize[2]) * row;
            for (int x = 0; x < chroma_width; ++x) {
                out[2 * x] = u[x];
                out[2 * x + 1] = v[x];
            }
        }
        return true;
    }
    if (format == AV_PIX_FMT_YUV420P10LE) {
        // P010 keeps the 10 bits at the top of each 16.
        for (int row = 0; row < height; ++row) {
            auto* out = reinterpret_cast<std::uint16_t*>(luma + pitch * static_cast<std::size_t>(row));
            const auto* in =
                reinterpret_cast<const std::uint16_t*>(frame->data[0] + static_cast<std::ptrdiff_t>(frame->linesize[0]) * row);
            for (int x = 0; x < width; ++x) {
                out[x] = static_cast<std::uint16_t>(in[x] << 6);
            }
        }
        for (int row = 0; row < chroma_height; ++row) {
            auto* out = reinterpret_cast<std::uint16_t*>(chroma + chroma_pitch * static_cast<std::size_t>(row));
            const auto* u =
                reinterpret_cast<const std::uint16_t*>(frame->data[1] + static_cast<std::ptrdiff_t>(frame->linesize[1]) * row);
            const auto* v =
                reinterpret_cast<const std::uint16_t*>(frame->data[2] + static_cast<std::ptrdiff_t>(frame->linesize[2]) * row);
            for (int x = 0; x < chroma_width; ++x) {
                out[2 * x] = static_cast<std::uint16_t>(u[x] << 6);
                out[2 * x + 1] = static_cast<std::uint16_t>(v[x] << 6);
            }
        }
        return true;
    }
    return false;
}

// copy_planes, and the luma plane's even size filled (fill_odd_edges).
bool write_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                  std::size_t chroma_pitch) {
    if (!copy_planes(frame, luma, chroma, pitch, chroma_pitch)) {
        return false;
    }
    const auto format = static_cast<AVPixelFormat>(frame->format);
    const std::size_t sample = format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_YUV420P10LE ? 2 : 1;
    fill_odd_edges(luma, pitch, frame->width, frame->height, sample);
    return true;
}

// Frees an AVFrame it owns.
struct FrameFree {
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};
using OwnedFrame = std::unique_ptr<AVFrame, FrameFree>;

// Whether pictures in `format` are uploaded as they are: 4:2:0, as NV12 or
// P010 hold them.
bool is_420(AVPixelFormat format) {
    return format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_YUV420P ||
           format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUV420P10LE;
}

// `frame` converted to P010 (`ten_bit`) or NV12 with `converter`, made or
// remade for it; nothing when it cannot be.
OwnedFrame converted_to_420(SwsContext*& converter, const AVFrame* frame, bool ten_bit) {
    const AVPixelFormat target = ten_bit ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    converter = sws_getCachedContext(converter, frame->width, frame->height, static_cast<AVPixelFormat>(frame->format),
                                     frame->width, frame->height, target, SWS_BICUBIC, nullptr, nullptr, nullptr);
    OwnedFrame converted(av_frame_alloc());
    if (converter == nullptr || converted == nullptr) {
        return nullptr;
    }
    converted->format = target;
    converted->width = frame->width;
    converted->height = frame->height;
    if (av_frame_get_buffer(converted.get(), 0) < 0 ||
        sws_scale(converter, frame->data, frame->linesize, 0, frame->height, converted->data, converted->linesize) <=
            0) {
        return nullptr;
    }
    return converted;
}

#ifdef _WIN32
// Makes sure `texture` is a `width` x `height` texture in `format`, for
// `usage` and `bind` (with `cpu_access`), making it again if not; false
// when it cannot be made.
bool ensure_texture(ID3D11Device* device, ComPtr<ID3D11Texture2D>& texture, UINT width, UINT height,
                    DXGI_FORMAT format, D3D11_USAGE usage, UINT bind, UINT cpu_access = 0) {
    if (texture) {
        D3D11_TEXTURE2D_DESC existing{};
        texture->GetDesc(&existing);
        if (existing.Width == width && existing.Height == height && existing.Format == format) {
            return true;
        }
    }
    D3D11_TEXTURE2D_DESC description{};
    description.Width = width;
    description.Height = height;
    description.MipLevels = 1;
    description.ArraySize = 1;
    description.Format = format;
    description.SampleDesc.Count = 1;
    description.Usage = usage;
    description.BindFlags = bind;
    description.CPUAccessFlags = cpu_access;
    texture.Reset();
    return SUCCEEDED(device->CreateTexture2D(&description, nullptr, &texture));
}
#endif

}  // namespace

// One playing of the video, on its decoder's thread: the opening, the
// frames' timeline, seeks, film grain, the frames given, and the switch to
// software decoding when the GPU's decoder fails.
class FfmpegNativeVideo::Session {
public:
    explicit Session(FfmpegNativeVideo& video)
        : video_(video),
          mailbox_(video.mailbox_),
          path_(frame_input_path(video.comparison_, video.side_)),
          interrupt_{[](void* mailbox) { return static_cast<DecoderMailbox*>(mailbox)->cancelled() ? 1 : 0; },
                     &video.mailbox_},
          hdr10_(video.shaded_ == NativeShading::none &&
                 hdr_kind(frame_video_info(video.comparison_, video.side_)) == "HDR10 / PQ"),
          info_(frame_video_info(video.comparison_, video.side_)),
          grain_(video_grain_decoding(info_)),
          always_counted_(!info_.is_raw_stream() && timestamps_repeat_known(path_).value_or(false)) {}

    // Decodes until cancelled, or until decoding fails (fail() says why).
    void run();

private:
    bool open();
    void note_film_grain();
    void make_seek();
    bool seek_from(std::int64_t time_ns);
    void check_seek(std::int64_t target_ns);
    bool seek_further_back();
    bool leave_out(const AVPacket& packet);
    // The frame the first one after a seek must come by: the one sought, or
    // the video's first where that is later.
    std::int64_t due_ns() const { return std::max(*seek_check_ns_, first_frame_ns()); }
    // The video's first frame, on the times that count from the lead.
    std::int64_t first_frame_ns() const { return -video_.lead_ns_; }
    std::int64_t counted_time_ns(std::int64_t number) const;
    std::int64_t counted_number(std::int64_t time_ns) const;
    RawKeyframes* raw_map();
    bool start_at(const RawKeyframe& start);
    ContainerKeyframes* container_map();
    bool start_at_packet(const ContainerKeyframes::Start& start);
    bool take_frames(QString& failure);
    std::optional<std::int64_t> frame_time();
    bool decode_on_in_software();
    bool give(const AVFrame* frame, std::int64_t time_ns);
    bool upload(const AVFrame* frame, NativeFrame& made);
    void scale_down(const AVFrame* frame, NativeFrame& made);
    void report(const NativeFrame& made);

    FfmpegNativeVideo& video_;
    DecoderMailbox& mailbox_;
    const std::filesystem::path path_;
    // FFmpeg's reading stops once cancelled: a file on a slow disk would
    // otherwise hold Cancel until its read ends.
    const AVIOInterruptCB interrupt_;
    // Why the video could not be opened, if it could not.
    QString why_;
    // The GPU's video decoding (Direct3D 11's, VideoToolbox's) where it
    // decodes the video, else software (FFmpeg's decoders, dav1d for AV1).
    std::unique_ptr<Decoding> decoding_;
    // PQ video shown as it comes (NativeFrame::hdr10).
    const bool hdr10_;
    // The video, and its film grain added or left out as it is scored.
    const VideoInfo info_;
    const GrainDecoding grain_;
    // Whether its grain was to be added by VVdeC, which this FFmpeg lacks.
    bool vvdec_missing_ = false;

    // The first frame's time on the stream's timeline.
    std::optional<std::int64_t> origin_ns_;
    // Frames before this time (from the first frame) are decoded, not given.
    std::int64_t keep_from_ns_ = std::numeric_limits<std::int64_t>::min();
    // A test video that starts later than the reference (side_lead below 0):
    // the first frame given since the last seek, when it comes after the time
    // sought, is given at that time, so that the video's place on the
    // reference's timeline is never empty before its first frame.
    bool hold_first_ = true;
    std::int64_t last_given_ns_ = -1;
    bool at_end_ = false;
    // The frame (its time from the first frame) the last seek is to reach,
    // until the first frame decoded after it shows that it does
    // (seek_further_back); and the time that seek started from.
    std::optional<std::int64_t> seek_check_ns_;
    std::int64_t seek_from_ns_ = 0;
    // Where (a decoding time, from the first frame) the last search for a
    // keyframe began, once its first packet is read, and the one before it:
    // from there on there is none, so the next one ends there.
    std::optional<std::int64_t> search_began_ns_;
    std::int64_t searched_from_ns_ = std::numeric_limits<std::int64_t>::max();
    // The packets before the next keyframe are left out (leave_out): after a
    // seek that can land on any packet. A decoder can refuse such a packet,
    // which looks like a video it cannot decode. A keyframe is a packet
    // FFmpeg flags as one: in an MPEG-TS its parser does, from what the
    // picture itself says.
    bool to_keyframe_ = false;
    // An H.264 keyframe can say nothing (an I picture, neither IDR nor with
    // a recovery point: some broadcasts), and is then not flagged, though the
    // decoder starts there. Where such pictures were left out and no keyframe
    // found, they are tried as keyframes, and from then on where that works.
    // Not in a video with flagged keyframes besides its first: there an I
    // picture is none, and the frames after it can refer to ones before it
    // (a damaged picture).
    enum class IPictures { left_out, seen, tried, refused } i_pictures_ = IPictures::left_out;
    // Decoding started from one since the seek being checked.
    bool from_i_picture_ = false;
    // A stream with no timestamps (a raw H.264, HEVC or VVC stream, as
    // VVenC writes them): its frames are counted from its start instead, at
    // the comparison's frame rate, as FFmpeg's command line counts them; this
    // is the number of the next frame. Nothing says where a frame of such a
    // stream is, so a seek decodes on to the frame, or from the stream's
    // start again to one already passed.
    std::optional<std::int64_t> counted_;
    // A file whose packets repeat timestamps (gpu_frames.h's timestamps_repeat_early): two pictures on one time
    // would be placed wrongly by their times, so they are counted from its start too, whatever times they have.
    bool always_counted_ = false;
    // Its keyframes, where it is a raw VVC or HEVC stream (raw_map).
    std::shared_ptr<RawKeyframes> raw_map_;
    bool raw_map_checked_ = false;
    // Its keyframes, where its packets repeat timestamps (container_map).
    std::shared_ptr<ContainerKeyframes> container_map_;
    bool container_map_checked_ = false;

    // What is done with the film grain (note_film_grain).
    playback::NativeDecoding::Grain grain_shown_ = playback::NativeDecoding::Grain::none;
    // Whether this way of decoding was reported (report).
    bool reported_ = false;
};

void FfmpegNativeVideo::run() { Session(*this).run(); }

void FfmpegNativeVideo::Session::run() {
    if (!open()) {
        return;
    }
    if (always_counted_) {
        counted_ = 0;
    }
    while (!mailbox_.cancelled()) {
        make_seek();
        if (at_end_) {
            // A seek in a video that gave no picture cannot be made: only Cancel ends this.
            mailbox_.wait_for_seek();
            continue;
        }
        if (!mailbox_.wait_for_room()) {
            continue;
        }
        int result = 0;
        if (!decoding_->draining) {
            result = decoding_->read(decoding_->packet);
            if (result == AVERROR_EOF) {
                decoding_->draining = true;
                result = decoding_->send(nullptr);
            } else if (result < 0) {
                if (!mailbox_.cancelled()) {
                    mailbox_.fail(QStringLiteral("Could not read the video: %1").arg(error_text(result)));
                }
                return;
            } else if (decoding_->packet->stream_index != decoding_->stream) {
                av_packet_unref(decoding_->packet);
                continue;
            } else if (leave_out(*decoding_->packet)) {
                av_packet_unref(decoding_->packet);
                continue;
            } else {
                result = decoding_->send(decoding_->packet);
                av_packet_unref(decoding_->packet);
            }
        }
        // Why this way of decoding failed, if it did.
        QString failure;
        if (result < 0 && result != AVERROR(EAGAIN) && result != AVERROR_EOF) {
            failure = QStringLiteral("Decoding failed: %1").arg(error_text(result));
        } else if (!take_frames(failure)) {
            return;
        }
        if (failure.isEmpty()) {
            continue;
        }
        if (!decoding_->hardware) {
            mailbox_.fail(failure);
            return;
        }
        if (!decode_on_in_software()) {
            return;
        }
    }
}

// Opens the video: with the GPU's decoder where it decodes it, else in
// software. False when neither can (fail() then says why).
bool FfmpegNativeVideo::Session::open() {
    // Not with the GPU's decoder where it would not add the grain or leave it
    // out as the video is scored, or would not give monochrome H.264's grey
    // chroma (as scoring plans it: pick_decode).
#ifdef _WIN32
    const bool grain_on_gpu = !grain_needs_software_decoding(info_, "d3d11va");
#else
    const bool grain_on_gpu = !grain_needs_software_decoding(info_, "videotoolbox");
#endif
    if (grain_on_gpu && !info_.monochrome_h264) {
        decoding_ = open_video(path_, *video_.device_, true, interrupt_, why_, grain_, vvdec_missing_, info_.fps);
    }
    if (!decoding_) {
        decoding_ = open_video(path_, *video_.device_, false, interrupt_, why_, grain_, vvdec_missing_, info_.fps);
    }
    if (!decoding_ && !mailbox_.cancelled()) {
        mailbox_.fail(why_);
    }
    note_film_grain();
    return decoding_ != nullptr;
}

// What is done with the film grain: added or left out as the video is
// scored, or not shown where VVdeC, which adds it, is missing.
void FfmpegNativeVideo::Session::note_film_grain() {
    using Grain = playback::NativeDecoding::Grain;
    const FilmGrainScoring grain = effective_film_grain(info_);
    if (grain.scoring == GrainScoring::none) {
        grain_shown_ = Grain::none;
    } else if (vvdec_missing_) {
        grain_shown_ = Grain::not_shown;
    } else {
        grain_shown_ = grain.scoring == GrainScoring::with ? Grain::added : Grain::left_out;
    }
}

// Makes the seek asked for, if any (once the first frame is known).
void FfmpegNativeVideo::Session::make_seek() {
    const std::optional<DecoderMailbox::Seek> seek = mailbox_.take_seek();
    if (!seek) {
        return;
    }
    const std::int64_t target_ns = static_cast<std::int64_t>(seek->position_ms) * 1'000'000;
    bool sought = true;
    if (!counted_) {
        sought = seek_from(target_ns);
        check_seek(target_ns);
        decoding_->flush();
        decoding_->draining = false;
        at_end_ = false;
    } else {
        // On the stream's count, from its first frame: moved by the leads.
        const std::int64_t stream_ns = target_ns + origin_ns_.value_or(0);
        const bool behind = stream_ns - counted_time_ns(1) / 2 < counted_time_ns(*counted_);
        // A raw VVC or HEVC stream starts again from the last keyframe before
        // the frame (raw_keyframes.h), not from its start, nor decodes on to
        // a frame far ahead; a frame a few seconds ahead is reached sooner
        // by decoding on.
        const bool far_ahead = stream_ns - counted_time_ns(*counted_) > counted_decode_on_ns;
        // So does a video in a container whose packets repeat timestamps,
        // from its keyframes (container_map), where it is HEVC, VVC or H.264.
        std::optional<RawKeyframe> start;
        std::optional<ContainerKeyframes::Start> placed;
        bool stopped = false;
        const auto stop = [this, &stopped] { return stopped = mailbox_.overtaken(); };
        if ((behind || far_ahead) && raw_map()) {
            start = raw_map_->start_for(counted_number(stream_ns), stop);
        } else if ((behind || far_ahead) && container_map()) {
            placed = container_map_->start_for(counted_number(stream_ns), stop);
        }
        if (stopped) {
            return;  // cancelled, or another seek asked for: made next
        }
        // A keyframe that could not be sought to left the file read
        // elsewhere: it is decoded again from its start.
        bool from_start = behind;
        if (placed && (behind || placed->first_output > *counted_)) {
            from_start = !start_at_packet(*placed);
        }
        if (start && (behind || start->first_output > *counted_)) {
            sought = start_at(*start);
        } else if (placed && !from_start) {
            // Sought to the keyframe.
        } else if (from_start) {
            std::unique_ptr<Decoding> again = open_video(path_, *video_.device_, decoding_->hardware, interrupt_, why_,
                                                         grain_, vvdec_missing_, info_.fps);
            sought = again != nullptr;
            if (again) {
                decoding_ = std::move(again);
                counted_ = 0;
                at_end_ = false;
            }
        }
    }
    // Accurate: the frames before it are decoded, not given, but the one on
    // screen at it is.
    const std::int64_t frame_ns = counted_ ? counted_time_ns(1) : decoding_->frame_ns;
    keep_from_ns_ = target_ns - frame_ns / 2;
    hold_first_ = true;
    // As if the frame before it was the last given: where the GPU's decoder
    // fails before giving another, software goes on from the frame sought
    // (decode_on_in_software), not from before the seek.
    last_given_ns_ = target_ns - frame_ns;
    if (!sought) {
        mailbox_.fail(QStringLiteral("FFmpeg could not seek to that frame."));
    }
    mailbox_.seek_made(*seek);
    if (at_end_) {
        mailbox_.say_ended();  // sought past the end of a counted stream already decoded to it
    }
}

// The keyframe map of a raw VVC or HEVC stream, read by FFmpeg's raw
// demuxers; nothing for any other video.
RawKeyframes* FfmpegNativeVideo::Session::raw_map() {
    if (!raw_map_checked_) {
        raw_map_checked_ = true;
        const AVFormatContext* format = decoding_->format;
        const std::string_view demuxer = format != nullptr ? format->iformat->name : "";
        if (demuxer == "vvc") {
            raw_map_ = raw_keyframes(path_, RawCodec::vvc);
        } else if (demuxer == "hevc") {
            raw_map_ = raw_keyframes(path_, RawCodec::hevc);
        }
    }
    return raw_map_.get();
}

// The number of a counted stream's frame shown at `time_ns`.
std::int64_t FfmpegNativeVideo::Session::counted_number(std::int64_t time_ns) const {
    const double frame_ns = static_cast<double>(counted_time_ns(1'000'000)) / 1e6;
    return std::max<std::int64_t>(0, std::llround(static_cast<double>(time_ns) / frame_ns));
}

// Goes on decoding a raw stream from keyframe `start`: the next frame given
// is its first. False when FFmpeg cannot seek to it.
bool FfmpegNativeVideo::Session::start_at(const RawKeyframe& start) {
    if (av_seek_frame(decoding_->format, decoding_->stream, start.offset, AVSEEK_FLAG_BYTE) < 0) {
        return false;
    }
    decoding_->flush();
    decoding_->draining = false;
    at_end_ = false;
    counted_ = start.first_output;
    return true;
}

// The keyframe map of an HEVC, VVC or H.264 video in a container whose packets
// repeat timestamps; nothing for any other video.
ContainerKeyframes* FfmpegNativeVideo::Session::container_map() {
    if (!container_map_checked_) {
        container_map_checked_ = true;
        const AVFormatContext* format = decoding_->format;
        if (always_counted_ && format != nullptr) {
            const AVCodecID codec = format->streams[decoding_->stream]->codecpar->codec_id;
            if (codec == AV_CODEC_ID_HEVC) {
                container_map_ = container_keyframes(path_, CountedCodec::hevc);
            } else if (codec == AV_CODEC_ID_VVC) {
                container_map_ = container_keyframes(path_, CountedCodec::vvc);
            } else if (codec == AV_CODEC_ID_H264) {
                container_map_ = container_keyframes(path_, CountedCodec::h264);
            }
        }
    }
    return container_map_.get();
}

// Goes on decoding from the keyframe `start`, sought by its time: the next
// frame given is its first. The first packet read must be a keyframe the
// map counted (the one asked for, or one before it where the file's index
// has no entry for it); false when it is not, or FFmpeg cannot seek.
bool FfmpegNativeVideo::Session::start_at_packet(const ContainerKeyframes::Start& start) {
    if (av_seek_frame(decoding_->format, decoding_->stream, start.time, AVSEEK_FLAG_BACKWARD) < 0) {
        return false;
    }
    decoding_->flush();
    decoding_->draining = false;
    at_end_ = false;
    while (true) {
        int result = decoding_->read(decoding_->packet);
        if (result < 0) {
            return false;
        }
        if (decoding_->packet->stream_index != decoding_->stream) {
            av_packet_unref(decoding_->packet);
            continue;
        }
        const std::optional<std::int64_t> first = container_map_->first_output_at(decoding_->packet->pos);
        if (first && *first <= start.first_output) {
            result = decoding_->send(decoding_->packet);
        }
        av_packet_unref(decoding_->packet);
        if (!first || *first > start.first_output || result < 0) {
            return false;
        }
        counted_ = *first;
        return true;
    }
}

// Seeks to the keyframe before `time_ns` (from the first frame). False when
// FFmpeg cannot seek.
bool FfmpegNativeVideo::Session::seek_from(std::int64_t time_ns) {
    seek_from_ns_ = time_ns;
    to_keyframe_ = seeks_to_any_packet(info_);
    const std::int64_t stamp = av_rescale_q(*origin_ns_ + time_ns, AVRational{1, 1'000'000'000}, decoding_->time_base);
    if (decoding_->av2_reader) {
        // AV2: to the last closed-loop keyframe at or before it (the time base
        // is a frame: the stamp is the frame's number).
        const std::vector<av2::TemporalUnit>& keyframes = *decoding_->av2_keyframes;
        if (keyframes.empty()) {
            return false;
        }
        auto key = std::upper_bound(keyframes.begin(), keyframes.end(), stamp,
                                    [](std::int64_t number, const av2::TemporalUnit& unit) { return number < unit.number; });
        decoding_->av2_reader->seek(key == keyframes.begin() ? keyframes.front() : *std::prev(key));
        return true;
    }
    return av_seek_frame(decoding_->format, decoding_->stream, stamp, AVSEEK_FLAG_BACKWARD) >= 0;
}

// The seek just made is to reach `target_ns`: checked until a frame shows it
// does (seek_further_back).
void FfmpegNativeVideo::Session::check_seek(std::int64_t target_ns) {
    seek_check_ns_ = target_ns;
    search_began_ns_.reset();
    searched_from_ns_ = std::numeric_limits<std::int64_t>::max();
    from_i_picture_ = false;
}

// The first frame decoded after a seek came after the frame it was for, or
// none came before the file's end: the seek landed after the keyframe the
// frame is decoded from.
// - An MP4's or MOV's demuxer chooses the keyframe by its decoding time, and
//   with an open GOP that can be a keyframe shown after the frame, whose
//   leading frames (the frame among them) cannot be decoded from it. VVenC's
//   random access (an open GOP of 32 frames) decodes each keyframe 36 frames
//   before it is shown, and a seek to any of the 30 or 31 frames before one
//   showed the keyframe instead.
// - An MPEG-TS has no index: a seek lands on any packet, and decoding starts
//   at the next keyframe (to_keyframe_), if there is one.
// Seeks again, from 1 s before the frame, then 2 s, 4 s and so on, the last
// time from the file's start. False once that was of no use either.
bool FfmpegNativeVideo::Session::seek_further_back() {
    // An MPEG-TS's packets are sought by their decoding times, and the first
    // frame's is before its own: a seek to the first frame itself can land
    // after it. (Others' demuxers find the first keyframe by its own time,
    // and FLV's and AVI's refuse an earlier one.)
    constexpr std::int64_t before_first_ns = 60'000'000'000;
    const std::int64_t file_start_ns = first_frame_ns() - (seeks_to_any_packet(info_) ? before_first_ns : 0);
    if (seek_from_ns_ <= file_start_ns) {
        return false;
    }
    std::int64_t back_ns = std::max<std::int64_t>(1'000'000'000, 2 * (*seek_check_ns_ - seek_from_ns_));
    searched_from_ns_ = std::min(searched_from_ns_, search_began_ns_.value_or(searched_from_ns_));
    search_began_ns_.reset();
    // Far further apart than encoders put keyframes by default (250 frames),
    // so that I pictures between flagged keyframes are not taken for them.
    constexpr std::int64_t keyframes_apart_ns = 32'000'000'000;
    if (back_ns > keyframes_apart_ns && i_pictures_ == IPictures::seen) {
        i_pictures_ = IPictures::tried;
        back_ns = 1'000'000'000;
        searched_from_ns_ = std::numeric_limits<std::int64_t>::max();  // not yet for them
    } else if (back_ns > keyframes_apart_ns && from_i_picture_) {
        i_pictures_ = IPictures::refused;  // the decoder gives nothing from them
    }
    const std::int64_t earlier_ns = *seek_check_ns_ - back_ns;
    const bool from_start = earlier_ns <= first_frame_ns();
    if (!seek_from(from_start ? file_start_ns : earlier_ns)) {
        return false;
    }
    if (from_start) {
        to_keyframe_ = false;  // decoded as when the video was opened
    }
    decoding_->flush();
    decoding_->draining = false;
    at_end_ = false;
    return true;
}

// Whether the packet just read is not to be decoded: after a seek that can
// land on any packet, those before the next keyframe. Once they are past the
// frame sought, or where the last search began, no keyframe to come can help:
// sought further back at once, not after reading on to the next keyframe, or
// to the file's end. So too where decoding started, but gave no frame by far
// past it.
bool FfmpegNativeVideo::Session::leave_out(const AVPacket& packet) {
    if (!origin_ns_ || !seeks_to_any_packet(info_) || decoding_->format == nullptr) {
        return false;
    }
    const auto from_first_frame = [this](std::int64_t stamp) {
        return av_rescale_q(stamp, decoding_->time_base, AVRational{1, 1'000'000'000}) - *origin_ns_;
    };
    const bool unmarked = (packet.flags & AV_PKT_FLAG_KEY) == 0;
    if (!unmarked && packet.pts != AV_NOPTS_VALUE &&
        from_first_frame(packet.pts) > first_frame_ns() + decoding_->frame_ns / 2) {
        i_pictures_ = IPictures::refused;  // a keyframe flagged besides the first
    }
    if (!seek_check_ns_) {
        return false;
    }
    const std::int64_t stamp = packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts;
    std::optional<std::int64_t> past_ns;  // how far past the frame sought
    if (stamp != AV_NOPTS_VALUE) {
        constexpr std::int64_t decoders_delay = 128;  // frames, at most: the reordering and the decoder's threads
        const std::int64_t at_ns = from_first_frame(stamp);
        if (to_keyframe_ && !search_began_ns_) {
            search_began_ns_ = at_ns;
        }
        // Half a frame past it can still be it: the seek is in whole
        // milliseconds, the frame can be a fraction of one later.
        past_ns = at_ns - due_ns();
        const bool passed = to_keyframe_ ? *past_ns > decoding_->frame_ns / 2 || at_ns > searched_from_ns_
                                         : *past_ns > decoders_delay * decoding_->frame_ns;
        if (passed && seek_further_back()) {
            return true;
        }
    }
    if (!to_keyframe_) {
        return false;
    }
    const AVCodecID codec = decoding_->format->streams[decoding_->stream]->codecpar->codec_id;
    if (unmarked && codec == AV_CODEC_ID_H264 && i_pictures_ != IPictures::refused &&
        h264_i_picture({packet.data, static_cast<std::size_t>(packet.size)})) {
        // Until the I picture itself is out, the decoder leaves out the
        // frames after it: it is decoded from well before the frame sought.
        constexpr std::int64_t frames_before = 32;
        if (i_pictures_ == IPictures::left_out) {
            i_pictures_ = IPictures::seen;
        } else if (i_pictures_ == IPictures::tried && past_ns && *past_ns < -frames_before * decoding_->frame_ns) {
            from_i_picture_ = true;
            to_keyframe_ = false;
            return false;
        }
    }
    to_keyframe_ = unmarked;
    return unmarked;
}

// The time of a counted stream's frame `number` (ns).
std::int64_t FfmpegNativeVideo::Session::counted_time_ns(std::int64_t number) const {
    return video_.comparison_.fps > 0 ? std::llround(static_cast<double>(number) * 1e9 / video_.comparison_.fps)
                                      : number * decoding_->frame_ns;
}

// Takes the frames the decoder has made, as there is room for them, and
// gives those from keep_from_ns_ on. `failure` says why, when the decoder
// failed or a frame could not be given; false when a frame has no usable
// time (fail() then says so).
bool FfmpegNativeVideo::Session::take_frames(QString& failure) {
    while (true) {
        // A frame is taken only when there is room for it: one waiting here
        // would keep a surface the decoder's pool has none for.
        if (!mailbox_.wait_for_room()) {
            return true;  // cancelled, or a seek asked for: the frames still in the decoder are not wanted
        }
        const int result = decoding_->receive(decoding_->frame);
        if (result == AVERROR(EAGAIN)) {
            return true;
        }
        if (result == AVERROR_EOF) {
            if (seek_check_ns_ && seek_further_back()) {
                return true;  // no frame since the seek: read again from there
            }
            at_end_ = true;
            mailbox_.say_ended();
            return true;
        }
        if (result < 0) {
            failure = QStringLiteral("Decoding failed: %1").arg(error_text(result));
            return true;
        }
        const std::optional<std::int64_t> time = frame_time();
        if (!time) {
            mailbox_.fail(QStringLiteral("Video frame has no usable presentation timestamp"));
            return false;
        }
        if (seek_check_ns_) {
            // The first frame after a seek: after the frame sought (or the
            // video's first, where that is later), that frame could not be
            // decoded from where the seek landed.
            if (*time - *origin_ns_ > due_ns() + decoding_->frame_ns / 2 && seek_further_back()) {
                decoding_->unref_frame();
                continue;
            }
            seek_check_ns_.reset();
        }
        if (*time - *origin_ns_ >= keep_from_ns_) {
            const std::int64_t own_ns = *time - *origin_ns_;
            std::int64_t given_ns = own_ns;
            const std::int64_t frame_ns = decoding_->frame_ns;
            const bool held = hold_first_ && video_.lead_ns_ < 0 && own_ns <= -video_.lead_ns_ + frame_ns / 2 &&
                              own_ns > std::max<std::int64_t>(0, keep_from_ns_ + frame_ns);
            if (held) {
                given_ns = std::max<std::int64_t>(0, keep_from_ns_ + frame_ns / 2);  // its first frame, held
            }
            hold_first_ = false;
            // Held, it is given at its own time too: the window seeks to the
            // frame before the one it shows (one kept to step back to), and
            // a test video's first frame, held at that frame, was missing at
            // its own; the next frame was shown there instead.
            if (!give(decoding_->frame, given_ns) || (held && !give(decoding_->frame, own_ns))) {
                failure = QStringLiteral("A decoded picture could not be shown");
            } else {
                last_given_ns_ = own_ns;
            }
        }
        decoding_->unref_frame();
        if (!failure.isEmpty()) {
            return true;
        }
    }
}

// The time of the frame just received, on the stream's timeline (ns):
// counted where the stream has none. The first frame's says where the video
// starts. Nothing when a frame has no time though the first had one.
std::optional<std::int64_t> FfmpegNativeVideo::Session::frame_time() {
    std::optional<std::int64_t> time = always_counted_ ? std::nullopt : picture_time(*decoding_, decoding_->frame);
    if (!time && (!origin_ns_ || counted_)) {
        if (!counted_) {
            counted_ = 0;
        }
        time = counted_time_ns((*counted_)++);
    } else if (!time) {
        return std::nullopt;
    }
    // The lead moves the origin on: a frame's time counts from the lead, and
    // those before it come before 0, never given past the seek made to 0.
    if (!origin_ns_ && counted_) {
        origin_ns_ = video_.lead_ns_;
        mailbox_.set_first_frame(static_cast<int>(video_.lead_ns_ / 1'000'000));
    } else if (!origin_ns_) {
        origin_ns_ = *time + video_.lead_ns_;
        const AVFormatContext* format = decoding_->format;  // none for AV2, whose pictures start at 0
        const std::int64_t file_start = format == nullptr || format->start_time == AV_NOPTS_VALUE
                                            ? 0
                                            : av_rescale(format->start_time, 1'000'000'000, AV_TIME_BASE);
        mailbox_.set_first_frame(static_cast<int>(std::llround(static_cast<double>(*origin_ns_ - file_start) / 1e6)));
    }
    return time;
}

// The GPU's decoder failed (a profile it does not take, a device lost):
// decoding in software goes on from the frame after the last given, or from
// the start. False when it cannot (fail() then says why).
bool FfmpegNativeVideo::Session::decode_on_in_software() {
    std::unique_ptr<Decoding> software =
        open_video(path_, *video_.device_, false, interrupt_, why_, grain_, vvdec_missing_, info_.fps);
    if (!software) {
        if (!mailbox_.cancelled()) {
            mailbox_.fail(why_);
        }
        return false;
    }
    note_film_grain();  // VVdeC is used in software only
    decoding_ = std::move(software);
    reported_ = false;
    if (counted_) {
        // From the start again, counted, keeping the frames after the last given.
        counted_ = 0;
        if (last_given_ns_ >= 0) {
            keep_from_ns_ = last_given_ns_ + counted_time_ns(1) / 2;
        }
    } else if (origin_ns_ && last_given_ns_ >= 0) {
        const std::int64_t next_ns = last_given_ns_ + decoding_->frame_ns / 2;
        seek_from(next_ns);
        check_seek(last_given_ns_ + decoding_->frame_ns);  // the next frame
        keep_from_ns_ = next_ns;
    }
    return true;
}

// Gives `frame`, at `time_ns` from the first frame: its texture held for as
// long as the frame is. False when it cannot be shown.
bool FfmpegNativeVideo::Session::give(const AVFrame* frame, std::int64_t time_ns) {
    auto made = std::make_shared<NativeFrame>();
    made->time_ns = time_ns;
    made->width = frame->width;
    made->height = frame->height;
    const char* space = av_color_space_name(frame->colorspace);
    made->matrix = std::string(yuv_matrix_name(space != nullptr ? space : "", frame->height));
    made->full_range = frame->color_range == AVCOL_RANGE_JPEG;
    made->hdr10 = hdr10_;
#ifdef _WIN32
    constexpr AVPixelFormat gpu_format = AV_PIX_FMT_D3D11;
#else
    constexpr AVPixelFormat gpu_format = AV_PIX_FMT_VIDEOTOOLBOX;
#endif
    if (frame->format == gpu_format) {
#ifdef _WIN32
        // A slice of the decoder's texture array, held with the frame.
        const auto* frames = reinterpret_cast<const AVHWFramesContext*>(frame->hw_frames_ctx->data);
        made->ten_bit = frames->sw_format == AV_PIX_FMT_P010LE;
        made->texture = reinterpret_cast<ID3D11Texture2D*>(frame->data[0]);
        made->subresource = static_cast<unsigned>(reinterpret_cast<std::intptr_t>(frame->data[1]));
#else
        // VideoToolbox's pixel buffer, held with the frame.
        made->picture = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
        const OSType layout = CVPixelBufferGetPixelFormatType(made->picture);
        made->ten_bit = layout == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                        layout == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
#endif
        AVFrame* kept = av_frame_clone(frame);
        if (kept == nullptr) {
            return false;
        }
        made->keep = std::shared_ptr<AVFrame>(kept, [](AVFrame* held) { av_frame_free(&held); });
    } else {
        const AVPixFmtDescriptor* description = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        if (description == nullptr) {
            return false;
        }
        made->ten_bit = description->comp[0].depth > 8;
        if (!upload(frame, *made)) {
            return false;
        }
    }
    if (video_.scale_to_ && !decoding_->downscale_failed) {
        scale_down(frame, *made);
    }
    report(*made);
    mailbox_.deliver(std::move(made));
    return true;
}

// `frame`, decoded in software, uploaded into a texture of its own, NV12 or
// P010, which `made` then holds: converted first when it is not 4:2:0.
// False when it cannot be.
bool FfmpegNativeVideo::Session::upload(const AVFrame* frame, NativeFrame& made) {
    // NV12's and P010's layouts have even sizes; the picture is drawn from its
    // own size.
    const int width = (frame->width + 1) & ~1;
    const int height = (frame->height + 1) & ~1;
    OwnedFrame converted;
    const AVFrame* picture = frame;
    if (!is_420(static_cast<AVPixelFormat>(frame->format))) {
        converted = converted_to_420(decoding_->converter, frame, made.ten_bit);
        if (!converted) {
            return false;
        }
        picture = converted.get();
    }
#ifdef _WIN32
    const DXGI_FORMAT format = made.ten_bit ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12;
    ID3D11Device* gpu = video_.device_->device();
    if (!decoding_->uploads) {
        decoding_->uploads = std::make_shared<UploadTextures>(gpu);
    }
    if (!ensure_texture(gpu, decoding_->staging, static_cast<UINT>(width), static_cast<UINT>(height), format,
                        D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_WRITE)) {
        return false;
    }
    std::shared_ptr<ID3D11Texture2D> texture = decoding_->uploads->take(width, height, format);
    if (!texture) {
        return false;
    }
    {
        const std::lock_guard lock(video_.device_->lock());
        ID3D11DeviceContext* context = video_.device_->context();
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(decoding_->staging.Get(), 0, D3D11_MAP_WRITE, 0, &mapped))) {
            return false;
        }
        auto* luma = static_cast<std::uint8_t*>(mapped.pData);
        // The second plane follows the first, at the same pitch.
        const bool written = write_planes(
            picture, luma, luma + static_cast<std::size_t>(mapped.RowPitch) * static_cast<std::size_t>(height),
            mapped.RowPitch, mapped.RowPitch);
        context->Unmap(decoding_->staging.Get(), 0);
        if (!written) {
            return false;
        }
        context->CopyResource(texture.get(), decoding_->staging.Get());
    }
    made.texture = texture.get();
    made.keep = std::move(texture);
    return true;
#else
    // Into a pixel buffer of its own (an IOSurface, which the GPU reads as
    // it is).
    HeldPixelBuffer buffer = video_.device_->take_buffer(width, height, made.ten_bit);
    if (!buffer || CVPixelBufferLockBaseAddress(buffer.get(), 0) != kCVReturnSuccess) {
        return false;
    }
    const bool written =
        write_planes(picture, static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer.get(), 0)),
                     static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer.get(), 1)),
                     CVPixelBufferGetBytesPerRowOfPlane(buffer.get(), 0),
                     CVPixelBufferGetBytesPerRowOfPlane(buffer.get(), 1));
    CVPixelBufferUnlockBaseAddress(buffer.get(), 0);
    if (!written) {
        return false;
    }
    made.picture = buffer.get();
    made.keep = std::move(buffer);
    return true;
#endif
}

// The source, `made` from `frame`, scaled down to the test video's size
// (cropped first), when it can be; else it is shown at its own size.
void FfmpegNativeVideo::Session::scale_down(const AVFrame* frame, NativeFrame& made) {
#ifndef _WIN32
    // On the GPU, by the device's scaler (native_device_mac.mm).
    const std::optional<CropBox>& crop = video_.comparison_.source_crop;
    const std::array<int, 4> area = crop ? std::array<int, 4>{crop->x, crop->y, crop->w, crop->h}
                                         : std::array<int, 4>{0, 0, frame->width, frame->height};
    if (HeldPixelBuffer scaled = video_.device_->scale(made.picture, area, *video_.scale_to_)) {
        made.picture = scaled.get();
        made.width = video_.scale_to_->first;
        made.height = video_.scale_to_->second;
        made.prepared = true;
        made.keep = std::move(scaled);
    } else {
        decoding_->downscale_failed = true;
    }
#else
    const std::lock_guard lock(video_.device_->lock());
    try {
        D3D11_TEXTURE2D_DESC description{};
        made.texture->GetDesc(&description);
        const std::optional<CropBox>& crop = video_.comparison_.source_crop;
        const RECT area = crop ? RECT{crop->x, crop->y, crop->x + crop->w, crop->y + crop->h}
                               : RECT{0, 0, frame->width, frame->height};
        // The picture, rounded up to NV12's and P010's even sizes: the
        // column or row that adds is decoded, or, uploaded, the edge
        // repeated (fill_odd_edges).
        const Size picture{std::min(static_cast<int>(description.Width), (frame->width + 1) & ~1),
                           std::min(static_cast<int>(description.Height), (frame->height + 1) & ~1)};
        if (decoding_->downscaler && !decoding_->downscaler->fits(picture, area, description.Format)) {
            decoding_->downscaler.reset();  // the stream changed its size or depth
        }
        if (!decoding_->downscaler) {
            decoding_->downscaler =
                std::make_unique<Downscaler>(video_.device_->device(), video_.device_->context(), picture, area,
                                             *video_.scale_to_, description.Format);
        }
        if (std::shared_ptr<ID3D11Texture2D> scaled = decoding_->downscaler->scale(made.texture, made.subresource)) {
            made.texture = scaled.get();
            made.subresource = 0;
            made.width = video_.scale_to_->first;
            made.height = video_.scale_to_->second;
            made.prepared = true;
            made.keep = std::move(scaled);
        } else {
            decoding_->downscale_failed = true;  // shown at its own size from now on, not tried each frame
        }
    } catch (const std::exception&) {
        decoding_->downscale_failed = true;
    }
#endif
}

// How frames like `made` are decoded, given with the first frame of each way
// of decoding.
void FfmpegNativeVideo::Session::report(const NativeFrame& made) {
    if (reported_) {
        return;
    }
    reported_ = true;
#ifdef _WIN32
    const QString memory = QStringLiteral("D3D11Memory");
    const QString gpu_decoder = QStringLiteral("d3d11va");
#else
    const QString memory = QStringLiteral("IOSurface");
    const QString gpu_decoder = QStringLiteral("videotoolbox");
#endif
    mailbox_.say_decoding({.width = made.width,
                           .height = made.height,
                           .ten_bit = made.ten_bit,
                           .memory = memory,
                           .gpu = decoding_->hardware ? std::optional(gpu_decoder) : std::nullopt,
                           .decoder = QString::fromStdString(decoding_->codec_name),
                           .grain = grain_shown_,
                           .shading = video_.shaded_});
}

void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample) {
    if (width <= 0 || height <= 0) {
        return;
    }
    if (width % 2 != 0) {
        const std::size_t last = sample * static_cast<std::size_t>(width - 1);
        for (int row = 0; row < height; ++row) {
            std::uint8_t* line = luma + pitch * static_cast<std::size_t>(row);
            std::memcpy(line + last + sample, line + last, sample);
        }
    }
    if (height % 2 != 0) {
        // After the column: the row's copy has it too.
        std::memcpy(luma + pitch * static_cast<std::size_t>(height), luma + pitch * static_cast<std::size_t>(height - 1),
                    sample * static_cast<std::size_t>((width + 1) & ~1));
    }
}

}  // namespace vml::app

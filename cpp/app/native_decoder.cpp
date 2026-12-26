#include "vml/pixel_layout.h"
#include "native_decoder.h"

#ifdef _WIN32
#include <d3d11.h>
#include <wrl/client.h>
#include "native_d3d11_scaler.h"
#else
#include <CoreVideo/CoreVideo.h>
#endif

#include <QStringList>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "container_keyframes.h"
#include "ffmpeg_api.h"
#include "grain_decoding.h"
#include "native_dav1d.h"
#include "native_device.h"
#include "native_probe.h"
#include "seek_skipping.h"
#include "yuv_upload.h"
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

// Maximum frames of one video held outside its decoder (decoder ready + pool
// kept + presenter waiting + 1 currently being drawn).
constexpr int held_frames = static_cast<int>(decoder_ready_frames + pool_kept_frames + presenter_waiting_frames + 1);

// Threshold for forward-decoding a raw/counted stream instead of seeking to a
// keyframe (decoding <=5 s forward avoids scanning ahead for headers).
constexpr std::int64_t counted_decode_on_ns = 5'000'000'000;

// Returns true if `codec` supports hardware decoding via `device` outputting `pictures`.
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

bool supported_prores(AVPixelFormat format) {
    // Playback checks the decoded layout. Stream and device eligibility are checked separately.
    const char* pixel = av_get_pix_fmt_name(format);
    const auto* layout = pixel ? planar_layout(pixel) : nullptr;
    return layout && layout->prores_surface();
}

#ifdef _WIN32
bool ready_prores(const AVFrame*) { return false; }

// Compute HEVC MaxDpbSize from level and coded picture size (H.265 Annex A.4.2),
// defaulting to the standard maximum (16) if level is unknown or exceeded.
int hevc_buffered_pictures(const AVCodecContext& context) {
    // MaxLumaPs (Table A.8) keyed by general_level_idc (30 * level).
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

// Tight surface count (DPB + 1 active decode surface) for HEVC and AV1;
// returns nullopt for other codecs so FFmpeg uses its own conservative pool.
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

// Pre-allocate a D3D11 surface pool of `surfaces` frames on `context`.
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

// FFmpeg get_format callback: select D3D11VA (sizing the surface pool tightly
// for HEVC/AV1), or return AV_PIX_FMT_NONE to trigger software fallback.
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

bool decodes_on_gpu(const AVCodec* codec) { return decodes_with(codec, AV_HWDEVICE_TYPE_D3D11VA, AV_PIX_FMT_D3D11); }
#else
bool ready_prores(const AVFrame* frame) {
    if (frame->format != AV_PIX_FMT_VIDEOTOOLBOX || !frame->data[3]) {
        return false;
    }
    const auto picture = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
    return NativeDevice::picture_depth(picture) > 8;
}

// FFmpeg get_format callback on macOS: select VideoToolbox for supported YUV
// formats the Metal presenter supports, or return AV_PIX_FMT_NONE for software fallback.
AVPixelFormat videotoolbox_format(AVCodecContext* context, const AVPixelFormat* formats) {
    const AVPixelFormat software = context->sw_pix_fmt;
    const bool drawn = software == AV_PIX_FMT_YUV420P || software == AV_PIX_FMT_YUVJ420P ||
                       software == AV_PIX_FMT_YUV420P10LE || software == AV_PIX_FMT_NV12 ||
                       software == AV_PIX_FMT_P010LE ||
                       (context->codec_id == AV_CODEC_ID_PRORES && supported_prores(software));
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_VIDEOTOOLBOX && drawn) {
            return *format;
        }
    }
    return AV_PIX_FMT_NONE;
}

bool decodes_on_gpu(const AVCodec* codec) {
    return decodes_with(codec, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, AV_PIX_FMT_VIDEOTOOLBOX);
}
#endif

}  // namespace

namespace {

// Allocate and configure an unopened AVCodecContext for `stream` (hardware if `gpu != nullptr`).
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
        made->thread_count = 0;  // Auto thread count.
    }
    return made;
}

}  // namespace

// Active demuxer, decoder, and upload/scaling resources for one opened video.
struct FfmpegNativeVideo::Decoding {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    // Software AV1 (dav1d) or AV2 (splot) decoder, used in place of `codec`.
    std::unique_ptr<SoftwareVideo> software;
    // Built-in AV2 reader and closed-loop keyframe list (FFmpeg cannot demux AV2).
    std::optional<av2::Reader> av2_reader;
    std::shared_ptr<const std::vector<av2::TemporalUnit>> av2_keyframes;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwsContext* converter = nullptr;
    int stream = -1;
    AVRational time_base{};
    bool from_header = false;
    std::int64_t frame_ns = 0;  // Nominal frame duration in nanoseconds.
    bool hardware = false;
    bool start_prores_hardware = false;
    struct FreeCodec {
        void operator()(AVCodecContext* value) const { avcodec_free_context(&value); }
    };
    using Codec = std::unique_ptr<AVCodecContext, FreeCodec>;
    std::future<Codec> warming;

    // Prime a private decoder with one independent picture. Keep delivering
    // software frames until the hardware session actually produces output.
    void warm_prores(AVBufferRef* device) {
        start_prores_hardware = false;
        Codec next(make_decoder(codec->codec, *format->streams[stream], device, 0));
        if (!next || !next->hw_device_ctx) {
            return;
        }
        const auto release = [](AVPacket* value) { av_packet_free(&value); };
        std::unique_ptr<AVPacket, decltype(release)> sample(av_packet_clone(packet), release);
        if (!sample) {
            return;
        }
        try {
            warming = std::async(std::launch::async,
                [next = std::move(next), sample = std::move(sample)]() mutable -> Codec {
                    AVFrame* picture = av_frame_alloc();
                    const bool ready = picture && avcodec_open2(next.get(), next->codec, nullptr) >= 0 &&
                                       avcodec_send_packet(next.get(), sample.get()) >= 0 &&
                                       avcodec_receive_frame(next.get(), picture) >= 0 &&
                                       ready_prores(picture);
                    av_frame_free(&picture);
                    if (!ready) {
                        return {};
                    }
                    avcodec_flush_buffers(next.get());
                    return std::move(next);
                });
        } catch (const std::system_error&) {
            // No spare thread. Continue with the working software decoder.
        }
    }
    std::string codec_name;
    // Where FFmpeg decodes: which pictures before a seek's target it may leave out.
    std::optional<SeekSkipping> skipping;
#ifdef _WIN32
    ComPtr<ID3D11Texture2D> staging;
    std::shared_ptr<UploadTextures> uploads;
    std::unique_ptr<Downscaler> downscaler;
#endif
    bool downscale_failed = false;  // Disables further downscale attempts; show at native size.
    bool draining = false;          // True once EOF has been sent to the decoder.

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

    // Read the next packet from FFmpeg or the built-in AV2 reader.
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
    // `discard`: what the decoder need not decode of the packet.
    int send(const AVPacket* given, AVDiscard discard = AVDISCARD_DEFAULT) {
        if (software) {
            return software->send(given);
        }
        if (given != nullptr && std::exchange(flushed_, false)) {
            start_after_flush(*given);
        } else if (given != nullptr && shown_before_start(*given)) {
            return 0;
        }
        codec->skip_frame = discard;
        return avcodec_send_packet(codec, given);
    }
    int receive(AVFrame* into) { return software ? software->receive(into) : avcodec_receive_frame(codec, into); }
    // Flush decoder state after a seek.
    void flush() {
        if (software) {
            software->flush();
            return;
        }
        avcodec_flush_buffers(codec);
        flushed_ = true;
        if (skipping) {
            skipping->flushed();
        }
        // Drain any stale buffered frames left in FFmpeg 9.0.2's HEVC output_fifo after flush.
        while (avcodec_receive_frame(codec, frame) >= 0) {
            av_frame_unref(frame);
        }
    }
    void unref_frame() {
        av_frame_unref(frame);
        if (software) {
            software->release();
        }
    }

private:
    // True on VideoToolbox H.264 where flush() doesn't clear reference frames,
    // so seeking to a non-IDR open-GOP keyframe can reference pre-seek pictures.
    bool references_outlive_flush() const {
        return NativeDevice::keeps_references && hardware && codec->codec_id == AV_CODEC_ID_H264;
    }
    // Recreate the decoder if the first post-seek packet is a non-IDR H.264
    // keyframe on a backend that retains references across flush.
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
    // Skip leading B-frames displayed before a non-IDR seek point (their
    // references precede the seek and cause VideoToolbox decode errors).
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
    // Replace `codec` with a freshly opened decoder using the same parameters.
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
    // Capture updated extradata (or in-band Annex B SPS/PPS) so renew_decoder()
    // starts with the right parameter sets after a seek in concatenated/TS streams.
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
    // H.264 NALU length prefix size from avcC extradata (0 = Annex B start codes).
    int length_bytes() const {
        const AVCodecParameters& now = *format->streams[stream]->codecpar;
        if (now.extradata == nullptr || now.extradata_size <= 0) {
            return 0;
        }
        return nal_length_size("h264", {now.extradata, static_cast<std::size_t>(now.extradata_size)});
    }

    bool flushed_ = false;
    // Keyframe PTS/DTS used to filter leading pictures after renew_decoder().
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
    // Downscale the source on the GPU when comparing at the test video's smaller size.
    if (side_ == FrameSide::source) {
        scale_to_ = source_scaled_size(comparison_);
    }
    // Convert lead offset to nanoseconds so this video's timestamps align with the reference.
    const long long lead = side_lead(comparison_, side_);
    if (lead != 0 && comparison_.fps > 0) {
        lead_ns_ = std::llround(static_cast<double>(lead) * 1e9 / comparison_.fps);
    }
    // Decode from frame 0 to establish origin_ns_, then seek to initial position (or lead).
    if (position_ms > 0 || lead_ns_ != 0) {
        mailbox_.seek(position_ms);
    }
}

FfmpegNativeVideo::~FfmpegNativeVideo() {
    cancel();
    wait();
}

namespace {

// Open an AV2 stream using the built-in reader and software splot decoder.
std::unique_ptr<FfmpegNativeVideo::Decoding> open_av2(const std::filesystem::path& path, bool hardware,
                                                       const VideoInfo& info, QString& error,
                                                       const GrainDecoding& grain) {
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
        decoding->software = std::make_unique<SplotVideo>(grain.apply_grain, info.color_space, info.color_range);
        decoding->av2_keyframes = av2::closed_keyframes(path);
        decoding->av2_reader.emplace(path);
    } catch (const std::exception& problem) {
        error = QStringLiteral("AV2 cannot be decoded: %1").arg(QString::fromUtf8(problem.what()));
        return nullptr;
    }
    const Rational rate = limit_denominator(info.fps > 0 ? info.fps : 25.0);
    decoding->stream = 0;
    decoding->time_base = AVRational{static_cast<int>(rate.denominator), static_cast<int>(rate.numerator)};
    decoding->frame_ns = av_rescale(1'000'000'000, rate.denominator, rate.numerator);
    decoding->codec_name = "splot";
    return decoding;
}

// Open the video for hardware (D3D11VA/VideoToolbox) or software (FFmpeg/dav1d/splot/VVdeC)
// decoding, matching the film-grain handling used for scoring. Sets `error` on failure.
std::unique_ptr<FfmpegNativeVideo::Decoding> open_video(const VideoInfo& info, NativeDevice& device,
                                                         bool hardware, const AVIOInterruptCB& interrupt,
                                                         QString& error, const GrainDecoding& grain,
                                                         bool& vvdec_missing) {
    const auto& path = info.path;
    if (av2::container_of(path)) {
        return open_av2(path, hardware, info, error, grain);  // FFmpeg lacks an AV2 demuxer.
    }
    auto decoding = std::make_unique<FfmpegNativeVideo::Decoding>();
    // A software retry always runs the full probe, including after a hardware failure.
    const MediaOpening opening = open_media(decoding->format, path, interrupt, hardware ? &info : nullptr);
    decoding->from_header = opening.step == MediaOpening::Step::from_header;
    if (!opening) {
        using Step = MediaOpening::Step;
        error = opening.step == Step::out_of_memory ? QStringLiteral("Out of memory")
                : opening.step == Step::not_opened
                    ? QStringLiteral("Could not open the video: %1").arg(av_error_text(opening.error))
                    : QStringLiteral("Could not read the video: %1").arg(av_error_text(opening.error));
        return nullptr;
    }
    const AVCodec* codec = nullptr;
    decoding->stream = av_find_best_stream(decoding->format, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (decoding->stream < 0 || codec == nullptr) {
        error = QStringLiteral("The bundled FFmpeg cannot decode this video");
        return nullptr;
    }
    // Demux only the video stream; audio is handled separately.
    read_only(*decoding->format, decoding->stream);
    const AVStream* stream = decoding->format->streams[decoding->stream];
    if (codec->id == AV_CODEC_ID_DNXHD &&
        (info.marked_interlaced() || (stream->codecpar->field_order != AV_FIELD_UNKNOWN &&
                                     stream->codecpar->field_order != AV_FIELD_PROGRESSIVE))) {
        error = QStringLiteral("Interlaced DNxHD needs external FFmpeg");
        return nullptr;
    }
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
        // FFmpeg's built-in AV1 decoder is hardware-only; use dav1d in software.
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
            // Configure VVdeC parse delay for full-CPU software decoding.
            av_dict_set_int(&options, "parse_delay", video_compare_parse_delay(std::thread::hardware_concurrency()), 0);
        } else if (grain.only_decoder_adds) {
            vvdec_missing = true;  // Fall back to FFmpeg's VVC decoder without H.274 grain.
            export_grain = true;
        }
    }
    // ProRes pictures are independent. Show one immediately without waiting
    // for VideoToolbox to create its first decompression session.
    if constexpr (NativeDevice::warm_prores) {
        if (hardware && codec->id == AV_CODEC_ID_PRORES) {
            decoding->start_prores_hardware = true;
            hardware = false;
        }
    }
    decoding->codec = make_decoder(codec, *stream, hardware ? device.hardware() : nullptr,
                                   export_grain ? AV_CODEC_EXPORT_DATA_FILM_GRAIN : 0);
    if (decoding->codec == nullptr) {
        av_dict_free(&options);
        error = QStringLiteral("Out of memory");
        return nullptr;
    }
    if (decoding->start_prores_hardware) {
        decoding->codec->thread_type = FF_THREAD_SLICE;  // No pending frame at the handoff.
    }
    const int result = avcodec_open2(decoding->codec, codec, &options);
    av_dict_free(&options);
    if (result < 0) {
        error = QStringLiteral("Could not start the decoder: %1").arg(av_error_text(result));
        return nullptr;
    }
    decoding->hardware = hardware;
    decoding->skipping.emplace(*stream->codecpar);
    return decoding;
}

QString seek_failed() { return QStringLiteral("FFmpeg could not seek to that frame."); }

// Return frame timestamp in nanoseconds on the stream timeline, or nullopt.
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

}  // namespace

// Worker-thread decode session: manages demuxing, seeking, timestamp/counted
// timelines, GPU-to-software fallback, upload, and downscaling.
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

    // Run the decode loop until cancelled or an unrecoverable error occurs.
    void run();

private:
    bool open();
    void note_film_grain();
    bool make_seek();
    bool can_decode_forward(std::int64_t target_ns) const;
    bool seek_from(std::int64_t time_ns);
    bool start_from(std::int64_t target_ns);
    AVDiscard discard_before_target(const AVPacket& packet);
    void check_seek(std::int64_t target_ns);
    bool seek_further_back();
    bool leave_out(const AVPacket& packet);
    // Latest acceptable first-frame timestamp after a seek.
    std::int64_t due_ns() const { return std::max(*seek_check_ns_, first_frame_ns()); }
    // Timestamp of the video's first frame on the lead-adjusted timeline.
    std::int64_t first_frame_ns() const { return -video_.lead_ns_; }
    std::int64_t counted_time_ns(std::int64_t number) const;
    // A time stamp of the stream on the lead-adjusted timeline, once `origin_ns_` is known.
    std::int64_t since_first_frame_ns(std::int64_t stamp) const {
        return av_rescale_q(stamp, decoding_->time_base, AVRational{1, 1'000'000'000}) - *origin_ns_;
    }
    long long presentation_frame(std::int64_t ns) const {
        return playback_frame_at_ns(ns, video_.comparison_.fps);
    }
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
    // Interrupt callback so slow I/O aborts promptly on cancel.
    const AVIOInterruptCB interrupt_;
    QString why_;
    std::unique_ptr<Decoding> decoding_;
    const bool hdr10_;
    const VideoInfo info_;
    const GrainDecoding grain_;
    bool vvdec_missing_ = false;

    // Stream-timeline timestamp of frame 0 (adjusted by lead_ns_).
    std::optional<std::int64_t> origin_ns_;
    // Drop decoded frames earlier than this lead-adjusted timestamp.
    std::int64_t keep_from_ns_ = std::numeric_limits<std::int64_t>::min();
    // Match NativePool's rounding until the requested frame is delivered.
    std::optional<std::int64_t> requested_ns_;
    // For delayed test videos (lead_ns_ < 0), emit the first post-seek frame
    // at the sought time as well so the timeline isn't blank before it starts.
    bool hold_first_ = true;
    std::int64_t last_given_ns_ = -1;
    // Unlike last_given_ns_, this includes discarded preroll and never holds a requested position.
    std::optional<std::int64_t> last_decoded_ns_;
    bool at_end_ = false;
    // Target timestamp being verified after a seek, and the timestamp we sought from.
    std::optional<std::int64_t> seek_check_ns_;
    std::int64_t seek_from_ns_ = 0;
    // Keyframe search bounds on unindexed containers (e.g. MPEG-TS) to avoid re-scanning.
    std::optional<std::int64_t> search_began_ns_;
    std::int64_t searched_from_ns_ = std::numeric_limits<std::int64_t>::max();
    // Skip non-keyframe packets after a seek that can land mid-GOP (e.g. MPEG-TS).
    bool to_keyframe_ = false;
    // Fallback state for broadcast H.264 streams whose open-GOP I-pictures aren't
    // flagged as keyframes; disabled if any flagged non-initial keyframe is seen.
    enum class IPictures { left_out, seen, tried, refused } i_pictures_ = IPictures::left_out;
    bool from_i_picture_ = false;
    // Frame counter for raw streams without timestamps (or `always_counted_` files).
    std::optional<std::int64_t> counted_;
    // True for containerized files with repeated packet timestamps; count frames instead.
    bool always_counted_ = false;
    std::shared_ptr<RawKeyframes> raw_map_;
    bool raw_map_checked_ = false;
    std::shared_ptr<ContainerKeyframes> container_map_;
    bool container_map_checked_ = false;

    playback::NativeDecoding::Grain grain_shown_ = playback::NativeDecoding::Grain::none;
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
        const bool resume = make_seek();
        if (at_end_) {
            // At EOF: idle until a new seek or cancel arrives.
            mailbox_.wait_for_seek();
            continue;
        }
        if (!mailbox_.wait_for_room()) {
            continue;
        }
        int result = 0;
        // A seek can interrupt take_frames with output still pending. Drain it
        // before sending another packet so EAGAIN cannot lose that packet.
        if (!resume && !decoding_->draining) {
            result = decoding_->read(decoding_->packet);
            if (result == AVERROR_EOF) {
                decoding_->draining = true;
                result = decoding_->send(nullptr);
            } else if (result < 0) {
                if (!mailbox_.cancelled()) {
                    mailbox_.fail(QStringLiteral("Could not read the video: %1").arg(av_error_text(result)));
                }
                return;
            } else if (decoding_->packet->stream_index != decoding_->stream) {
                av_packet_unref(decoding_->packet);
                continue;
            } else if (leave_out(*decoding_->packet)) {
                av_packet_unref(decoding_->packet);
                continue;
            } else {
                if (decoding_->start_prores_hardware && reported_) {
                    decoding_->warm_prores(video_.device_->hardware());
                }
                auto& warming = decoding_->warming;
                if (warming.valid() && warming.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                    if (auto next = warming.get()) {
                        avcodec_free_context(&decoding_->codec);
                        decoding_->codec = next.release();
                        decoding_->hardware = true;
                        reported_ = false;
                    }
                }
                result = decoding_->send(decoding_->packet, discard_before_target(*decoding_->packet));
                av_packet_unref(decoding_->packet);
            }
        }
        QString failure;
        if (result < 0 && result != AVERROR(EAGAIN) && result != AVERROR_EOF) {
            failure = QStringLiteral("Decoding failed: %1").arg(av_error_text(result));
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

// Open the video with hardware decoding if eligible, falling back to software.
bool FfmpegNativeVideo::Session::open() {
    // Skip hardware decode if film-grain handling or monochrome H.264 requires software.
#ifdef _WIN32
    const bool grain_on_gpu = !grain_needs_software_decoding(info_, "d3d11va");
#else
    const bool grain_on_gpu = !grain_needs_software_decoding(info_, "videotoolbox");
#endif
    if (grain_on_gpu && !info_.monochrome_h264) {
        decoding_ = open_video(info_, *video_.device_, true, interrupt_, why_, grain_, vvdec_missing_);
    }
    if (!decoding_) {
        decoding_ = open_video(info_, *video_.device_, false, interrupt_, why_, grain_, vvdec_missing_);
    }
    if (!decoding_ && !mailbox_.cancelled()) {
        mailbox_.fail(why_);
    }
    note_film_grain();
    return decoding_ != nullptr;
}

// Record how film grain is being handled for status reporting.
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

// If the index would send us back over pictures we already decoded, keep
// the reference frames and continue from here. Bound the work for sparse
// indexes. MOV can index by DTS, so use the entry only to estimate cost.
bool FfmpegNativeVideo::Session::can_decode_forward(std::int64_t target_ns) const {
    constexpr std::int64_t max_forward_ns = 2'000'000'000;
    if (!last_decoded_ns_ || !origin_ns_ || at_end_ || decoding_->draining || seek_check_ns_ ||
        presentation_frame(target_ns) <= presentation_frame(*last_decoded_ns_) ||
        target_ns - *last_decoded_ns_ > max_forward_ns) {
        return false;
    }
    // Pictures left out on the way to an earlier target are not there to be shown.
    if (const std::optional<std::int64_t> skipped = decoding_->skipping ? decoding_->skipping->skipped_to() : std::nullopt;
        skipped && presentation_frame(target_ns) <= presentation_frame(since_first_frame_ns(*skipped))) {
        return false;
    }
    // Without an index, limit forward work to a short hop.
    const bool nearby = target_ns - *last_decoded_ns_ <= counted_time_ns(12);
    if (!decoding_->format) {
        return nearby;
    }
    const auto stamp = [this](std::int64_t time_ns) {
        return av_rescale_q(*origin_ns_ + time_ns, AVRational{1, 1'000'000'000}, decoding_->time_base);
    };
    AVStream* stream = decoding_->format->streams[decoding_->stream];
    const AVIndexEntry* key = avformat_index_get_entry_from_timestamp(stream, stamp(target_ns), AVSEEK_FLAG_BACKWARD);
    return key ? key->timestamp <= stamp(*last_decoded_ns_) : nearby;
}

// True if the current decoder should resume receiving pictures without a flush.
bool FfmpegNativeVideo::Session::make_seek() {
    const std::optional<DecoderMailbox::Seek> seek = mailbox_.take_seek();
    if (!seek) {
        return false;
    }
    const auto target = playback_frame_at_ms(seek->position_ms, video_.comparison_.fps);
    const std::int64_t target_ns = counted_time_ns(target);
    bool sought = true;
    bool resume = !counted_ && can_decode_forward(target_ns);
    if (resume) {
        seek_from_ns_ = target_ns;
        check_seek(target_ns);
    } else if (!counted_) {
        sought = start_from(target_ns);
    } else {
        // Counted stream: jump via keyframe index for backward or far-forward
        // seeks; decode forward directly for short forward hops (<= counted_decode_on_ns).
        const std::int64_t stream_ns = target_ns + origin_ns_.value_or(0);
        const bool behind = counted_number(stream_ns) < *counted_;
        const bool far_ahead = stream_ns - counted_time_ns(*counted_) > counted_decode_on_ns;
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
            return false;  // Interrupted by cancel or a newer seek.
        }
        // Fall back to reopening from frame 0 if a keyframe seek failed.
        bool from_start = behind;
        if (placed && (behind || placed->first_output > *counted_)) {
            from_start = !start_at_packet(*placed);
        }
        if (start && (behind || start->first_output > *counted_)) {
            sought = start_at(*start);
        } else if (placed && !from_start) {
            // Already positioned at the target keyframe.
        } else if (from_start) {
            std::unique_ptr<Decoding> again = open_video(info_, *video_.device_, decoding_->hardware, interrupt_, why_,
                                                         grain_, vvdec_missing_);
            sought = again != nullptr;
            if (again) {
                decoding_ = std::move(again);
                counted_ = 0;
                at_end_ = false;
            }
        } else {
            resume = true;  // Counted stream continuing from the same decoder.
        }
    }
    requested_ns_ = target_ns;
    const std::int64_t frame_ns = counted_ ? counted_time_ns(1) : decoding_->frame_ns;
    keep_from_ns_ = target_ns - frame_ns / 2;
    hold_first_ = true;
    // Set last_given_ns_ so a mid-seek GPU failure resumes in software from `target_ns`.
    last_given_ns_ = target_ns - frame_ns;
    if (!sought) {
        mailbox_.fail(seek_failed());
    }
    mailbox_.seek_made(*seek);
    if (at_end_) {
        mailbox_.say_ended();  // Sought past the end of an already-exhausted counted stream.
    }
    return resume;
}

// Return the shared keyframe map for raw VVC/HEVC streams, or nullptr.
RawKeyframes* FfmpegNativeVideo::Session::raw_map() {
    if (!raw_map_checked_) {
        raw_map_checked_ = true;
        const AVFormatContext* format = decoding_->format;
        const std::string_view demuxer = format != nullptr ? format->iformat->name : "";
        if (demuxer == "vvc") {
            raw_map_ = shared_keyframes<RawKeyframes>(path_, RawCodec::vvc);
        } else if (demuxer == "hevc") {
            raw_map_ = shared_keyframes<RawKeyframes>(path_, RawCodec::hevc);
        }
    }
    return raw_map_.get();
}

// Convert timestamp (ns) to frame index on a counted stream.
std::int64_t FfmpegNativeVideo::Session::counted_number(std::int64_t time_ns) const {
    const double frame_ns = static_cast<double>(counted_time_ns(1'000'000)) / 1e6;
    return std::max<std::int64_t>(0, std::llround(static_cast<double>(time_ns) / frame_ns));
}

// Byte-seek a raw stream to `start` and reset frame counter to `start.first_output`.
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

// Return the shared container keyframe map for repeated-PTS HEVC/VVC/H.264 files, or nullptr.
ContainerKeyframes* FfmpegNativeVideo::Session::container_map() {
    if (!container_map_checked_) {
        container_map_checked_ = true;
        const AVFormatContext* format = decoding_->format;
        if (always_counted_ && format != nullptr) {
            const AVCodecID codec = format->streams[decoding_->stream]->codecpar->codec_id;
            if (codec == AV_CODEC_ID_HEVC) {
                container_map_ = shared_keyframes<ContainerKeyframes>(path_, CountedCodec::hevc);
            } else if (codec == AV_CODEC_ID_VVC) {
                container_map_ = shared_keyframes<ContainerKeyframes>(path_, CountedCodec::vvc);
            } else if (codec == AV_CODEC_ID_H264) {
                container_map_ = shared_keyframes<ContainerKeyframes>(path_, CountedCodec::h264);
            }
        }
    }
    return container_map_.get();
}

// Seek a repeated-PTS container to `start` and verify the first packet is an
// indexed keyframe at or before `start.first_output`.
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

// Seek backward to a keyframe at or before `time_ns` (relative to origin_ns_).
bool FfmpegNativeVideo::Session::seek_from(std::int64_t time_ns) {
    last_decoded_ns_.reset();
    seek_from_ns_ = time_ns;
    to_keyframe_ = seeks_to_any_packet(info_);
    const std::int64_t stamp = av_rescale_q(*origin_ns_ + time_ns, AVRational{1, 1'000'000'000}, decoding_->time_base);
    if (decoding_->av2_reader) {
        // AV2 time_base is 1 frame, so `stamp` is the frame index.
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

// Seek to a keyframe at or before `target_ns` and empty the decoder for what follows.
bool FfmpegNativeVideo::Session::start_from(std::int64_t target_ns) {
    const bool sought = seek_from(target_ns);
    check_seek(target_ns);
    decoding_->flush();
    decoding_->draining = false;
    at_end_ = false;
    return sought;
}

// What the decoder may leave out of `packet`: on the way to a picture asked for, those before it that nothing refers to.
AVDiscard FfmpegNativeVideo::Session::discard_before_target(const AVPacket& packet) {
    if (!decoding_->skipping || !requested_ns_ || !origin_ns_ || counted_) {
        return AVDISCARD_DEFAULT;
    }
    const long long before = packet.pts == AV_NOPTS_VALUE
                                 ? 0
                                 : presentation_frame(*requested_ns_) - presentation_frame(since_first_frame_ns(packet.pts));
    return decoding_->skipping->discard_for(packet, before);
}

// Begin verifying that the post-seek decode reaches `target_ns`.
void FfmpegNativeVideo::Session::check_seek(std::int64_t target_ns) {
    seek_check_ns_ = target_ns;
    search_began_ns_.reset();
    searched_from_ns_ = std::numeric_limits<std::int64_t>::max();
    from_i_picture_ = false;
}

// Retry a seek exponentially further back (1 s, 2 s, 4 s, ... down to file start)
// when the first decoded frame overshoots `seek_check_ns_` or hits EOF (e.g.
// open-GOP MP4/MOV DTS-based seeks or unindexed MPEG-TS landing past the keyframe).
bool FfmpegNativeVideo::Session::seek_further_back() {
    // MPEG-TS seeks by DTS (which can precede frame 0's PTS), so allow seeking
    // before frame 0 there; other containers reject earlier timestamps.
    constexpr std::int64_t before_first_ns = 60'000'000'000;
    const std::int64_t file_start_ns = first_frame_ns() - (seeks_to_any_packet(info_) ? before_first_ns : 0);
    if (seek_from_ns_ <= file_start_ns) {
        return false;
    }
    std::int64_t back_ns = std::max<std::int64_t>(1'000'000'000, 2 * (*seek_check_ns_ - seek_from_ns_));
    searched_from_ns_ = std::min(searched_from_ns_, search_began_ns_.value_or(searched_from_ns_));
    search_began_ns_.reset();
    // Only try unflagged H.264 I-pictures once backoff exceeds typical GOP spacing.
    constexpr std::int64_t keyframes_apart_ns = 32'000'000'000;
    if (back_ns > keyframes_apart_ns && i_pictures_ == IPictures::seen) {
        i_pictures_ = IPictures::tried;
        back_ns = 1'000'000'000;
        searched_from_ns_ = std::numeric_limits<std::int64_t>::max();
    } else if (back_ns > keyframes_apart_ns && from_i_picture_) {
        i_pictures_ = IPictures::refused;  // Decoder produced no output from unflagged I-pictures.
    }
    const std::int64_t earlier_ns = *seek_check_ns_ - back_ns;
    const bool from_start = earlier_ns <= first_frame_ns();
    if (!seek_from(from_start ? file_start_ns : earlier_ns)) {
        return false;
    }
    if (from_start) {
        to_keyframe_ = false;  // Decode from stream start without skipping packets.
    }
    decoding_->flush();
    decoding_->draining = false;
    at_end_ = false;
    return true;
}

// Filter out pre-keyframe packets on unindexed containers (e.g. MPEG-TS), and
// trigger seek_further_back() immediately once packets pass the target or prior scan point.
bool FfmpegNativeVideo::Session::leave_out(const AVPacket& packet) {
    if (!origin_ns_ || !seeks_to_any_packet(info_) || decoding_->format == nullptr) {
        return false;
    }
    const bool unmarked = (packet.flags & AV_PKT_FLAG_KEY) == 0;
    if (!unmarked && packet.pts != AV_NOPTS_VALUE &&
        since_first_frame_ns(packet.pts) > first_frame_ns() + decoding_->frame_ns / 2) {
        i_pictures_ = IPictures::refused;  // Stream uses flagged keyframes; don't rely on unflagged I-pictures.
    }
    if (!seek_check_ns_) {
        return false;
    }
    const std::int64_t stamp = packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts;
    std::optional<std::int64_t> past_ns;
    if (stamp != AV_NOPTS_VALUE) {
        constexpr std::int64_t decoders_delay = 128;  // Max reordering + thread pipeline delay in frames.
        const std::int64_t at_ns = since_first_frame_ns(stamp);
        if (to_keyframe_ && !search_began_ns_) {
            search_began_ns_ = at_ns;
        }
        // Allow half-frame tolerance for millisecond-quantized seek targets.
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
        // Start from an unflagged I-picture only if well before the target frame.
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

// Convert frame index `number` to timestamp (ns) on a counted stream.
std::int64_t FfmpegNativeVideo::Session::counted_time_ns(std::int64_t number) const {
    return video_.comparison_.fps > 0 ? std::llround(static_cast<double>(number) * 1e9 / video_.comparison_.fps)
                                      : number * decoding_->frame_ns;
}

// Drain ready frames from the decoder and deliver those >= keep_from_ns_.
// Sets `failure` on decode/upload errors; returns false on missing timestamps.
bool FfmpegNativeVideo::Session::take_frames(QString& failure) {
    while (true) {
        // Wait for mailbox room before pulling so we don't starve the GPU surface pool.
        if (!mailbox_.wait_for_room()) {
            return true;  // Cancelled or superseded by a seek.
        }
        const int result = decoding_->receive(decoding_->frame);
        if (result == AVERROR(EAGAIN)) {
            return true;
        }
        if (result == AVERROR_EOF) {
            if (seek_check_ns_ && seek_further_back()) {
                return true;  // Hit EOF without reaching target; retry further back.
            }
            at_end_ = true;
            mailbox_.say_ended();
            return true;
        }
        if (result < 0) {
            failure = QStringLiteral("Decoding failed: %1").arg(av_error_text(result));
            return true;
        }
        if (requested_ns_ && decoding_->skipping && decoding_->skipping->doubtful(*decoding_->frame)) {
            decoding_->unref_frame();
            decoding_->skipping->give_up();
            if (!start_from(*requested_ns_)) {
                mailbox_.fail(seek_failed());
            }
            return true;
        }
        const std::optional<std::int64_t> time = frame_time();
        if (!time) {
            mailbox_.fail(QStringLiteral("Video frame has no usable presentation timestamp"));
            return false;
        }
        if (seek_check_ns_) {
            // If the first decoded frame overshot the target, seek further back.
            if (presentation_frame(*time - *origin_ns_) > presentation_frame(due_ns()) && seek_further_back()) {
                decoding_->unref_frame();
                continue;
            }
            seek_check_ns_.reset();
        }
        last_decoded_ns_ = *time - *origin_ns_;
        const bool wanted = requested_ns_ ? presentation_frame(*last_decoded_ns_) >= presentation_frame(*requested_ns_)
                                          : *last_decoded_ns_ >= keep_from_ns_;
        if (wanted) {
            const std::int64_t own_ns = *time - *origin_ns_;
            std::int64_t given_ns = own_ns;
            const std::int64_t frame_ns = decoding_->frame_ns;
            const auto requested = requested_ns_.value_or(0);
            const bool held = hold_first_ && video_.lead_ns_ < 0 && own_ns <= -video_.lead_ns_ + frame_ns / 2 &&
                              presentation_frame(own_ns) > presentation_frame(requested);
            if (held) {
                given_ns = requested;
            }
            hold_first_ = false;
            // When holding a delayed first frame at `given_ns`, also emit it at
            // `own_ns` so stepping forward from the pre-seek buffer lands on it.
            if ((decoding_->software && decoding_->software->prepare_for_display(decoding_->frame) < 0) ||
                !give(decoding_->frame, given_ns) || (held && !give(decoding_->frame, own_ns))) {
                failure = QStringLiteral("A decoded picture could not be shown");
            } else {
                last_given_ns_ = own_ns;
                requested_ns_.reset();
            }
        }
        decoding_->unref_frame();
        if (!failure.isEmpty()) {
            return true;
        }
    }
}

// Determine the decoded frame's timestamp (or synthesize one for counted streams)
// and initialize origin_ns_ from the first frame.
std::optional<std::int64_t> FfmpegNativeVideo::Session::frame_time() {
    std::optional<std::int64_t> time = always_counted_ ? std::nullopt : picture_time(*decoding_, decoding_->frame);
    if (!time && (!origin_ns_ || counted_)) {
        if (!counted_) {
            counted_ = 0;
        }
        time = counted_time_ns((*counted_)++);
    } else if (!time && decoding_->draining && decoding_->format && last_decoded_ns_ &&
               !info_.is_variable_frame_rate() && !info_.soft_pulldown) {
        // A reordered stream with only decode timestamps can run out of
        // timestamps on the final picture. Require a known frame count and
        // its immediate predecessor from this decode, never the seek request.
        const AVStream& stream = *decoding_->format->streams[decoding_->stream];
        if (stream.nb_frames < 2 ||
            presentation_frame(*last_decoded_ns_ + video_.lead_ns_) != stream.nb_frames - 2) {
            return std::nullopt;
        }
        time = *origin_ns_ + *last_decoded_ns_ + decoding_->frame_ns;
    } else if (!time) {
        return std::nullopt;
    }
    // Shift origin_ns_ by lead_ns_ so pre-lead frames have negative timestamps.
    if (!origin_ns_ && counted_) {
        origin_ns_ = video_.lead_ns_;
        mailbox_.set_first_frame(static_cast<int>(video_.lead_ns_ / 1'000'000));
    } else if (!origin_ns_) {
        origin_ns_ = *time + video_.lead_ns_;
        const AVFormatContext* format = decoding_->format;  // Null for AV2 (starts at 0).
        std::int64_t file_start = 0;
        if (decoding_->from_header) {
            // Audio and edit lists can put the file origin before the first picture.
            file_start = std::llround(*info_.file_start_seconds * 1e9);
        } else if (format != nullptr && format->start_time != AV_NOPTS_VALUE) {
            file_start = av_rescale(format->start_time, 1'000'000'000, AV_TIME_BASE);
        }
        mailbox_.set_first_frame(static_cast<int>(std::llround(static_cast<double>(*origin_ns_ - file_start) / 1e6)));
    }
    return time;
}

// Reopen in software after a hardware decoder failure and resume after last_given_ns_.
bool FfmpegNativeVideo::Session::decode_on_in_software() {
    std::unique_ptr<Decoding> software =
        open_video(info_, *video_.device_, false, interrupt_, why_, grain_, vvdec_missing_);
    if (!software) {
        if (!mailbox_.cancelled()) {
            mailbox_.fail(why_);
        }
        return false;
    }
    note_film_grain();  // VVdeC is only available in software mode.
    decoding_ = std::move(software);
    last_decoded_ns_.reset();
    reported_ = false;
    if (counted_) {
        // Re-decode from frame 0 and skip up to the frame after last_given_ns_.
        counted_ = 0;
        if (last_given_ns_ >= 0) {
            keep_from_ns_ = last_given_ns_ + counted_time_ns(1) / 2;
        }
    } else if (origin_ns_ && last_given_ns_ >= 0) {
        const std::int64_t next_ns = last_given_ns_ + decoding_->frame_ns / 2;
        seek_from(next_ns);
        check_seek(last_given_ns_ + decoding_->frame_ns);
        keep_from_ns_ = next_ns;
    }
    return true;
}

// Wrap `frame` into a GPU-backed NativeFrame at `time_ns` and deliver it to the mailbox.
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
        // Reference the D3D11VA texture-array slice via a cloned AVFrame.
        const auto* frames = reinterpret_cast<const AVHWFramesContext*>(frame->hw_frames_ctx->data);
        made->ten_bit = frames->sw_format == AV_PIX_FMT_P010LE;
        made->texture = reinterpret_cast<ID3D11Texture2D*>(frame->data[0]);
        made->subresource = static_cast<unsigned>(reinterpret_cast<std::intptr_t>(frame->data[1]));
#else
        // Reference the VideoToolbox CVPixelBuffer via a cloned AVFrame.
        made->picture = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
        const int depth = NativeDevice::picture_depth(made->picture);
        made->ten_bit = depth > 8;
        if (!depth) {
            return false;
        }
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
    // MOV headers may not identify the pixel format until the first decode.
    if (decoding_->start_prores_hardware && !supported_prores(static_cast<AVPixelFormat>(frame->format))) {
        decoding_->start_prores_hardware = false;
    }
    report(*made);
    mailbox_.deliver(std::move(made));
    return true;
}

// Upload a software-decoded AVFrame into an NV12/P010 GPU texture (converting
// non-4:2:0 formats first).
bool FfmpegNativeVideo::Session::upload(const AVFrame* frame, NativeFrame& made) {
    // NV12/P010 require even dimensions; rendering still crops to frame->width x height.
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
        // Chroma plane immediately follows luma with the same RowPitch.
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
    // Write into an IOSurface-backed CVPixelBuffer for zero-copy Metal sampling.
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

// Crop and downscale the source frame on the GPU to match the test video's size.
void FfmpegNativeVideo::Session::scale_down(const AVFrame* frame, NativeFrame& made) {
#ifndef _WIN32
    // Scale via Metal (native_device_mac.mm).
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
        // Round visible dimensions up to even NV12/P010 size (padded via fill_odd_edges).
        const Size picture{std::min(static_cast<int>(description.Width), (frame->width + 1) & ~1),
                           std::min(static_cast<int>(description.Height), (frame->height + 1) & ~1)};
        if (decoding_->downscaler && !decoding_->downscaler->fits(picture, area, description.Format)) {
            decoding_->downscaler.reset();  // Stream resolution or bit depth changed.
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
            decoding_->downscale_failed = true;  // Keep native size instead of retrying every frame.
        }
    } catch (const std::exception&) {
        decoding_->downscale_failed = true;
    }
#endif
}

// Report decoder/memory/grain metadata once on the first delivered frame.
void FfmpegNativeVideo::Session::report(const NativeFrame& made) {
    if (reported_) {
        return;
    }
    reported_ = true;
    QString pixel_format = made.ten_bit ? QStringLiteral("P010_10LE") : QStringLiteral("NV12");
#ifdef _WIN32
    const QString memory = QStringLiteral("D3D11Memory");
    const QString gpu_decoder = QStringLiteral("d3d11va");
#else
    // Report the surface after optional scaling, which can produce P010.
    switch (CVPixelBufferGetPixelFormatType(made.picture)) {
        case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange:
        case kCVPixelFormatType_422YpCbCr10BiPlanarFullRange: pixel_format = QStringLiteral("P210_10LE"); break;
        case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange:
        case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange: pixel_format = QStringLiteral("P410_10LE"); break;
        case kCVPixelFormatType_4444AYpCbCr16: pixel_format = QStringLiteral("AYUV64LE"); break;
        case kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange: pixel_format = QStringLiteral("P416_16LE"); break;
        default: break;
    }
    const QString memory = QStringLiteral("IOSurface");
    const QString gpu_decoder = QStringLiteral("videotoolbox");
#endif
    mailbox_.say_decoding({.width = made.width,
                           .height = made.height,
                           .pixel_format = pixel_format,
                           .memory = memory,
                           .gpu = decoding_->hardware ? std::optional(gpu_decoder) : std::nullopt,
                           .decoder = QString::fromStdString(decoding_->codec_name),
                           .grain = grain_shown_,
                           .shading = video_.shaded_});
}

}  // namespace vml::app

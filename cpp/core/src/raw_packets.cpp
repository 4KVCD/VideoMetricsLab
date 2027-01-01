// Read elementary streams and supported container packets on the existing
// feeder thread (ProRes: on a thread of its own, ahead of the feeder) without
// a child process or framecrc pipe.
#include "packet_reader.h"

#include <array>
#include <climits>
#include <cmath>
#include <memory>

#include "ffprobe_parts.h"
#include "gpu_frames_parts.h"
#include "read_ahead.h"
#include "vml/annex_b.h"
#include "vml/decode_errors.h"
#include "vml/decoder_files.h"
#include "vml/python_text.h"
#include "vml/resources.h"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
#include <libavformat/avformat.h>
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "lcevc_tracks.h"

namespace vml::frames_parts {
namespace {

// Keep the libraries alive with the reader, including if a blocked feeder
// outlives its owner. A missing symbol leaves the stream-copy path available.
struct RawApi {
    explicit RawApi(const std::filesystem::path& folder = ffmpeg_library_folder())
        : util(folder / decoder_files::util), codec(folder / decoder_files::codec),
          format(folder / decoder_files::format) {}

    platform::DynamicLibrary util;
    platform::DynamicLibrary codec;
    platform::DynamicLibrary format;

    bool compatible() const {
        return (codec.function<decltype(&avcodec_version)>("avcodec_version")() >> 16) == LIBAVCODEC_VERSION_MAJOR &&
               (format.function<decltype(&avformat_version)>("avformat_version")() >> 16) == LIBAVFORMAT_VERSION_MAJOR;
    }

    decltype(&av_find_input_format) find = format.function<decltype(find)>("av_find_input_format");
    decltype(&avformat_alloc_context) allocate = format.function<decltype(allocate)>("avformat_alloc_context");
    decltype(&avformat_open_input) open = format.function<decltype(open)>("avformat_open_input");
    decltype(&avformat_find_stream_info) analyse = format.function<decltype(analyse)>("avformat_find_stream_info");
    decltype(&av_dict_set) set = util.function<decltype(set)>("av_dict_set");
    decltype(&av_dict_free) clear = util.function<decltype(clear)>("av_dict_free");
    decltype(&avformat_close_input) close = format.function<decltype(close)>("avformat_close_input");
    decltype(&av_read_frame) read = format.function<decltype(read)>("av_read_frame");
    decltype(&av_packet_ref) ref = codec.function<decltype(ref)>("av_packet_ref");
    decltype(&av_packet_new_side_data) side = codec.function<decltype(side)>("av_packet_new_side_data");
    decltype(&av_packet_alloc) packet = codec.function<decltype(packet)>("av_packet_alloc");
    decltype(&av_packet_unref) unref = codec.function<decltype(unref)>("av_packet_unref");
    decltype(&av_packet_free) free_packet = codec.function<decltype(free_packet)>("av_packet_free");
};

class RawPackets final : public PacketSource {
public:
    explicit RawPackets(const VideoInfo& info, std::optional<double> window = {}) : window_(window), leading_(info.codec_name), rate_(frame_rate(info)) {}
    ~RawPackets() override {
        read_ahead_.reset();
        for (AVPacket*& packet : ahead_) {
            api_.free_packet(&packet);
        }
        api_.free_packet(&packet_);
        api_.close(&input_);
    }

    bool open_input(const VideoInfo& info, const char* rate = nullptr) {
        const auto& name = info.format_name;
        if (name != "h264" && name != "hevc" && name != "vvc" && name != "obu" && name != "mpegvideo" && name != "vc1") {
            return false;
        }
        if (!api_.compatible()) {
            return false;
        }
        const AVInputFormat* demuxer = api_.find(info.format_name.c_str());
        if (!demuxer || !packet_) {
            return false;
        }
        input_ = api_.allocate();
        if (!input_) {
            return false;
        }
        input_->interrupt_callback = {[](void* context) noexcept -> int {
            const auto& reader = *static_cast<RawPackets*>(context);
            return reader.closed_ || (reader.cancel_ && reader.cancel_->cancelled());
        }, this};
        const auto path = platform::path_text(info.path);
        AVDictionary* options = nullptr;
        const bool configured = !rate || api_.set(&options, "framerate", rate, 0) >= 0;
        const bool opened = configured && api_.open(&input_, path.c_str(), demuxer, &options) >= 0;
        const bool consumed = options == nullptr;
        api_.clear(&options);
        return opened && consumed && input_->nb_streams == 1;
    }

    std::optional<ffprobe_parts::RawFacts> probe(const VideoInfo& info, const std::string& rate, bool count,
                                                const CancelToken& cancel, bool collect_prefix) {
        cancel_ = &cancel;
        if (!open_input(info, rate.c_str())) {
            return std::nullopt;
        }
        ffprobe_parts::RawFacts facts;
        if (!info.timed_raw || !count) {
            AVDictionary* options = nullptr;
            const bool analysed = api_.set(&options, "export_side_data", "film_grain", 0) >= 0 &&
                                  api_.analyse(input_, &options) >= 0;
            api_.clear(&options);
            if (!analysed || input_->nb_streams != 1) {
                return std::nullopt;
            }
            const AVRational fps = input_->streams[0]->r_frame_rate;
            facts.reported_rate = fps.den > 0 ? static_cast<double>(fps.num) / fps.den : 0;
        }
        if (count) {
            // Count packets before leading-picture filtering, just like -count_packets.
            int result;
            // This counting context keeps the packets buffered during rate detection.
            // The separate metadata-only context uses NOBUFFER and cannot supply this prefix.
            bool capture = collect_prefix &&
                           (info.codec_name == "h264" || info.codec_name == "hevc" || info.codec_name == "av1");
            while ((result = api_.read(input_, packet_)) >= 0) {
                if (capture && facts.packets < 3) {
                    if (!packet_->data || packet_->size <= 0 ||
                        (packet_->flags & (AV_PKT_FLAG_CORRUPT | AV_PKT_FLAG_DISCARD)) ||
                        (!facts.packets && !valid_start(info))) {
                        capture = false;
                        facts.prefix.clear();
                    } else {
                        facts.prefix.append(reinterpret_cast<const char*>(packet_->data),
                                            static_cast<std::size_t>(packet_->size));
                    }
                }
                cancel.throw_if_cancelled();
                ++facts.packets;
                api_.unref(packet_);
            }
            if (result != AVERROR_EOF || facts.packets == 0) {
                return std::nullopt;
            }
        }
        return facts;
    }

    // Convert four-byte NAL lengths in place and expand shorter prefixes. Prepend the
    // configuration only once, preserving later in-band parameter updates.
    bool container(const VideoInfo& info, const std::optional<RangeSeek>& seek) {
        enhanced_ = info.lcevc;
        const auto codec = info.codec_name == "av1" && enhanced_ ? AV_CODEC_ID_AV1 :
                           info.codec_name == "vvc" && enhanced_ ? AV_CODEC_ID_VVC :
                           info.codec_name == "h264" ? AV_CODEC_ID_H264 :
                           info.codec_name == "hevc" ? AV_CODEC_ID_HEVC :
                           info.codec_name == "vc1" ? AV_CODEC_ID_VC1 :
                           info.codec_name == "wmv3" ? AV_CODEC_ID_WMV3 :
                           info.codec_name == "prores" ? AV_CODEC_ID_PRORES :
                           info.codec_name == "dnxhd" ? AV_CODEC_ID_DNXHD : AV_CODEC_ID_NONE;
        const bool intra = codec == AV_CODEC_ID_PRORES || codec == AV_CODEC_ID_DNXHD;
        const bool vc1 = codec == AV_CODEC_ID_VC1 || codec == AV_CODEC_ID_WMV3;
        if ((!enhanced_ && !vc1 && info.format_name != "matroska,webm" && info.format_name != "mov,mp4,m4a,3gp,3g2,mj2") ||
            codec == AV_CODEC_ID_NONE || (intra && info.format_name == "matroska,webm") || !api_.compatible() || !packet_) {
            return false;
        }
        if (api_.open(&input_, platform::path_text(info.path).c_str(), nullptr, nullptr) < 0 ||
            info.format_name != input_->iformat->name ||
            ((enhanced_ || vc1) && api_.analyse(input_, nullptr) < 0)) {
            return false;
        }
        for (unsigned i = 0; i < input_->nb_streams; ++i) {
            const AVStream& stream = *input_->streams[i];
            const auto& p = *stream.codecpar;
            if (p.codec_type != AVMEDIA_TYPE_VIDEO || (stream.disposition & AV_DISPOSITION_ATTACHED_PIC)) {
                continue;
            }
            if (enhanced_ && p.codec_id == AV_CODEC_ID_LCEVC) continue;
            const bool passthrough = vc1 || (enhanced_ && (codec == AV_CODEC_ID_AV1 || info.format_name == "mpegts"));
            if (p.codec_id != codec || stream.time_base.num <= 0 || stream.time_base.den <= 0 ||
                (!intra && !passthrough && (!p.extradata || p.extradata_size < 7 || p.extradata[0] != 1))) {
                return false;
            }
            stream_ = stream.index;
            clock_ = Rational{stream.time_base.num, stream.time_base.den};
            if (enhanced_) tracks_.select(*input_, stream_);
            if (vc1) {
                if (!p.extradata || p.extradata_size <= 0) return false;
                header_ = {p.extradata, static_cast<std::size_t>(p.extradata_size)};
                allow_dts_ = !seek && !window_ && info.can_use_vc1_decode_ticks();
            }
            if (passthrough) return prime(seek);
            if (intra) {
                return prime(seek) && (codec != AV_CODEC_ID_PRORES || reads_ahead());
            }
            const std::vector<unsigned char> config(p.extradata, p.extradata + p.extradata_size);
            length_bytes_ = static_cast<unsigned>(nal_length_size(info.codec_name, config));
            if (length_bytes_ == 0) {
                return false;
            }
            if (p.codec_id == AV_CODEC_ID_H264) {
                initial_ = annex_b_parameter_sets("h264", config);
            } else if (p.codec_id == AV_CODEC_ID_HEVC && config.size() >= 23) {
                std::size_t pos = 23;
                for (unsigned i_array = 0; i_array < config[22]; ++i_array) {
                    if (config.size() - pos < 3) {
                        return false;
                    }
                    const int count = config[pos + 1] * 256 + config[pos + 2];
                    pos += 3;
                    for (int j = 0; j < count; ++j) {
                        if (config.size() - pos < 2) {
                            return false;
                        }
                        const std::size_t size = config[pos] * 256U + config[pos + 1];
                        pos += 2;
                        if (size < 2 || size > config.size() - pos) {
                            return false;
                        }
                        initial_.insert(initial_.end(), {0, 0, 0, 1});
                        initial_.insert(initial_.end(), config.data() + pos, config.data() + pos + size);
                        pos += size;
                    }
                }
            }
            return has_parameter_sets(info.codec_name, initial_) && prime(seek);
        }
        return false;
    }

    bool prime(const std::optional<RangeSeek>& seek) {
        input_->interrupt_callback = {[](void* opaque) noexcept -> int {
            return static_cast<RawPackets*>(opaque)->closed_.load();
        }, this};
        if (window_) {
            // A still/preview window uses timestamps relative to -ss. The enhancement
            // packets must be matched on the original clock before rebasing them.
            if (seek || !std::isfinite(*window_) || *window_ < 0 || *window_ > 1e10) return false;
            const auto origin = input_->start_time == AV_NOPTS_VALUE ? 0 : input_->start_time;
            const auto delta = std::llround(*window_ * AV_TIME_BASE);
            if (origin > INT64_MAX - delta) return false;
            const auto target = origin + delta;
            origin_ticks_ = std::llround(static_cast<long double>(target) * clock_->denominator /
                                         (static_cast<long double>(AV_TIME_BASE) * clock_->numerator));
            if (delta > 0) {
                const auto move = api_.format.function<decltype(&avformat_seek_file)>("avformat_seek_file");
                if (move(input_, -1, INT64_MIN, target, target, 0) < 0) return false;
            }
        }
        if (seek) {
            // Accept only the exact random-access packet already proved by the range planner.
            // With a different index, clock or landing keep the stream-copy reader.
            if (*clock_ != seek->time_base || !std::isfinite(seek->start) ||
                seek->start < 0 || seek->start > 1e10) {
                return false;
            }
            const auto move = api_.format.function<decltype(&avformat_seek_file)>("avformat_seek_file");
            // FFmpeg input -ss is relative to the container start. Without
            // stream analysis MOV may leave start_time unset. Try the proved
            // video origin in that case, still requiring the exact landing.
            const auto relative = std::llround(seek->start * AV_TIME_BASE);
            const auto origin = input_->start_time != AV_NOPTS_VALUE ? input_->start_time :
                std::llround(static_cast<double>(seek->first_pts) * clock_->numerator /
                             clock_->denominator * AV_TIME_BASE);
            if (origin < 0 || origin > INT64_MAX - relative) {
                return false;
            }
            const auto target = origin + relative;
            if (move(input_, -1, INT64_MIN, target, target, 0) < 0) {
                return false;
            }
        }
        if (read_packet(*packet_) < 0) return false;
        // ASF often omits presentation timestamps for VC-1 with B pictures.
        // Keep the file clock but consume its ticks in display order.
        use_dts_ = allow_dts_ && packet_->pts == AV_NOPTS_VALUE;
        if (use_dts_) packet_->pts = packet_->dts;
        if (packet_->pts == AV_NOPTS_VALUE || !(packet_->flags & AV_PKT_FLAG_KEY) ||
            (packet_->flags & (AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT)) || (!enhanced_ && packet_->side_data_elems)) {
            return false;
        }
        if (seek) {
            return picture_number_at(packet_->pts, seek->first_pts, *clock_, seek->frame_rate) == seek->landed;
        }
        if (window_) return true;
        // Keep the file clock for frame-number pairing. Negative preroll or an
        // edit which hides the first picture still needs FFmpeg's edit handling.
        return packet_->pts >= 0 && (input_->start_time == AV_NOPTS_VALUE || input_->start_time >= 0);
    }

    // Reads the video's next packet into `packet`, whatever that held.
    int read_packet(AVPacket& packet) {
        for (;;) {
            api_.unref(&packet);
            const int result = tracks_.read({api_.read, api_.packet, api_.free_packet, api_.unref, api_.ref, api_.side},
                                            input_, &packet);
            if (result < 0 || !clock_ || packet.stream_index == stream_) {
                return result;
            }
        }
    }

    // ProRes packets are megabytes each, and FFmpeg decodes one within the call that hands it over: without a thread
    // of its own the reading would add to the time of every picture.
    bool reads_ahead() {
        for (AVPacket*& packet : ahead_) {
            packet = api_.packet();
            if (!packet) {
                return false;
            }
        }
        read_ahead_ = std::make_unique<ReadAhead<AVPacket*>>(ahead_, [this](AVPacket*& packet) { return read_packet(*packet); });
        return true;
    }

    void unpack() {
        if (packet_->pts == AV_NOPTS_VALUE || (!enhanced_ && packet_->side_data_elems) ||
            (length_bytes_ == 4 && writable_(packet_) < 0)) {
            throw GpuDecodeFailedError("unexpected packet metadata or unavailable packet storage");
        }
        if (!length_bytes_) {
            return;  // VC-1, ProRes and DNx samples already contain complete frames.
        }
        if (length_bytes_ != 4) {
            const std::span<const std::uint8_t> packet(packet_->data, static_cast<std::size_t>(packet_->size));
            if (!length_prefixed_to_annex_b(packet, static_cast<int>(length_bytes_), initial_, INT_MAX)) {
                throw GpuDecodeFailedError("invalid or oversized NAL packet");
            }
            return;
        }
        auto* cursor = packet_->data;
        auto remaining = static_cast<std::size_t>(packet_->size);
        while (remaining > 0) {
            if (remaining < 4) {
                throw GpuDecodeFailedError("incomplete NAL length");
            }
            const std::size_t length = (std::size_t{cursor[0]} << 24) | (std::size_t{cursor[1]} << 16) |
                                       (std::size_t{cursor[2]} << 8) | cursor[3];
            if (!length || length > remaining - 4) {
                throw GpuDecodeFailedError("invalid NAL length");
            }
            cursor[0] = cursor[1] = cursor[2] = 0;
            cursor[3] = 1;
            remaining -= 4 + length;
            cursor += 4 + length;
        }
        if (!initial_.empty()) {
            if (initial_.size() > static_cast<std::size_t>(INT_MAX - packet_->size)) {
                throw GpuDecodeFailedError("oversized configuration");
            }
            initial_.insert(initial_.end(), packet_->data, packet_->data + packet_->size);
        }
    }

    std::optional<std::string> prefix(const VideoInfo& info, const CancelToken& cancel) {
        cancel_ = &cancel;
        if (!open(info)) {
            return std::nullopt;
        }
        std::string bytes;
        for (int i = 0; i < 3; ++i) {
            cancel.throw_if_cancelled();
            if (i) {
                const int status = read_packet(*packet_);
                if (status == AVERROR_EOF) {
                    break;
                }
                if (status < 0) {
                    return std::nullopt;
                }
            }
            if (packet_->size <= 0 || !packet_->data || (packet_->flags & (AV_PKT_FLAG_CORRUPT | AV_PKT_FLAG_DISCARD))) {
                return std::nullopt;
            }
            bytes.append(reinterpret_cast<const char*>(packet_->data), static_cast<std::size_t>(packet_->size));
        }
        return bytes;
    }

    bool open(const VideoInfo& info, const std::optional<RangeSeek>& seek = std::nullopt) {
        if (!info.is_raw_stream()) {
            return container(info, seek);
        }
        // Select the elementary demuxer directly. Only VC-1 needs a
        // stream-info scan to extract its sequence and entry-point headers.
        if (!open_input(info)) return false;
        if (info.codec_name == "vc1") {
            if (api_.analyse(input_, nullptr) < 0) return false;
            const auto& par = *input_->streams[0]->codecpar;
            if (par.codec_id != AV_CODEC_ID_VC1 || !par.extradata || par.extradata_size <= 0) return false;
            header_ = {par.extradata, static_cast<std::size_t>(par.extradata_size)};
        }
        if (api_.read(input_, packet_) < 0 || packet_->size <= 0 || !packet_->data) {
            return false;
        }
        return valid_start(info);
    }

    bool valid_start(const VideoInfo& info) const {
        if (!(packet_->flags & AV_PKT_FLAG_KEY)) {
            return false;
        }
        if (info.codec_name == "h264" || info.codec_name == "hevc" || info.codec_name == "vvc") {
            if (!has_parameter_sets(info.codec_name, {packet_->data, static_cast<std::size_t>(packet_->size)})) {
                return false;  // The pipe can recover parameter sets from extradata.
            }
        }
        return true;
    }

    void start() override {}  // Already primed by open().
    void close() override {
        closed_ = true;
        if (read_ahead_) {
            read_ahead_->cancel();
        }
    }
    void finish() override {
        closed_ = true;  // Interrupts the read.
        if (read_ahead_) {
            read_ahead_->join();
        }
    }
    std::optional<Rational> wait_time_base(const CancelToken&) override {
        return clock_.value_or(Rational{rate_.denominator, rate_.numerator});
    }

    std::span<const std::uint8_t> payload(const std::vector<std::uint8_t>&) const override {
        if (!initial_.empty()) {
            return initial_;
        }
        return {packet_->data, static_cast<std::size_t>(packet_->size)};
    }
    std::span<const std::uint8_t> decoder_header() const override { return header_; }
    bool decode_order_ticks() const override { return use_dts_; }
    // H.264 and HEVC packets are rewritten and get the parameter sets in front.
    const AVPacket* packet() const override { return clock_ && (enhanced_ || !length_bytes_) ? packet_ : nullptr; }

    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        while (!closed_) {
            if (!first_) {
                if (length_bytes_ == 4 && !initial_.empty()) {
                    std::vector<unsigned char>().swap(initial_);
                } else {
                    initial_.clear();
                }
                const int result = read_ahead_ ? read_ahead_->take(packet_) : read_packet(*packet_);
                if (closed_ || result == AVERROR_EOF) {
                    return false;
                }
                if (result < 0) {
                    throw GpuDecodeFailedError("reading a video packet failed (" + std::to_string(result) + ")");
                }
            }
            first_ = false;
            if (packet_->size <= 0 || !packet_->data || (packet_->flags & AV_PKT_FLAG_CORRUPT)) {
                throw GpuDecodeFailedError("a video packet is empty or damaged");
            }
            if (clock_) {
                if (use_dts_) packet_->pts = packet_->dts;
                unpack();
            }
            if (enhanced_ && !initial_.empty()) {
                // Rewritten NALs still need the original enhancement side data.
                auto resize = api_.codec.function<decltype(&av_grow_packet)>("av_grow_packet");
                if (initial_.size() > INT_MAX || initial_.size() < static_cast<size_t>(packet_->size) ||
                    resize(packet_, static_cast<int>(initial_.size()) - packet_->size) < 0) {
                    throw GpuDecodeFailedError("Cannot assemble LCEVC base packet");
                }
                std::memcpy(packet_->data, initial_.data(), initial_.size());
                initial_.clear();
            }
            const auto verdict = leading_.take(payload(data));
            if (verdict == LeadingPictures::Verdict::refuse) {
                throw GpuDecodeFailedError("the stream starts with unsupported leading pictures");
            }
            if (verdict == LeadingPictures::Verdict::skip) {
                continue;
            }
            flags = packet_->flags & (key_flag | discard_flag);
            if (verdict == LeadingPictures::Verdict::hide) {
                flags |= no_picture_flag;
            }
            // Preserve container timestamps. For raw video GpuFrameStream
            // assigns one tick per picture in display order.
            pts = clock_ ? packet_->pts - origin_ticks_ : number_++;
            return true;
        }
        return false;
    }

private:
    RawApi api_;
    vml_lcevc::Tracks tracks_;
    std::span<const std::uint8_t> header_;
    bool allow_dts_ = false;
    bool use_dts_ = false;
    bool enhanced_ = false;
    std::optional<double> window_;
    long long origin_ticks_ = 0;
    decltype(&av_packet_make_writable) writable_ =
        api_.codec.function<decltype(&av_packet_make_writable)>("av_packet_make_writable");
    unsigned length_bytes_ = 0;
    int stream_ = 0;
    std::optional<Rational> clock_;
    std::vector<unsigned char> initial_;
    const CancelToken* cancel_ = nullptr;
    LeadingPictures leading_;
    Rational rate_;
    std::atomic<bool> closed_{false};
    AVFormatContext* input_ = nullptr;
    AVPacket* packet_ = api_.packet();
    // Two are enough: reading a packet takes less time than decoding it. ProRes only; else unused.
    std::array<AVPacket*, 2> ahead_{};
    std::unique_ptr<ReadAhead<AVPacket*>> read_ahead_;
    bool first_ = true;
    long long number_ = 0;
};

}  // namespace

std::unique_ptr<PacketSource> direct_packets(const VideoInfo& info, const std::optional<RangeSeek>& seek,
                                             std::optional<double> window) {
    const auto& name = info.format_name;
    try {
        auto reader = std::make_unique<RawPackets>(info, window);
        if (reader->open(info, seek)) {
            logger.info(platform::path_text(info.path.filename()) + (info.is_raw_stream() ? ": reading raw " : ": reading container ") + name + " packets in-process");
            return reader;
        }
    } catch (const platform::LibraryError& error) {
        logger.info(error.what());
    }
    return nullptr;
}

}  // namespace vml::frames_parts

namespace vml::ffprobe_parts {

// Only replace ffprobe for recognized, single elementary streams. Let the
// demuxer identify the file so a renamed container never gets a synthetic clock.
std::optional<std::string> raw_metadata(const std::filesystem::path& path, const CancelToken& cancel) {
    const auto extension = ascii_lower(text(path.extension()));
    if (extension != ".h264" && extension != ".264" && extension != ".hevc" && extension != ".265" &&
        extension != ".h265" && extension != ".m2v" && extension != ".obu") {
        return std::nullopt;
    }
    try {
        frames_parts::RawApi api;
        if (!api.compatible()) {
            return std::nullopt;
        }
        AVFormatContext* input = api.allocate();
        if (!input) {
            return std::nullopt;
        }
        struct Owner {
            frames_parts::RawApi& api;
            AVFormatContext*& input;
            ~Owner() { api.close(&input); }
        } owner{api, input};
        input->interrupt_callback = {[](void* token) noexcept -> int {
            return static_cast<const CancelToken*>(token)->cancelled();
        }, const_cast<CancelToken*>(&cancel)};
        if (api.open(&input, text(path).c_str(), nullptr, nullptr) < 0 || input->nb_streams != 1) {
            return std::nullopt;
        }
        const std::string format = input->iformat->name;
        if (format != "h264" && format != "hevc" && format != "mpegvideo" && format != "obu") {
            return std::nullopt;
        }
        AVDictionary* options = nullptr;
        // This context is discarded after probing. Do not retain packets
        // for playback or allocate a parallel frame decoder per input.
        input->flags |= AVFMT_FLAG_NOBUFFER;
        const bool ok = api.set(&options, "threads", "1", 0) >= 0 &&
                        api.set(&options, "export_side_data", "film_grain", 0) >= 0 &&
                        api.analyse(input, &options) >= 0;
        api.clear(&options);
        cancel.throw_if_cancelled();
        if (!ok || input->nb_streams != 1) {
            return std::nullopt;
        }
        const auto& stream = *input->streams[0];
        const auto& p = *stream.codecpar;
        if (p.width <= 0 || p.height <= 0 || p.format < 0 || p.codec_type != AVMEDIA_TYPE_VIDEO ||
            p.nb_coded_side_data || stream.metadata || input->metadata) {
            return std::nullopt;
        }
        const auto ratio = [](AVRational value, char sep) {
            return std::to_string(value.num) + sep + std::to_string(value.den);
        };
        Json video{{"codec_type", "video"}, {"width", p.width}, {"height", p.height}, {"level", p.level},
                   {"avg_frame_rate", ratio(stream.avg_frame_rate, '/')}, {"r_frame_rate", ratio(stream.r_frame_rate, '/')},
                   {"has_b_frames", p.video_delay}};
        auto add = [&](const char* key, const char* value) {
            if (value) {
                video[key] = value;
            }
        };
        add("codec_name", api.codec.function<decltype(&avcodec_get_name)>("avcodec_get_name")(p.codec_id));
        add("profile", api.codec.function<decltype(&avcodec_profile_name)>("avcodec_profile_name")(p.codec_id, p.profile));
        add("pix_fmt", api.util.function<decltype(&av_get_pix_fmt_name)>("av_get_pix_fmt_name")(static_cast<AVPixelFormat>(p.format)));
        if (!video.contains("pix_fmt")) {
            return std::nullopt;
        }
        if (p.sample_aspect_ratio.num > 0 && p.sample_aspect_ratio.den > 0) {
            video["sample_aspect_ratio"] = ratio(p.sample_aspect_ratio, ':');
        }
        constexpr const char* fields[] = {nullptr, "progressive", "tt", "bb", "tb", "bt"};
        if (static_cast<unsigned>(p.field_order) < std::size(fields)) {
            add("field_order", fields[p.field_order]);
        }
        if (p.color_range != AVCOL_RANGE_UNSPECIFIED) {
            add("color_range", api.util.function<decltype(&av_color_range_name)>("av_color_range_name")(p.color_range));
        }
        if (p.color_space != AVCOL_SPC_UNSPECIFIED) {
            add("color_space", api.util.function<decltype(&av_color_space_name)>("av_color_space_name")(p.color_space));
        }
        if (p.color_trc != AVCOL_TRC_UNSPECIFIED) {
            add("color_transfer", api.util.function<decltype(&av_color_transfer_name)>("av_color_transfer_name")(p.color_trc));
        }
        if (p.color_primaries != AVCOL_PRI_UNSPECIFIED) {
            add("color_primaries", api.util.function<decltype(&av_color_primaries_name)>("av_color_primaries_name")(p.color_primaries));
        }
        if (p.chroma_location != AVCHROMA_LOC_UNSPECIFIED) {
            add("chroma_location", api.util.function<decltype(&av_chroma_location_name)>("av_chroma_location_name")(p.chroma_location));
        }
        logger.info(text(path.filename()) + ": read raw metadata in-process");
        return Json{{"streams", Json::array({video})}, {"format", {{"format_name", format}}}}.dump();
    } catch (const platform::LibraryError&) {
        return std::nullopt;
    }
}

std::optional<std::string> raw_start(const VideoInfo& info, const CancelToken& cancel) {
    cancel.throw_if_cancelled();
    try {
        auto bytes = frames_parts::RawPackets(info).prefix(info, cancel);
        cancel.throw_if_cancelled();
        return bytes;
    } catch (const platform::LibraryError&) {
        return std::nullopt;
    }
}

std::optional<RawFacts> raw_facts(const VideoInfo& info, const std::string& rate, bool count,
                                  const CancelToken& cancel, bool collect_prefix) {
    if (info.codec_name == "av2") {
        return std::nullopt;  // FFmpeg's reader of .obu files is for AV1; av2_probe.h counted the pictures
    }
    cancel.throw_if_cancelled();
    try {
        auto facts = frames_parts::RawPackets(info).probe(info, rate, count, cancel, collect_prefix);
        cancel.throw_if_cancelled();
        if (facts) {
            logger.info(text(info.path.filename()) +
                        (count ? ": counted raw packets in-process" : ": read raw frame rate in-process"));
        }
        return facts;
    } catch (const platform::LibraryError&) {
        return std::nullopt;
    }
}

}  // namespace vml::ffprobe_parts

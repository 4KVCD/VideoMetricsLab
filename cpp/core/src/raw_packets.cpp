// Elementary streams already have the packet layout expected by the decoders.
// Read them on the existing feeder thread without a child process or framecrc pipe.
#include "packet_reader.h"

#include <memory>

#include "ffprobe_parts.h"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace vml::frames_parts {
namespace {

// Keep the libraries alive with the reader, including if a blocked feeder
// outlives its owner. A missing symbol leaves the stream-copy path available.
struct RawApi {
    platform::DynamicLibrary util{software_folder() / ffmpeg_libraries[0]};
    platform::DynamicLibrary codec{software_folder() / ffmpeg_libraries[1]};
    platform::DynamicLibrary format{software_folder() / demuxer_library};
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
    decltype(&av_packet_alloc) packet = codec.function<decltype(packet)>("av_packet_alloc");
    decltype(&av_packet_unref) unref = codec.function<decltype(unref)>("av_packet_unref");
    decltype(&av_packet_free) free_packet = codec.function<decltype(free_packet)>("av_packet_free");
};

class RawPackets final : public PacketSource {
public:
    explicit RawPackets(const VideoInfo& info) : leading_(info.codec_name), rate_(frame_rate(info)) {}
    ~RawPackets() override {
        api_.free_packet(&packet_);
        api_.close(&input_);
    }

    bool open_input(const VideoInfo& info, const char* rate = nullptr) {
        const auto& name = info.format_name;
        if (name != "h264" && name != "hevc" && name != "obu" && name != "mpegvideo") {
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
                                                const CancelToken& cancel) {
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
            while ((result = api_.read(input_, packet_)) >= 0) {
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

    bool open(const VideoInfo& info) {
        // A known elementary format needs neither auto-detection nor a
        // stream-info scan. Validate the first packet before committing.
        if (!open_input(info) || api_.read(input_, packet_) < 0 || !(packet_->flags & AV_PKT_FLAG_KEY) ||
            packet_->size <= 0 || !packet_->data) {
            return false;
        }
        if (info.codec_name == "h264" || info.codec_name == "hevc") {
            if (!has_parameter_sets(info.codec_name, {packet_->data, static_cast<std::size_t>(packet_->size)})) {
                return false;  // The pipe can recover parameter sets from extradata.
            }
        }
        return true;
    }

    void start() override {}  // Already primed by open().
    void close() override { closed_ = true; }
    std::optional<Rational> wait_time_base(const CancelToken&) override {
        return Rational{rate_.denominator, rate_.numerator};
    }

    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        while (!closed_) {
            if (!first_) {
                api_.unref(packet_);
                const int result = api_.read(input_, packet_);
                if (closed_ || result == AVERROR_EOF) {
                    return false;
                }
                if (result < 0) {
                    throw GpuDecodeFailedError("reading a raw video packet failed (" + std::to_string(result) + ")");
                }
            }
            first_ = false;
            if (packet_->size <= 0 || !packet_->data || (packet_->flags & AV_PKT_FLAG_CORRUPT)) {
                throw GpuDecodeFailedError("a raw video packet is empty or damaged");
            }
            data.assign(packet_->data, packet_->data + packet_->size);
            const auto verdict = leading_.take(data);
            if (verdict == LeadingPictures::Verdict::refuse) {
                throw GpuDecodeFailedError("the raw stream starts with unsupported leading pictures");
            }
            if (verdict == LeadingPictures::Verdict::skip) {
                continue;
            }
            flags = packet_->flags & (key_flag | discard_flag);
            if (verdict == LeadingPictures::Verdict::hide) {
                flags |= no_picture_flag;
            }
            // One tick per picture. GpuFrameStream assigns these ticks in
            // display order, regardless of how the codec reorders B frames.
            pts = number_++;
            return true;
        }
        return false;
    }

private:
    RawApi api_;
    const CancelToken* cancel_ = nullptr;
    LeadingPictures leading_;
    Rational rate_;
    std::atomic<bool> closed_{false};
    AVFormatContext* input_ = nullptr;
    AVPacket* packet_ = api_.packet();
    bool first_ = true;
    long long number_ = 0;
};

}  // namespace

std::unique_ptr<PacketSource> raw_packets(const VideoInfo& info) {
    const auto& name = info.format_name;
    try {
        auto reader = std::make_unique<RawPackets>(info);
        if (reader->open(info)) {
            logger.info(platform::path_text(info.path.filename()) + ": reading raw " + name + " packets in-process");
            return reader;
        }
    } catch (const platform::LibraryError& error) {
        logger.info(error.what());
    }
    return nullptr;
}

}  // namespace vml::frames_parts

namespace vml::ffprobe_parts {

std::optional<RawFacts> raw_facts(const VideoInfo& info, const std::string& rate, bool count,
                                  const CancelToken& cancel) {
    cancel.throw_if_cancelled();
    try {
        auto facts = frames_parts::RawPackets(info).probe(info, rate, count, cancel);
        cancel.throw_if_cancelled();
        if (facts) {
            logger.info(text(info.path.filename()) + (count ? ": counted raw packets in-process" :
                                                              ": read raw frame rate in-process"));
        }
        return facts;
    } catch (const platform::LibraryError&) {
        return std::nullopt;
    }
}

}  // namespace vml::ffprobe_parts

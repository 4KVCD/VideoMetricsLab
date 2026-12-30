#include "container_keyframes.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string_view>
#include <utility>

#include "ffmpeg_api.h"
#include "native_probe.h"
#include "vml/annex_b.h"

namespace vml::app {

ContainerKeyframes::ContainerKeyframes(std::filesystem::path path, CountedCodec codec)
    : path_(std::move(path)),
      counting_("", codec == CountedCodec::vvc ? RawCodec::vvc : RawCodec::hevc),
      codec_(codec) {}

// One file handle per request. Close it while the caller's interruption
// predicate is still alive, including when indexing exits early.
struct ContainerKeyframes::Scan {
    explicit Scan(const std::function<bool()>& stopped) : stop(stopped) {}

    static int interrupted(void* opaque) { return static_cast<Scan*>(opaque)->stop() ? 1 : 0; }

    const std::function<bool()>& stop;
    OwnedInput format;
    OwnedPacket packet;
    int stream = -1;
    int length_size = 0;
};

std::optional<ContainerKeyframes::Start> ContainerKeyframes::start_for(std::int64_t frame,
                                                                       const std::function<bool()>& stop) {
    const std::lock_guard lock(mutex_);
    Scan scan(stop);
    const auto known = [&] {
        const std::vector<RawKeyframe>& keys = found_keys();
        return !keys.empty() && keys.back().first_output > frame;
    };
    while (!failed_ && !ended_ && usable() && !known()) {
        if (stop() || !read_packet(scan)) {
            return std::nullopt;
        }
    }
    if (failed_ || !usable()) {
        return std::nullopt;
    }
    const std::vector<RawKeyframe>& keys = found_keys();
    const auto after = std::upper_bound(keys.begin(), keys.end(), frame,
                                        [](std::int64_t number, const RawKeyframe& key) {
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

std::optional<std::int64_t> ContainerKeyframes::first_output_at(std::int64_t place) {
    const std::lock_guard lock(mutex_);
    const std::vector<RawKeyframe>& keys = found_keys();
    const auto found = std::lower_bound(keys.begin(), keys.end(), place,
                                        [](const RawKeyframe& key, std::int64_t at) { return key.offset < at; });
    if (found == keys.end() || found->offset != place) {
        return std::nullopt;
    }
    return found->first_output;
}

const std::vector<RawKeyframe>& ContainerKeyframes::found_keys() const {
    return codec_ == CountedCodec::h264 ? h264_.keyframes() : counting_.keyframes();
}

bool ContainerKeyframes::usable() const { return codec_ == CountedCodec::h264 ? h264_.usable() : counting_.usable(); }

bool ContainerKeyframes::open(Scan& scan) const {
    if (!open_file(scan)) {
        return false;
    }
    if (last_place_ < 0) {
        return true;
    }
    if (av_seek_frame(scan.format.get(), scan.stream, last_key_time_, AVSEEK_FLAG_BACKWARD) < 0) {
        return false;
    }
    while (av_read_frame(scan.format.get(), scan.packet.get()) >= 0) {
        const bool video = scan.packet->stream_index == scan.stream;
        const std::int64_t place = scan.packet->pos;
        av_packet_unref(scan.packet.get());
        if (video && place == last_place_) {
            return true;
        }
        if (video && place > last_place_) {
            return false;
        }
    }
    return false;
}

bool ContainerKeyframes::open_file(Scan& scan) const {
    if (!open_media(scan.format, path_, AVIOInterruptCB{&Scan::interrupted, &scan})) {
        return false;
    }
    scan.stream = av_find_best_stream(scan.format.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (scan.stream < 0) {
        return false;
    }
    read_only(*scan.format, scan.stream);
    // Parse NAL unit length-field size from avcC / hvcC / vvcC extradata
    // (Annex B start-code streams are not handled here).
    const AVCodecParameters* parameters = scan.format->streams[scan.stream]->codecpar;
    if (parameters->extradata == nullptr || parameters->extradata_size <= 0) {
        return false;
    }
    if (codec_ == CountedCodec::h264 && parameters->field_order != AV_FIELD_PROGRESSIVE &&
        parameters->field_order != AV_FIELD_UNKNOWN) {
        return false;  // Skip interlaced H.264 since field-coded packets don't map 1:1 to frames.
    }
    const std::string_view codec_name =
        codec_ == CountedCodec::h264 ? "h264" : codec_ == CountedCodec::hevc ? "hevc" : "vvc";
    const std::span<const std::uint8_t> extradata(parameters->extradata,
                                                  static_cast<std::size_t>(parameters->extradata_size));
    scan.length_size = nal_length_size(codec_name, extradata);
    if (scan.length_size == 0) {
        return false;
    }
    scan.packet.reset(av_packet_alloc());
    return scan.packet != nullptr;
}

bool ContainerKeyframes::read_packet(Scan& scan) {
    const bool opened = scan.format != nullptr || open(scan);
    const int result = opened ? av_read_frame(scan.format.get(), scan.packet.get()) : AVERROR_UNKNOWN;
    if (scan.stop()) {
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
    if (scan.packet->stream_index == scan.stream) {
        if (scan.packet->pos < 0) {
            failed_ = true;  // Byte offset unavailable; cannot match sought keyframes.
        } else {
            if ((scan.packet->flags & AV_PKT_FLAG_KEY) != 0 && scan.packet->pts != AV_NOPTS_VALUE) {
                times_[scan.packet->pos] = scan.packet->pts;
                last_key_time_ = scan.packet->pts;
            }
            last_place_ = scan.packet->pos;
            if (codec_ == CountedCodec::h264) {
                count_h264(scan);
            } else {
                counting_.add_packet(scan.packet->pos, scan.packet->data, static_cast<std::size_t>(scan.packet->size),
                                     scan.length_size);
            }
        }
    }
    av_packet_unref(scan.packet.get());
    return true;
}

void ContainerKeyframes::count_h264(const Scan& scan) {
    if (scan.packet->pts == AV_NOPTS_VALUE) {
        failed_ = true;  // PTS is required to identify leading pictures.
        return;
    }
    std::vector<std::uint8_t> annex_b;
    annex_b.reserve(static_cast<std::size_t>(scan.packet->size) + 16);
    const std::span<const std::uint8_t> packet(scan.packet->data, static_cast<std::size_t>(scan.packet->size));
    (void)length_prefixed_to_annex_b(packet, scan.length_size, annex_b);
    h264_.add_packet(scan.packet->pos, scan.packet->pts, annex_b);
}

}  // namespace vml::app

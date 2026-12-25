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

ContainerKeyframes::~ContainerKeyframes() { close(); }

std::optional<ContainerKeyframes::Start> ContainerKeyframes::start_for(std::int64_t frame,
                                                                       const std::function<bool()>& stop) {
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
    // Close handle between scans so Windows doesn't lock the file.
    close();
    stop_ = nullptr;
    if (stopped || failed_ || !usable()) {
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

void ContainerKeyframes::close() {
    av_packet_free(&packet_);
    avformat_close_input(&format_);
}

bool ContainerKeyframes::open() {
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

bool ContainerKeyframes::open_file() {
    if (!open_media(format_, path_, AVIOInterruptCB{&ContainerKeyframes::interrupted, this})) {
        return false;
    }
    stream_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream_ < 0) {
        return false;
    }
    read_only(*format_, stream_);
    // Parse NAL unit length-field size from avcC / hvcC / vvcC extradata
    // (Annex B start-code streams are not handled here).
    const AVCodecParameters* parameters = format_->streams[stream_]->codecpar;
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
    length_size_ = nal_length_size(codec_name, extradata);
    if (length_size_ == 0) {
        return false;
    }
    packet_ = av_packet_alloc();
    return packet_ != nullptr;
}

int ContainerKeyframes::interrupted(void* self) { return (*static_cast<ContainerKeyframes*>(self)->stop_)() ? 1 : 0; }

bool ContainerKeyframes::read_packet() {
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
            failed_ = true;  // Byte offset unavailable; cannot match sought keyframes.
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

void ContainerKeyframes::count_h264() {
    if (packet_->pts == AV_NOPTS_VALUE) {
        failed_ = true;  // PTS is required to identify leading pictures.
        return;
    }
    std::vector<std::uint8_t> annex_b;
    annex_b.reserve(static_cast<std::size_t>(packet_->size) + 16);
    const std::span<const std::uint8_t> packet(packet_->data, static_cast<std::size_t>(packet_->size));
    (void)length_prefixed_to_annex_b(packet, length_size_, annex_b);
    h264_.add_packet(packet_->pos, packet_->pts, annex_b);
}

}  // namespace vml::app

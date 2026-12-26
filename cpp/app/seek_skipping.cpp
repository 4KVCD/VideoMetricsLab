#include "seek_skipping.h"

#include <algorithm>

namespace vml::app {

namespace {

// FFmpeg learns an H.264 stream's reordering from its pictures where the stream does not state it, so the longest
// reordering there can be (16 pictures) is decoded in full. HEVC always states it.
constexpr long long h264_in_full = 16;
// The picture right before the last can be needed to time the last (Session::frame_time).
constexpr long long hevc_in_full = 2;

}  // namespace

SeekSkipping::SeekSkipping(const AVCodecParameters& video) {
    const bool interlaced = video.field_order != AV_FIELD_UNKNOWN && video.field_order != AV_FIELD_PROGRESSIVE;
    if (video.codec_id == AV_CODEC_ID_H264 && !interlaced) {
        decoded_in_full_ = h264_in_full;
    } else if (video.codec_id == AV_CODEC_ID_HEVC) {
        decoded_in_full_ = hevc_in_full;
        hevc_.emplace(video.extradata, video.extradata_size);
    }
}

AVDiscard SeekSkipping::discard_for(const AVPacket& packet, long long before) {
    if (packet.pts == AV_NOPTS_VALUE) {
        untimed_ = true;
    }
    if (hevc_) {
        hevc_->read(packet.data, packet.size);
    }
    if (!decoded_in_full_ || untimed_ || before <= *decoded_in_full_ || (packet.flags & AV_PKT_FLAG_KEY) != 0 ||
        (hevc_ && !hevc_->yes())) {
        return AVDISCARD_DEFAULT;
    }
    skipped_to_ = std::max(skipped_to_.value_or(packet.pts), packet.pts);
    return AVDISCARD_NONREF;
}

}  // namespace vml::app

// Which pictures Video Compare's decoder may leave out between a seek's keyframe and the picture asked for.
#pragma once

#include <cstdint>
#include <optional>

#include "ffmpeg_api.h"
#include "software/hevc_sub_layers.h"

namespace vml::app {

// Pictures that no other picture refers to need no decoding unless they are shown. The packet says which they are: in
// H.264 always, in HEVC where the stream has one temporal sub-layer. Other codecs' pictures are all decoded.
class SeekSkipping {
public:
    explicit SeekSkipping(const AVCodecParameters& video);

    // What the decoder may discard of `packet`, whose picture is shown `before` pictures before the one asked for (zero
    // or less: that one or later).
    AVDiscard discard_for(const AVPacket& packet, long long before);

    // The latest time stamp among the pictures left out since the last flush.
    std::optional<std::int64_t> skipped_to() const { return skipped_to_; }
    // True if the time stamps show that a picture could be mistaken for another with some left out: seek again in full.
    bool doubtful(const AVFrame& picture) const {
        return skipped_to_ && (untimed_ || picture.best_effort_timestamp != picture.pts);
    }
    void flushed() { skipped_to_.reset(); }
    // Decodes every picture of this video from now on.
    void give_up() { decoded_in_full_.reset(); }

private:
    // How many pictures right before the one asked for are always decoded; nullopt: all of them.
    std::optional<long long> decoded_in_full_;
    std::optional<HevcOneSubLayer> hevc_;
    std::optional<std::int64_t> skipped_to_;
    bool untimed_ = false;  // A packet without a time stamp has come.
};

}  // namespace vml::app

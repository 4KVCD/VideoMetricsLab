// Decides which unreferenced frames Video Compare can skip between a keyframe and the seek target.
#pragma once

#include <cstdint>
#include <optional>

#include "ffmpeg_api.h"
#include "software/hevc_sub_layers.h"

namespace vml::app {

// Unreferenced frames between a seek keyframe and the target frame can be skipped safely.
// Supported for H.264 (always) and single-sublayer HEVC; all other codecs decode every frame.
class SeekSkipping {
public:
    explicit SeekSkipping(const AVCodecParameters& video);

    // Returns the FFmpeg discard level for `packet`, located `before` frames before the target
    // (<= 0 means at or after the target frame).
    AVDiscard discard_for(const AVPacket& packet, long long before);

    // Latest timestamp among frames skipped since the last decoder flush.
    std::optional<std::int64_t> skipped_to() const { return skipped_to_; }
    // True if missing or mismatched timestamps make frame identity uncertain after skipping, requiring a full seek.
    bool doubtful(const AVFrame& picture) const {
        return skipped_to_ && (untimed_ || picture.best_effort_timestamp != picture.pts);
    }
    void flushed() { skipped_to_.reset(); }
    // Disables frame skipping for the remainder of this video.
    void give_up() { decoded_in_full_.reset(); }

private:
    // Number of frames immediately before the target that must always be decoded (nullopt = decode all).
    std::optional<long long> decoded_in_full_;
    std::optional<HevcOneSubLayer> hevc_;
    std::optional<std::int64_t> skipped_to_;
    bool untimed_ = false;  // True if any packet lacked a timestamp.
};

}  // namespace vml::app

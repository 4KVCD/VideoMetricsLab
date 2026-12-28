// Video identity keys shared by Video Compare's native and FFmpeg players.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "vml/frame_extract.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"

namespace vml::app {

// Test video index in the series, or source decoder key (from source_key()).
using VideoKey = std::variant<int, std::string>;

// Build a deduplication key for the source decoder: path alone when decoded at
// native size, or path + crop + target size when downscaled on decode.
inline VideoKey source_key(const FrameComparison& source, const std::optional<Size>& made) {
    std::string key = platform::path_text(source.source_info.path);
    if (made) {
        const std::optional<CropBox>& crop = source.source_crop;
        key += "|" +
               (crop ? std::to_string(crop->w) + "," + std::to_string(crop->h) + "," + std::to_string(crop->x) + "," +
                           std::to_string(crop->y)
                     : std::string("none")) +
               "|" + std::to_string(made->first) + "x" + std::to_string(made->second);
    }
    return key;
}

struct WantedVideo {
    VideoKey key;
    FrameComparison comparison;
    FrameSide side;
};

// Both players start the visible pair before the neighbors. Keep decoder
// timestamps on the source clock even when the test rates differ slightly.
inline void plan_videos(std::vector<WantedVideo>& desired, WantedVideo source,
                        const std::vector<FrameComparison>& series, int selected, int width) {
    const auto indices = neighbour_indices(static_cast<int>(series.size()), selected, width);
    desired.clear();
    desired.reserve(1 + indices.size());
    desired.push_back(std::move(source));
    for (int index : indices) {
        desired.push_back({index, series[static_cast<std::size_t>(index)], FrameSide::distorted});
        desired.back().comparison.fps = desired.front().comparison.fps;
    }
}

inline std::span<const WantedVideo> ready_videos(std::span<const WantedVideo> desired, bool presented) {
    return presented || desired.size() <= 2 ? desired : desired.first(2);
}

}  // namespace vml::app

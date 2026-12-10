// How Video Compare's two players (native_pool.h, video_compare_view.h) name
// the videos they play, and what is to be decoded of each.
#pragma once

#include <optional>
#include <string>
#include <variant>

#include "vml/frame_extract.h"
#include "vml/platform/system.h"

namespace vml::app {

// A test video by its place in the series, or the source by what its decoder
// makes of it (source_key).
using VideoKey = std::variant<int, std::string>;

// `made`: the size the source is decoded at, cropped first; nothing for its
// own, which pairs with other crops share.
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

// A video to be decoded: `comparison`'s `side`.
struct WantedVideo {
    VideoKey key;
    FrameComparison comparison;
    FrameSide side;
};

}  // namespace vml::app

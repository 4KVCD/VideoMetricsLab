// Video identity keys shared by Video Compare's native and FFmpeg players.
#pragma once

#include <optional>
#include <string>
#include <variant>

#include "vml/frame_extract.h"
#include "vml/platform/system.h"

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

}  // namespace vml::app

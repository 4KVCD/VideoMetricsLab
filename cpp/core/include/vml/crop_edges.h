// Pure manual crop-edge parsing, formatting, and box conversion helpers.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "vml/video.h"

namespace vml {

// File name storing cached black-bar detection answers inside the saved-results folder.
inline constexpr std::string_view black_bars_file = "black_bars.json";

// Thrown when a user-supplied crop cannot be applied to a video (box_from_edges).
struct CropEntryError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// Converts manual `edges` into a CropBox for `video` (using scaled_to if set),
// returning std::nullopt if nothing is cropped. Throws CropEntryError naming `which`.
std::optional<CropBox> box_from_edges(const CropEdges& edges, const VideoInfo& video, std::string_view which);

// Converts a CropBox back into per-edge margins (rounded down to even) for `video`.
CropEdges edges_of_box(const CropBox& box, const VideoInfo& video);

// Parses CLI crop syntax "top:bottom:left:right" (HandBrake order) into
// non-negative integers, or std::nullopt if invalid.
std::optional<CropEdges> parse_crop_edges(std::string_view text);

// Formats CropEdges as "top:bottom:left:right" (e.g., "22:22:0:0").
std::string crop_edges_text(const CropEdges& edges);

}  // namespace vml

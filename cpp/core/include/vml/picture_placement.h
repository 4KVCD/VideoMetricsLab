// Content-based picture placement when black-bar boxes alone are ambiguous
// (issues #18 and #20): generates candidate source crop boxes for encodes with
// thin kept borders, slight over-crops, or shifted crops, and selects the best
// match by comparing decoded luma frames (place_shown).
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "vml/black_bars_rule.h"
#include "vml/video.h"

namespace vml {

// Maximum kept dark border (2 px, even-aligned for 4:2:0) tolerated outside source_box.
inline constexpr int thin_edge = 2;

// Maximum lines an encode may crop into the active picture per axis for search.
inline constexpr int deepest_cut = 32;

// Minimum aspect-ratio scaling mismatch (in test pixels) between `width` x `height`
// and `test_width` x `test_height` over all uniform scale factors (<= 1 for even rounding).
double shape_error(double width, double height, int test_width, int test_height);

// Candidate even-aligned source boxes for an unscaled pre-cropped test picture
// (exact match, grown by up to thin_edge, or inset up to deepest_cut inside source_box).
std::vector<CropBox> unscaled_places(int source_width, int source_height, int test_width, int test_height,
                                     const CropBox& source_box, const CropBox& test_picture);

// Candidate shifted source boxes when an encode has the exact size of
// `source_box` but may be offset by up to `deepest_cut` lines (e.g., mistyped
// crop offset). `source_box` itself is returned first.
std::vector<CropBox> shifted_places(int source_width, int source_height, int test_width, int test_height,
                                    const CropBox& source_box, const CropBox& test_picture);

// Lines of source bars kept and source picture lost when an unscaled encode was
// cropped off-center by more than `thin_edge` lines (std::nullopt otherwise).
struct PictureShift {
    BarEdges kept;    // source bar lines included inside the test frame
    BarEdges lacked;  // source picture lines excluded from the test frame
    bool operator==(const PictureShift&) const = default;
};
std::optional<PictureShift> picture_shift(const CropBox& source_box, const CropBox& source_crop,
                                          const CropBox& test_crop, int test_width, int test_height);

// Candidate source boxes for a scaled test frame when source bars may include
// a thin kept edge or sub-pixel bars (geometry-only default is returned first).
std::vector<CropBox> scaled_places(int source_width, int source_height, int test_width, int test_height,
                                   const CropBox& source_box);

// Picks the index in `places` whose luma best matches `test_crop` across
// paired frames (`source`, `test`), requiring a clear margin over the runner-up.
// When `box_unless_each_shows` is true, moving off `places[0]` requires >= 2
// detailed frames that unanimously favor the same shifted candidate.
std::optional<std::size_t> place_shown(const std::vector<LumaPicture>& source, const std::vector<LumaPicture>& test,
                                       const CropBox& test_crop, const std::vector<CropBox>& places,
                                       bool box_unless_each_shows = false);

}  // namespace vml

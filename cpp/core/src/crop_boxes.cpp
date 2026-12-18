// Crop-box arithmetic (crop_detect.h): intersecting boxes on a shared grid,
// converting between boxes and edge counts, and parsing/formatting edge text.
#include "vml/crop_detect.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string_view>
#include <tuple>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/option_values.h"
#include "vml/picture_placement.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Max denominator q of source/test ratio p/q for exact grid alignment (snaps
// test edges to multiples of 2*q <= 32 pixels; coarser grids would over-crop).
constexpr int largest_grid_denominator = 16;

// Maps fractional edges onto a shared grid when source/test has the same
// rational ratio p/q (q <= largest_grid_denominator) on both axes. Snaps test
// edges inward to multiples of 2*q so both boxes stay even (4:2:0) and scale
// row-for-row without 1-row rounding drift (e.g. 3840x2160 vs 2560x1440).
std::optional<std::pair<CropBox, CropBox>> shared_on_one_grid(int source_width, int source_height, int test_width,
                                                              int test_height, double left, double top, double right,
                                                              double bottom) {
    if (static_cast<long long>(source_width) * test_height != static_cast<long long>(source_height) * test_width) {
        return std::nullopt;
    }
    const int common = std::gcd(source_width, test_width);
    const int p = source_width / common;
    const int q = test_width / common;
    if (q > largest_grid_denominator) {
        return std::nullopt;
    }
    const int step = 2 * q;
    const auto inward_up = [step](double fraction, int size) {
        return static_cast<int>(std::ceil(fraction * size / step - 1e-6)) * step;
    };
    const auto inward_down = [step](double fraction, int size) {
        return static_cast<int>(std::floor(fraction * size / step + 1e-6)) * step;
    };
    const int x = inward_up(left, test_width);
    const int y = inward_up(top, test_height);
    const CropBox test{inward_down(right, test_width) - x, inward_down(bottom, test_height) - y, x, y};
    const auto scaled = [p, q](int samples) { return samples / q * p; };  // exact: multiples of 2q
    return std::pair(CropBox{scaled(test.w), scaled(test.h), scaled(test.x), scaled(test.y)}, test);
}

// Returns true when the test video is an unscaled crop of the source (smaller
// frame, identical detected picture size, offset within the trimmed margin).
// Prevents common_picture from treating e.g. 1920x1078 as a scaled 1920x1080
// frame (issue #18). Same-size pairs return false so minor detection diffs
// still intersect normally.
bool cropped_when_encoded(int source_width, int source_height, int test_width, int test_height,
                          const CropBox& source_box, const CropBox& test_box) {
    const bool smaller = test_width <= source_width && test_height <= source_height &&
                         (test_width < source_width || test_height < source_height);
    if (!smaller || source_box.w != test_box.w || source_box.h != test_box.h) {
        return false;
    }
    // Lines trimmed from source's left/top must not exceed total trimmed per axis.
    const int cut_left = source_box.x - test_box.x;
    const int cut_top = source_box.y - test_box.y;
    return cut_left >= 0 && cut_left <= source_width - test_width && cut_top >= 0 &&
           cut_top <= source_height - test_height;
}

// Expands `source_box` by up to `thin_edge` pixels per side when the test frame
// matches that slightly wider unscaled box (e.g. a 1920x816 encode alongside a
// 1918x816 detected box where the encoder kept a 1-2px dark edge, issue #20).
// Returns nullopt if no axis grows or if expansion direction is ambiguous.
std::optional<CropBox> box_grown_to_the_test(int source_width, int source_height, int test_width, int test_height,
                                             const CropBox& source_box) {
    struct Span {
        int start, size;
    };
    // Grows one axis span to `test_size` if unambiguous and within `thin_edge`.
    const auto grown = [](int frame_size, int test_size, int start, int size) -> std::optional<Span> {
        if (test_size == size) {
            return Span{start, size};
        }
        if (test_size < size || test_size > frame_size) {
            return std::nullopt;
        }
        const int end = start + size;
        int new_start = -1;
        if (test_size == frame_size || start == 0) {
            new_start = 0;
        } else if (end == frame_size) {
            new_start = frame_size - test_size;
        }
        if (new_start < 0 || start - new_start > thin_edge || new_start + test_size - end > thin_edge) {
            return std::nullopt;
        }
        return Span{new_start, test_size};
    };
    const std::optional<Span> across = grown(source_width, test_width, source_box.x, source_box.w);
    const std::optional<Span> down = grown(source_height, test_height, source_box.y, source_box.h);
    const bool grows = across && down && (across->size != source_box.w || down->size != source_box.h);
    if (!grows || (test_width == source_width && test_height == source_height)) {
        return std::nullopt;
    }
    return CropBox{across->size, down->size, across->start, down->start};
}

// Returns the source box if the test frame's aspect ratio clearly matches the
// cropped source box (e.g. bars trimmed before scaling) rather than the full
// source frame within even-pixel rounding. Returns nullopt when full-frame
// scaling already explains the test dimensions within 1 pixel.
std::optional<CropBox> source_box_the_test_shows(int source_width, int source_height, int test_width,
                                                 int test_height, const CropBox& source_box) {
    if (source_box.is_noop(source_width, source_height) || source_box.w <= 0 || source_box.h <= 0) {
        return std::nullopt;
    }
    if (const std::optional<CropBox> grown =
            box_grown_to_the_test(source_width, source_height, test_width, test_height, source_box)) {
        return grown;
    }
    constexpr double whole_frame_rounding = 1.0;  // full-frame scale even-rounding tolerance
    constexpr double box_rounding = 2.0;          // cropped-box scale tolerance (+1 px margin)
    const double frame_error = shape_error(source_width, source_height, test_width, test_height);
    const double box_error = shape_error(source_box.w, source_box.h, test_width, test_height);
    if (frame_error <= whole_frame_rounding || box_error > box_rounding || box_error >= frame_error) {
        return std::nullopt;
    }
    return source_box;
}

// Fallback for non-rational size ratios: rounds the smaller video's edges
// inward to even pixels, then scales those edges to the larger video's nearest
// even pixels (clamped inward) so both boxes stay aligned within 1 pixel.
std::pair<CropBox, CropBox> shared_by_rounding(int source_width, int source_height, int test_width,
                                               int test_height, double left, double top, double right,
                                               double bottom) {
    struct Span {
        int start, end;
    };
    // Maps fractional [from, to] to even pixel bounds inside `size` (4:2:0).
    const auto inward = [](double from, double to, int size) {
        int start = static_cast<int>(std::ceil(from * size - 1e-6));
        int end = static_cast<int>(std::floor(to * size + 1e-6));
        start += start & 1;
        end -= end & 1;
        return Span{start, end};
    };
    // Computes matched even spans for one axis (source, test).
    const auto axis = [&inward](int source_size, int test_size, double from, double to) {
        const bool test_smaller = test_size <= source_size;
        const int smaller = test_smaller ? test_size : source_size;
        const int larger = test_smaller ? source_size : test_size;
        const Span rounded = inward(from, to, smaller);
        const Span bounds = inward(from, to, larger);
        const auto scaled = [smaller, larger](int edge) {
            return 2 * static_cast<int>(std::lround(static_cast<double>(edge) * larger / smaller / 2));
        };
        const Span derived{std::max(scaled(rounded.start), bounds.start), std::min(scaled(rounded.end), bounds.end)};
        return test_smaller ? std::pair(derived, rounded) : std::pair(rounded, derived);
    };
    const auto [source_x, test_x] = axis(source_width, test_width, left, right);
    const auto [source_y, test_y] = axis(source_height, test_height, top, bottom);
    return {CropBox{source_x.end - source_x.start, source_y.end - source_y.start, source_x.start, source_y.start},
            CropBox{test_x.end - test_x.start, test_y.end - test_y.start, test_x.start, test_y.start}};
}

}  // namespace

namespace crop_parts {

// Intersects `source_crop` and `test_crop` assuming the test frame corresponds
// to sub-rectangle `shown` of the source frame. Returns nullopt if disjoint.
std::optional<std::pair<CropBox, CropBox>> shared_within(const CropBox& source_crop, const CropBox& test_crop,
                                                         int test_width, int test_height, const CropBox& shown) {
    // Normalize both boxes to [0, 1] fractions of the region each video displays.
    struct Edges {
        double left, top, right, bottom;
    };
    const auto edges = [](const CropBox& box, const CropBox& within) {
        return Edges{static_cast<double>(box.x - within.x) / within.w, static_cast<double>(box.y - within.y) / within.h,
                     static_cast<double>(box.x - within.x + box.w) / within.w,
                     static_cast<double>(box.y - within.y + box.h) / within.h};
    };
    const Edges s = edges(source_crop, shown);
    const Edges d = edges(test_crop, CropBox{test_width, test_height, 0, 0});
    const double left = std::max(s.left, d.left);
    const double top = std::max(s.top, d.top);
    const double right = std::min(s.right, d.right);
    const double bottom = std::min(s.bottom, d.bottom);
    if (right <= left || bottom <= top) {
        return std::nullopt;
    }
    // Convert shared fractional bounds back to even pixels (4:2:0), then offset
    // the source box back into full source-frame coordinates.
    const auto positive = [](const CropBox& box) { return box.w > 0 && box.h > 0; };
    const std::optional<std::pair<CropBox, CropBox>> on_grid =
        shared_on_one_grid(shown.w, shown.h, test_width, test_height, left, top, right, bottom);
    auto [shared_source, shared_test] =
        on_grid && positive(on_grid->first) && positive(on_grid->second)
            ? *on_grid
            : shared_by_rounding(shown.w, shown.h, test_width, test_height, left, top, right, bottom);
    if (!positive(shared_source) || !positive(shared_test)) {
        return std::nullopt;
    }
    shared_source.x += shown.x;
    shared_source.y += shown.y;
    return std::pair(shared_source, shared_test);
}

}  // namespace crop_parts

using crop_parts::shared_within;

std::pair<std::optional<CropBox>, std::optional<CropBox>> common_picture(const VideoInfo& source,
                                                                         const VideoInfo& distorted,
                                                                         std::optional<CropBox> source_crop,
                                                                         std::optional<CropBox> distorted_crop) {
    const auto kept = std::make_pair(source_crop, distorted_crop);
    if (!source_crop || !distorted_crop) {
        return kept;
    }
    const auto [source_width, source_height] = source.frame_size();
    const auto [distorted_width, distorted_height] = distorted.frame_size();
    if (std::min({source_width, source_height, distorted_width, distorted_height}) <= 0) {
        return kept;
    }
    if (cropped_when_encoded(source_width, source_height, distorted_width, distorted_height, *source_crop,
                             *distorted_crop)) {
        return kept;
    }
    // Determine which source region the test frame covers: the detected source
    // box if the encode cropped to it, otherwise the full source frame (provided
    // horizontal and vertical scale factors agree within 0.5%).
    const std::optional<CropBox> box_shown = source_box_the_test_shows(source_width, source_height, distorted_width,
                                                                       distorted_height, *source_crop);
    if (!box_shown) {
        const double across = static_cast<double>(source_width) / distorted_width;
        const double down = static_cast<double>(source_height) / distorted_height;
        if (std::abs(across - down) > 0.005 * std::max(across, down)) {
            return kept;
        }
    }
    const std::optional<std::pair<CropBox, CropBox>> shared =
        shared_within(*source_crop, *distorted_crop, distorted_width, distorted_height,
                      box_shown.value_or(CropBox{source_width, source_height, 0, 0}));
    return shared ? std::pair(std::optional(shared->first), std::optional(shared->second)) : kept;
}

std::optional<CropBox> test_crop_beside_source_box(const CropBox& source_box, const VideoInfo& test) {
    const auto [width, height] = test.frame_size();
    const int extra_width = width - source_box.w;
    const int extra_height = height - source_box.h;
    const bool only_the_odd_line = (extra_width == 0 || extra_width == 1) && (extra_height == 0 || extra_height == 1);
    if (!only_the_odd_line || (extra_width == 0 && extra_height == 0)) {
        return std::nullopt;
    }
    return CropBox{source_box.w, source_box.h, 0, 0};
}

std::optional<CropBox> box_from_edges(const CropEdges& edges, const VideoInfo& video, std::string_view which) {
    const auto [width, height] = video.frame_size();
    constexpr int smallest_side = 16;
    if (edges.none()) {
        // With zero edges, still trim a trailing odd pixel row/column to keep
        // even dimensions (consistent with manual/detected crops) if >= 16x16.
        const CropBox even{width & ~1, height & ~1, 0, 0};
        const bool cuttable = even.w >= smallest_side && even.h >= smallest_side;
        return cuttable && !even.is_noop(width, height) ? std::optional(even) : std::nullopt;
    }
    const std::string entered = crop_edges_text(edges);
    for (const int lines : {edges.top, edges.bottom, edges.left, edges.right}) {
        if (lines < 0 || lines % 2 != 0) {
            throw CropEntryError("The crop entered for " + std::string(which) + " (top:bottom:left:right " + entered +
                                 ") must be even numbers of lines: 4:2:0 video keeps its color in pairs of lines.");
        }
    }
    const int w = (width - edges.left - edges.right) & ~1;
    const int h = (height - edges.top - edges.bottom) & ~1;
    if (w < smallest_side || h < smallest_side) {
        throw CropEntryError("The crop entered for " + std::string(which) + " (top:bottom:left:right " + entered +
                             ") leaves less than 16x16 of its " + std::to_string(width) + "x" +
                             std::to_string(height) + " picture.");
    }
    return CropBox{w, h, edges.left, edges.top};
}

CropEdges edges_of_box(const CropBox& box, const VideoInfo& video) {
    const auto [width, height] = video.frame_size();
    const auto even_down = [](int lines) { return std::max(0, lines) & ~1; };
    return {even_down(box.y), even_down(height - box.y - box.h), even_down(box.x), even_down(width - box.x - box.w)};
}

std::string crop_edges_text(const CropEdges& edges) {
    return std::to_string(edges.top) + ":" + std::to_string(edges.bottom) + ":" + std::to_string(edges.left) + ":" +
           std::to_string(edges.right);
}

std::optional<CropEdges> parse_crop_edges(std::string_view text) {
    std::vector<int> lines;
    while (true) {
        const std::size_t colon = text.find(':');
        const std::optional<long long> number = python_int(text.substr(0, colon));
        if (!number || *number < crop_edge_range.min || *number > crop_edge_range.max) {
            return std::nullopt;
        }
        lines.push_back(static_cast<int>(*number));
        if (colon == std::string_view::npos) {
            break;
        }
        text.remove_prefix(colon + 1);
    }
    if (lines.size() != 4) {
        return std::nullopt;
    }
    return CropEdges{lines[0], lines[1], lines[2], lines[3]};
}

}  // namespace vml

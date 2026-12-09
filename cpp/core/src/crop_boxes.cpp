// The black bars' boxes (crop_detect.h): the picture two videos share on
// one grid, a crop box from its edges and back, and the edges as text.
#include "vml/crop_detect.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <regex>
#include <semaphore>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/app_decoders.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/black_bars_rule.h"
#include "vml/colour.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/hevc.h"
#include "vml/joining_thread.h"
#include "vml/number_format.h"
#include "vml/option_values.h"
#include "vml/picture_placement.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"

namespace vml {

namespace {

// The largest q of the sizes' ratio p/q for which common_picture lines the
// boxes up on one grid: the test video's edges then every 2 x 16 samples at
// most. A coarser grid could cut too much picture from each edge.
constexpr int largest_grid_denominator = 16;

// The shared picture (edges as fractions of the frame) as one box in each
// video, the source's exactly the test video's scaled by the sizes' ratio,
// when that ratio is one fraction p/q across and down (source/test, in lowest
// terms, q at most largest_grid_denominator): the edges rounded inward to the test
// video's multiples of 2q, so that both boxes' edges fall on even samples
// (4:2:0) and the test box scaled to the source's size covers its picture
// row for row. Each box rounded on its own may be a row apart once scaled
// (3840x2160 against 2560x1440: rows 68 and 46, which is 69). Nothing for other
// ratios.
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
    const auto scaled = [p, q](int samples) { return samples / q * p; };  // exact: samples are multiples of 2q
    return std::pair(CropBox{scaled(test.w), scaled(test.h), scaled(test.x), scaled(test.y)}, test);
}

// Whether the test video is the source cut when it was encoded (HandBrake's
// crop, FFmpeg's crop filter), not scaled: a smaller frame whose box is the
// source's box at the same size, at the place the lines cut put it. Only
// lines outside the source's picture were cut, so each box is the same
// picture as detected. Its frame can be a fraction of a percent from the
// source's in shape (1920x1080 cut to 1920x1078), which common_picture would
// otherwise read as the source scaled, cutting rows off the test (issue #18).
// Frames of one size are not: there the boxes' small differences are
// detection's, and the picture both show is cut from both.
bool cropped_when_encoded(int source_width, int source_height, int test_width, int test_height,
                          const CropBox& source_box, const CropBox& test_box) {
    const bool smaller = test_width <= source_width && test_height <= source_height &&
                         (test_width < source_width || test_height < source_height);
    if (!smaller || source_box.w != test_box.w || source_box.h != test_box.h) {
        return false;
    }
    // The lines cut from the source's left and top: at most what was cut in all
    const int cut_left = source_box.x - test_box.x;
    const int cut_top = source_box.y - test_box.y;
    return cut_left >= 0 && cut_left <= source_width - test_width && cut_top >= 0 &&
           cut_top <= source_height - test_height;
}

// The source's box grown by the thin edges an encode cut to the bars kept,
// where the test's frame is that box at the same size (issue #20: a 1-column
// dark edge at the source's right, found on most previews and so cut 2
// columns wide, which the encoder did not cut: a 1920x816 encode beside a
// 1918x816 box). On each axis the test's frame is the box's size, or larger
// by at most 2 samples on each side the box grows by, placed one way only:
// the test as wide as the source's frame, or the box at one edge of it so
// that it grows to the other. Nothing where no axis grows, or one could grow
// either way (a box between bars on both sides).
std::optional<CropBox> box_grown_to_the_test(int source_width, int source_height, int test_width, int test_height,
                                             const CropBox& source_box) {
    struct Span {
        int start, size;
    };
    // One axis: the box's span grown to `test_size`, or nothing.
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

// The source's box, when the test video's frame shows it whole: an encode
// cut to the source's bars when it was made, then scaled or not (3840x2160
// with 2-row bars to 1920x1078; 1920x800 out of a letterboxed 1920x1080).
// Its frame is then within even rounding of the box's shape (with a sample
// to spare) and nearer it than the source frame's. Nothing where the
// source's frame explains the test's to within a sample, as every
// whole-frame scale rounded to even does: bars so thin that cutting them
// moves the frame by less than a sample cannot be told from no cut (720x404
// is 1920x1080 or 1920x1076 at 720 wide), and are read as the whole frame
// scaled, as before.
std::optional<CropBox> source_box_the_test_shows(int source_width, int source_height, int test_width,
                                                 int test_height, const CropBox& source_box) {
    if (source_box.is_noop(source_width, source_height) || source_box.w <= 0 || source_box.h <= 0) {
        return std::nullopt;
    }
    if (const std::optional<CropBox> grown =
            box_grown_to_the_test(source_width, source_height, test_width, test_height, source_box)) {
        return grown;
    }
    constexpr double whole_frame_rounding = 1.0;  // a whole frame scaled, its size rounded to even samples
    constexpr double box_rounding = 2.0;          // the box scaled and rounded so, with a sample to spare
    const double frame_error = shape_error(source_width, source_height, test_width, test_height);
    const double box_error = shape_error(source_box.w, source_box.h, test_width, test_height);
    if (frame_error <= whole_frame_rounding || box_error > box_rounding || box_error >= frame_error) {
        return std::nullopt;
    }
    return source_box;
}

// The shared picture (edges as fractions of each frame) as one box in each
// video, when the sizes are not one fraction apart (shared_on_one_grid): on
// each axis, the video with fewer samples has it rounded inward to even
// samples, and the other's edges are those scaled to its size, to the
// nearest even sample, kept inside the picture. Both boxes then show the
// same rows, to within a sample of the larger video. Each box rounded inward
// on its own could leave the smaller video's picture several of the larger's
// rows short (1920x1080 against 854x480: the test's rows 64-416 are the
// source's 144-936, against its box's 140-940, a shape 1 % off).
std::pair<CropBox, CropBox> shared_by_rounding(int source_width, int source_height, int test_width,
                                               int test_height, double left, double top, double right,
                                               double bottom) {
    struct Span {
        int start, end;
    };
    // The picture's samples from `from` to `to` (fractions) of `size`, rounded inward to even samples (4:2:0).
    const auto inward = [](double from, double to, int size) {
        int start = static_cast<int>(std::ceil(from * size - 1e-6));
        int end = static_cast<int>(std::floor(to * size + 1e-6));
        start += start & 1;
        end -= end & 1;
        return Span{start, end};
    };
    // One axis: the source's span and the test video's.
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

// The picture both videos show, as one box in each, where the test video's
// frame shows the part `shown` of the source's frame (its whole frame, or
// the part it was cut to when it was made, then scaled or not): the
// source's box (`source_crop`) and the test's (`test_crop`) met in that
// part. Nothing where they do not meet.
std::optional<std::pair<CropBox, CropBox>> shared_within(const CropBox& source_crop, const CropBox& test_crop,
                                                         int test_width, int test_height, const CropBox& shown) {
    // Each box's edges as fractions of what its video shows: the source's
    // within the part the test's frame shows, the test's within its frame.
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
    // The shared picture in each video's samples, never a row of the other's
    // bars, its edges on even samples (4:2:0); the source's within the part
    // shown, then moved to its place in the source's frame.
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
    // The part of the source the test video's frame shows: the source's box
    // where the test was cut to it when it was made, else its whole frame,
    // when the sizes are one factor apart, across and down, to within half a
    // percent (the same picture at one size or two).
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
        // Nothing entered is cut but an odd-sized frame's odd line, which every other crop entered, and every
        // detected box, leaves out too (a frame too small to cut, or of an unknown size, is left whole)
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

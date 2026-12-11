// HandBrake's rule for black bars (libhb/scan.c), reimplemented from its
// description (HandBrake is GPL-2; no code of it is here): a line is a bar
// where it is dark and even, so a bar that holds a faint picture (a packed
// alpha matte, subtitles) is kept and a bar lifted above black (a poor
// transfer's) is still found. Each sampled picture gives its edges; the
// median edge over the pictures is the answer. Pure: crop_sampling.cpp
// takes the pictures.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/video.h"

namespace vml {

// A picture's luma, 8 bits a sample, row after row.
struct LumaPicture {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> luma;
};

// How many rows (top, bottom) and columns (left, right) of bars a picture has.
struct BarEdges {
    int top = 0;
    int bottom = 0;
    int left = 0;
    int right = 0;
    bool operator==(const BarEdges&) const = default;
};

// The bars of one picture: from each edge, the lines that are dark (luma
// below 16 counted as 16, the line's mean below 32 and every sample within
// 16 of it), up to a quarter of the picture; the top and bottom from a
// hundredth of the height in, the rows before deciding only where no bar
// begins past them. Nothing for a picture with a quarter or more of bars on
// an edge (a fade, credits): it says nothing of the bars. `passed_over`,
// where given, gets the dark lines the rule left in the picture at each edge:
// the top's or bottom's first hundredth, all dark, with no bar past it (an
// encode cut a few lines off its source's picture keeps that many lines of
// the source's bars: crop_placement.cpp); none at the sides.
std::optional<BarEdges> picture_edges(const LumaPicture& picture, BarEdges* passed_over = nullptr);

// How many pictures that said something HandBrake judges a video on, at
// the fewest.
inline constexpr std::size_t fewest_judged = 3;

// What a video's box was decided from (handbrake_box), for the results file.
struct BarFindings {
    std::size_t decoded = 0;  // pictures sampled
    std::size_t judged = 0;   // of those, the ones that said something of the bars
    BarEdges median;          // each edge's median bars, before rounding
    BarEdges taken;           // the bars cut, before rounding: the median, or the smallest where the shape changes
    bool shape_changes = false;  // four or more bars ten or more lines thinner: the smallest taken
    bool too_few = false;        // too few pictures said something: the whole frame
    // Each edge's median of the dark lines the rule passed over (picture_edges), none where too few pictures said
    // something or not counted (an answer kept by a build before them)
    std::optional<BarEdges> passed_over;
    bool operator==(const BarFindings&) const = default;
};

// The box that cuts the bars `counted` found (picture_edges of the pictures
// that said something), of `decoded` pictures sampled from a video
// `width` x `height`: each edge's median, or its smallest where one edge has
// four or more bars ten or more lines thinner than its median (the video
// changes shape: no picture is cut); each edge rounded up to even, as
// HandBrake's EVEN() rounds it, the box's size down to even.
// The whole frame where fewer than fewest_judged pictures (or than
// `decoded`, for a video too short to give them) said something.
// `findings`, where given, gets what the box was decided from, with the
// median of `passed_over` (each counted picture's, in the same order) where
// given.
CropBox handbrake_box(const std::vector<BarEdges>& counted, std::size_t decoded, int width, int height,
                      BarFindings* findings = nullptr, const std::vector<BarEdges>* passed_over = nullptr);

// Pictures read from FFmpeg's yuv4mpegpipe of luma alone (extractplanes=y
// gives it in its own depth: Cmono at 8 bits, Cmono9, Cmono10, Cmono12 or
// Cmono16 deeper), each as 8 bits: a deeper sample shifted down to 8 bits,
// which for Cmono16 made by format=gray16le from any depth is its high byte.
// `read` gives up to the asked bytes of the stream, 0 at its end.
class Y4mLumaReader {
public:
    explicit Y4mLumaReader(std::function<std::size_t(void*, std::size_t)> read);
    // The next picture, or nothing at the stream's end. Throws
    // std::runtime_error for a stream that is not mono Y4M of one of those
    // depths, or that ends inside a picture.
    std::optional<LumaPicture> next();

private:
    std::string line(bool at_start);
    void read_all(std::uint8_t* into, std::size_t bytes);
    std::function<std::size_t(void*, std::size_t)> read_;
    std::vector<std::uint8_t> words_;  // a deeper picture's samples as read
    int width_ = 0;
    int height_ = 0;
    int depth_ = 0;
    bool header_read_ = false;
};

}  // namespace vml

// Stills: PNGs of the frames a run found worst, so that a person can look at
// an automated run's failures without opening the window (the command line's
// --stills). For each frame, the reference's and the test video's pictures as
// the run compared them (cropped and scaled, HDR mapped to SDR as Video
// Compare's Export frame as PNG makes them: frame_extract.h) and the two side
// by side.
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/results.h"
#include "vml/weak_frames.h"

namespace vml {

// A frame to make stills of: where, and why (the metrics whose worst dips
// it is the worst frame of, or the weak segment it is the worst frame of).
struct StillFrame {
    int frame = 0;
    double time = 0.0;
    std::string from;                  // "worst" or "segment"
    std::vector<std::string> metrics;  // the metrics that chose it, in the app's order
    std::optional<double> score;       // the first of them's score there
    std::optional<int> segment;        // for "segment": its index in weak_segments' list
};

// A frame's stills, as written: the reference's, the test
// video's, and the two side by side.
struct VideoStill {
    StillFrame frame;
    std::filesystem::path reference;
    std::filesystem::path test;
    std::filesystem::path side_by_side;
};

// The frames of `result` to make stills of, in frame order:
// - "worst": each metric's `count` worst dips (worst_frames, as --worst lists
//   them), a frame two metrics chose once;
// - "segment": the worst frame of each of the `count` weakest of the weak
//   segments `rules` find (by the first condition's metric that has scores:
//   its lowest score in the segment, or highest for a '>' condition).
std::vector<StillFrame> still_frames(const ComparisonResult& result, const std::string& from, std::size_t count,
                                     const SegmentRules& rules);

// The stills of `frames` of `result`'s videos, made with `ffmpeg`, written to
// `folder` (which exists) as <file_stem>.frame<NNNNNN>.reference.png,
// .test.png and .side-by-side.png, the names not already in `reserved` (which
// gets them); each frame's added to `stills` as it is written. Throws
// std::runtime_error at the first that cannot be made or written (the video
// gone, FFmpeg's error), those before it kept.
void write_video_stills(const ComparisonResult& result, const std::string& file_stem, const std::string& ffmpeg,
                        const std::vector<StillFrame>& frames, const std::filesystem::path& folder,
                        std::set<std::filesystem::path>& reserved, std::vector<VideoStill>& stills);

// A video's stills as the results' JSON has them ("stills").
nlohmann::ordered_json stills_json(const std::vector<VideoStill>& stills);

}  // namespace vml

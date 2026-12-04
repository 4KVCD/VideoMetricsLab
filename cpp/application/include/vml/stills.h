// Stills: PNGs of the frames a run found worst, so that a person can look at
// an automated run's failures without opening the window (the command line's
// --stills). For each frame, the reference's and the test video's pictures as
// the run compared them (cropped and scaled, HDR mapped to SDR as Video
// Compare's Export frame as PNG makes them: frame_extract.h) and the two side
// by side.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/frame_extract.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/weak_frames.h"

namespace vml {

// A pair to save stills of without a run (vml-cli stills; Video Compare's
// Frame pairs at times... shows a pair the Videos tab has read): its two
// files, how black bars are cut (as compare's), and how it is lined up:
// the leads given, else by content where the lengths differ and `align`
// (check_pair_alignment, with its saved results as the saved scores'
// folder says), else from both starts.
struct UnscoredPairRequest {
    std::string ffmpeg;
    std::string ffprobe;
    std::filesystem::path reference;
    std::filesystem::path test;
    CropMode crops = CropMode::automatic;
    bool align = true;
    bool whole_reads = true;  // PairAlignmentRequest::whole_reads (Settings::align_whole_video)
    std::optional<long long> source_lead;  // either given: no alignment check, as compare's
    std::optional<long long> test_lead;
    std::filesystem::path saved_folder;
    bool read_saved = true;
    bool save = true;
};

// A video of the pair that could not be read (its probe's error).
class PairNotRead : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The pair as Video Compare shows it: both videos read (each as the other's
// colours where untagged: read_with_shared_colours), the reference scaled to
// the test video's size, each video's lead, the frames it offers
// (whole_video_frames). Its black bars are not looked for yet
// (find_black_bars, which decodes the videos). `say` gets what the
// alignment check says. Throws PairNotRead; std::invalid_argument where the
// leads given leave no frames to pair; WholeReadNeeded where only reading a
// video whole, which `whole_reads` turns off, would line them up; and
// std::runtime_error for a pair whose frames can't be paired, or that
// doesn't line up (its message says why).
FrameComparison unscored_pair(const UnscoredPairRequest& request,
                              const std::function<void(const std::string&)>& say = {});

// `comparison`'s black bars as compare cuts them for `crops`: each file's
// own (none where it has no steady bars, or can't be sampled, as Video
// Compare shows it whole), then the boxes the pair compares.
void find_black_bars(FrameComparison& comparison, const std::string& ffmpeg, CropMode crops);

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

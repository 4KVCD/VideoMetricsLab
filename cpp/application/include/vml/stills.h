// PNG frame-pair extraction for CLI `--stills` and `stills`, matching Video
// Compare's cropped/scaled, HDR-to-SDR tone-mapped export (frame_extract.h).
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
#include "vml/results.h"
#include "vml/weak_frames.h"

namespace vml {

// Request to prepare an unscored pair for still extraction (CLI `stills`).
// Uses explicit leads if provided, otherwise auto-aligns differing durations
// when `align` is true, else pairs from frame 0.
struct UnscoredPairRequest {
    std::string ffmpeg;
    std::string ffprobe;
    std::filesystem::path reference;
    std::filesystem::path test;
    CropMode crops = CropMode::automatic;
    bool align = true;
    bool whole_reads = true;               // Maps to Settings::align_whole_video.
    std::optional<long long> source_lead;  // Providing either lead disables auto-alignment.
    std::optional<long long> test_lead;
    std::filesystem::path saved_folder;
    bool read_saved = true;
    bool save = true;
};

// Thrown when probing either input video fails.
class PairNotRead : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Probes both videos (sharing colour tags if one is untagged), resolves leads
// and frame count, and scales the reference to the test video's size. Does not
// run black-bar detection yet (call find_black_bars()). Throws PairNotRead,
// std::invalid_argument (leads leave zero frames), WholeReadNeeded, or
// std::runtime_error (incompatible or unaligned pair).
FrameComparison unscored_pair(const UnscoredPairRequest& request,
                              const std::function<void(const std::string&)>& say = {});

// Detects and applies black-bar crop boxes to `comparison` for `crops`.
void find_black_bars(FrameComparison& comparison, const std::string& ffmpeg, CropMode crops);

// Selected frame target for still extraction.
struct StillFrame {
    int frame = 0;
    double time = 0.0;
    std::string from;                  // "worst" or "segment".
    std::vector<std::string> metrics;  // Metrics that selected this frame, in registry order.
    std::optional<double> score;       // Score of `metrics.front()` at this frame.
    std::optional<int> segment;        // Weak-segment index when `from == "segment"`.
};

// Output PNG paths written for a single StillFrame.
struct VideoStill {
    StillFrame frame;
    std::filesystem::path reference;
    std::filesystem::path test;
    std::filesystem::path side_by_side;
};

// Selects up to `count` frames from `result` in frame order:
// - "worst": top `count` dips per metric (deduplicated across metrics).
// - "segment": worst frame of the `count` weakest segments matching `rules`.
std::vector<StillFrame> still_frames(const ComparisonResult& result, const std::string& from, std::size_t count,
                                     const SegmentRules& rules, const SegmentEvaluation* evaluation = nullptr);

// Renders PNGs for `frames` into `folder` (`<stem>.frame<NNNNNN>.reference.png`,
// `.test.png`, `.side-by-side.png`), avoiding collisions with `reserved` and
// appending completed entries to `stills`. Throws std::runtime_error on the
// first failure (earlier stills are kept).
void write_video_stills(const ComparisonResult& result, const std::string& file_stem, const std::string& ffmpeg,
                        const std::vector<StillFrame>& frames, const std::filesystem::path& folder,
                        std::set<std::filesystem::path>& reserved, std::vector<VideoStill>& stills);

// Serializes `stills` for the results JSON `"stills"` array.
nlohmann::ordered_json stills_json(const std::vector<VideoStill>& stills);

}  // namespace vml

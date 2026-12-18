// Internal shared definitions for crop detection (crop_detect.cpp,
// crop_sampling.cpp, crop_placement.cpp, crop_boxes.cpp). Private to vml_core.
#pragma once

#include <chrono>
#include <compare>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/video.h"

namespace vml::crop_parts {

// Intersects `source_crop` and `test_crop` assuming the test frame covers
// source sub-rectangle `shown` (crop_boxes.cpp). Returns nullopt if disjoint.
std::optional<std::pair<CropBox, CropBox>> shared_within(const CropBox& source_crop, const CropBox& test_crop,
                                                         int test_width, int test_height, const CropBox& shown);

// Shared logger for all crop-detection files.
inline const app_log::Logger logger("vml.crop_detect");

using namespace std::chrono_literals;

// Cache key for a video's black-bar detection answer (file identity + sampling parameters).
struct AnswerKey {
    std::string path;
    long long size = 0;
    long long modified_ns = 0;
    double sampled_duration = 0.0;
    double limit = 0.0;
    auto operator<=>(const AnswerKey&) const = default;
};

// crop_detect.cpp helpers: cache key builder and log formatter.
std::optional<AnswerKey> answer_key(const VideoInfo& info, double sampled_duration);
std::string box_text(const CropBox& box);

// Returns the cached crop answer already in memory (loading the store at most
// once, never reloading from disk; crop_detect.cpp).
std::optional<CropAnswer> held_crop_answer(const VideoInfo& info);

// Cache key for a pair's content-based placement decision (crop_placement.cpp).
struct PlacementKey {
    AnswerKey source;
    AnswerKey test;
    std::string places;
    auto operator<=>(const PlacementKey&) const = default;
};

// Index of the chosen candidate placement, or nullopt if pictures were inconclusive.
using Placement = std::optional<std::size_t>;

// Builds a PlacementKey from both files and a digest of `places` (crop_placement.cpp).
std::optional<PlacementKey> placement_key(const VideoInfo& source, const VideoInfo& test, const CropBox& test_picture,
                                          const std::vector<CropBox>& places);

// Returns the cached placement for `key`, or claims responsibility for computing
// it (caller must call settle_placement). Waits if another caller is computing it.
std::optional<Placement> claim_placement(const PlacementKey& key, const CancelToken& cancel);

// Stores a placement decision (persisting if `lasting`), clears its in-flight
// state, and wakes waiting callers.
void settle_placement(const PlacementKey& key, const std::optional<Placement>& decided, bool lasting);

// crop_sampling.cpp: uncached black-bar detection and luma frame extraction for placement.
CropBox detect_uncached(BarFindings& findings, bool& gpu_pictures, const std::string& ffmpeg,
                        const VideoInfo& info, double sampled_duration, const CancelToken& cancel,
                        const std::optional<std::string>& gpu_decoder, const std::string& scale_algorithm);
std::vector<LumaPicture> content_pictures(const std::string& ffmpeg, const VideoInfo& info,
                                          const std::vector<double>& times, const CancelToken& cancel,
                                          const std::optional<std::string>& gpu_decoder,
                                          const std::string& scale_algorithm);

}  // namespace vml::crop_parts

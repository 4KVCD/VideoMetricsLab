// What the files of crop_detect (crop_detect.h) share: crop_detect.cpp, which
// keeps and finds videos' black bars, crop_sampling.cpp, the pictures they are
// found from, crop_placement.cpp, which places a test video's picture in its
// source, and crop_boxes.cpp, the boxes' arithmetic. Private to vml_core: in
// a namespace of its own, so that no name here meets another file's own
// helper of the same name.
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

// crop_boxes.cpp: the picture both videos show, as one box in each, where the
// test video's frame shows the part `shown` of the source's frame: the
// source's box (`source_crop`) and the test's (`test_crop`) met in that part.
// Nothing where they do not meet.
std::optional<std::pair<CropBox, CropBox>> shared_within(const CropBox& source_crop, const CropBox& test_crop,
                                                         int test_width, int test_height, const CropBox& shown);

// Black-bar detection's log, one for all its files (its name a constant: no state).
inline const app_log::Logger logger("vml.crop_detect");

using namespace std::chrono_literals;

// What an answer depends on: which bytes are in the file, and which stretch of it is sampled (not how it was decoded:
// the GPUs that decode a video give the pixels the CPU does, pick_decode).
struct AnswerKey {
    std::string path;
    long long size = 0;
    long long modified_ns = 0;
    double sampled_duration = 0.0;
    double limit = 0.0;
    auto operator<=>(const AnswerKey&) const = default;
};

// crop_detect.cpp: the key for a file, or nothing when the file cannot be
// identified (answer_key); a box for the log (box_text).
std::optional<AnswerKey> answer_key(const VideoInfo& info, double sampled_duration);
std::string box_text(const CropBox& box);

// crop_detect.cpp: the answer this process holds for a video (the store read
// once, as detect_crop reads it), never reading the store again: for callers
// that must not wait on the file.
std::optional<CropAnswer> held_crop_answer(const VideoInfo& info);

// A pair's placement (crop_placement.cpp's place_by_content), kept beside the
// boxes, in the store too: by the two files (answer_key, the whole video
// sampled) and the places weighed (crop_placement.cpp's placement_key).
struct PlacementKey {
    AnswerKey source;
    AnswerKey test;
    std::string places;
    auto operator<=>(const PlacementKey&) const = default;
};

// What a pair's pictures decided: the place shown, or none where they could not say.
using Placement = std::optional<std::size_t>;

// crop_placement.cpp: the key of a pair whose test picture (`test_picture`)
// is placed among `places` (the test's picture, their count and a digest of
// them); nothing where a file cannot be identified (then nothing is kept).
std::optional<PlacementKey> placement_key(const VideoInfo& source, const VideoInfo& test, const CropBox& test_picture,
                                          const std::vector<CropBox>& places);

// The decision kept for a pair, or nothing once this caller has been given
// the job of deciding it (then it must call settle_placement); a caller
// deciding it now is waited for. Throws Cancelled.
std::optional<Placement> claim_placement(const PlacementKey& key, const CancelToken& cancel);

// Keeps a pair's decision (`decided` none: nothing, and the next caller
// decides again), in the store where `lasting`, and wakes the callers waiting
// for it.
void settle_placement(const PlacementKey& key, const std::optional<Placement>& decided, bool lasting);

// crop_sampling.cpp: detect_crop's work, without the kept answers
// (detect_uncached); pictures of a video at `times`, none where one cannot be had
// (content_pictures).
CropBox detect_uncached(BarFindings& findings, bool& gpu_pictures, const std::string& ffmpeg,
                        const VideoInfo& info, double sampled_duration, const CancelToken& cancel,
                        const std::optional<std::string>& gpu_decoder, const std::string& scale_algorithm);
std::vector<LumaPicture> content_pictures(const std::string& ffmpeg, const VideoInfo& info,
                                          const std::vector<double>& times, const CancelToken& cancel,
                                          const std::optional<std::string>& gpu_decoder,
                                          const std::string& scale_algorithm);

}  // namespace vml::crop_parts

// Application-layer facade for black-bar detection, cache management, and crop placement.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/cancel.h"
#include "vml/crop_edges.h"
#include "vml/picture_placement.h"
#include "vml/video.h"

namespace vml::black_bars {

// True if a cached black-bar detection answer already exists for `info`.
bool has_kept_answer(const VideoInfo& info);

// Detects black bars on `info` (caching the result). Throws CropDetectError or Cancelled.
CropBox detect(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
               const std::optional<std::string>& hwaccel, const std::string& scale_algorithm);

// Clears all in-memory cached black-bar detection answers.
void forget_answers();

// Computes comparison crops from per-file detected boxes (optionally decoding frames via `ffmpeg`).
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_of_files(
    CropMode mode, const VideoInfo& source, const VideoInfo& test, const std::optional<CropBox>& source_box,
    const std::optional<CropBox>& test_box, const std::string* ffmpeg = nullptr, const CancelToken* cancel = nullptr);

// True if crops_of_files() will decode video frames for these boxes.
bool crops_need_pictures(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                         const std::optional<CropBox>& source_box, const std::optional<CropBox>& test_box);

// Computes how much the compared test picture is shifted relative to the source's detected box.
std::optional<PictureShift> compared_picture_shift(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                                                   const std::optional<CropBox>& source_crop,
                                                   const std::optional<CropBox>& test_crop);

}  // namespace vml::black_bars

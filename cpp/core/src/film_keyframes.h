// Reference-film keyframe fingerprinting for clip alignment (keyframe_places.h). Private to vml_core.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "keyframe_places.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml::alignment_parts {

// Decodes and caches cropped keyframe fingerprints for `film` at or before each
// timestamp in `times` (plus any previously cached keyframes for the same film).
// Sets `no_index` if the container lacks a keyframe index. Throws Cancelled or std::runtime_error.
KeyframePrints film_keyframes(const std::string& ffmpeg, const VideoInfo& film, const std::optional<CropBox>& crop,
                              const std::vector<double>& times, const CancelToken& cancel,
                              const std::function<void(double)>& progress);

}  // namespace vml::alignment_parts

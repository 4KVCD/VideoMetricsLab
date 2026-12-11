// A film's keyframes read as fingerprints, for the search for a clip in it (keyframe_places.h). Private to vml_core.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "keyframe_places.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml::alignment_parts {

// The keyframes of `film` (cut to `crop`) at or before each of `times`, seconds from its start, and besides them
// every one read for it before in this program: the next clip of the same film costs no reading. Decoded on the CPU,
// several at once, by the app's decoders, or each by an FFmpeg of its own where they leave that to it. no_index, and
// few or none, where the file has none to find them by. `progress` 0 to 1. Throws Cancelled, and std::runtime_error
// where nothing here decodes the film.
KeyframePrints film_keyframes(const std::string& ffmpeg, const VideoInfo& film, const std::optional<CropBox>& crop,
                              const std::vector<double>& times, const CancelToken& cancel,
                              const std::function<void(double)>& progress);

}  // namespace vml::alignment_parts

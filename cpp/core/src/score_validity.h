// Whether a saved score may still be taken: the marks of the pictures it was made
// from, the known wrong scores of earlier versions, and whose score answers a
// request. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/metric_cache.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml::cache_parts {

// What a score's metadata carries when its pair has a video of a codec the
// GPUs decode to other pictures than FFmpeg's (gpu_decodes_exactly), which
// is decoded in software now: the version of that list. Such a pair's scores
// saved without it, or with an older one, may have been made from a GPU's
// pictures, and are calculated again. Raise it when a codec joins the list.
inline constexpr const char* exact_decoding = "exact_decoding";
inline constexpr int exact_decoding_version = 1;

// What a score's metadata carries when its pair has H.264 in a lossless 4:4:4
// profile, or of no known profile (hardware_decoding.h): such a video was
// decoded to other pictures by Intel's GPUs before 550f10e, and by NVIDIA's
// before the RTX 50 series before 9f983c8, which a score does not record.
// Such a pair's scores saved without it are calculated again.
inline constexpr const char* exact_lossless_h264 = "exact_lossless_h264";
inline constexpr int exact_lossless_h264_version = 1;

// What a score's metadata carries when its pair has a video scored with its
// AV1 film grain, added as dav1d adds it, or an AV1 video whose grain is not
// known, decoded as dav1d decodes it: every route on every system does so
// from 2.3 on, and the score shares Windows' identity (film_grain_identity).
// A Mac's score made before may hold VideoToolbox's grain, which no score
// records: outside Windows, such a pair's scores count only with it. Windows writes it and asks for
// nothing (every route there added it alike). Raise it when a decoder that
// adds AV1's grain otherwise joins.
inline constexpr const char* av1_grain_dav1d = "av1_grain_dav1d";
inline constexpr int av1_grain_dav1d_version = 1;

// The marks a pair's saved scores carry, and must carry to be taken.
struct DecodingMarks {
    bool inexact_codec = false;  // exact_decoding
    bool lossless_h264 = false;  // exact_lossless_h264
    bool av1_grain = false;      // av1_grain_dav1d: scored with its AV1 grain
    bool av1_grain_unknown = false;  // an AV1 video whose grain is not known
};

// What the rules on a saved score ask of the pair it is of (stale_score,
// decoded_as_now).
struct PairFacts {
    std::vector<ColourTags> colours;
    DecodingMarks marks;
    bool resolution_test = false;
};

// Sets the AV1 grain's mark for a pair as it is read now.
void add_grain_marks(DecodingMarks& marks, const VideoInfo& source, const VideoInfo& distorted);

// The marks of a pair by its videos' codecs and profiles, or by a comparison's
// context.json.
DecodingMarks decoding_marks(const std::string& source_codec, const std::string& source_profile,
                             const std::string& distorted_codec, const std::string& distorted_profile);
DecodingMarks decoding_marks(const nlohmann::json& context);

// Whether a saved score was made from the pictures its pair is decoded to now.
bool decoded_as_now(const nlohmann::json& metadata, const DecodingMarks& marks);

// Whether a saved score is known to be wrong and must be calculated again.
bool stale_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos, bool resolution_test);
inline bool stale_score(const MetricProvenance& provenance, const PairFacts& pair) {
    return stale_score(provenance, pair.colours, pair.resolution_test);
}

// A provenance parameter's value: the JSON its text holds.
std::optional<nlohmann::json> parameter(const MetricProvenance& provenance, const std::string& name);

// Whether a SSIMULACRA2 or Butteraugli score's compatibility id is a Vship
// build's (the GPU's), which comes before the CPU's.
bool is_vship_id(std::string_view id);

// Whether a request is a SSIMULACRA2 or Butteraugli one that does not fix
// where the metric is calculated: on the GPU by its Vship build, or on the
// CPU (score_identity.h).
bool is_auto_perceptual(const MetricRequestSpec& spec);

// Whether a saved score's compatibility id answers such a request.
bool auto_perceptual_compatible(const MetricRequestSpec& spec, const std::string& value);

// Whether a score of this provenance answers `spec`.
bool compatible(const MetricRequestSpec& spec, const MetricProvenance& provenance);

}  // namespace vml::cache_parts

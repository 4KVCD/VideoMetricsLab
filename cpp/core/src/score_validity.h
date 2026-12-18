// Validity checks for cached scores: decoding marks, known-bad legacy score detection,
// and provenance compatibility matching. Private to vml_core.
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

// Metadata mark for codecs whose GPU decoders diverge from FFmpeg software decoding
// (gpu_decodes_exactly). Bump when adding a codec to invalidate older GPU-decoded scores.
inline constexpr const char* exact_decoding = "exact_decoding";
inline constexpr int exact_decoding_version = 1;

// Metadata mark for H.264 lossless 4:4:4 (or unknown profile) videos, which Intel GPUs
// (before 550f10e) and pre-RTX-50 NVIDIA GPUs (before 9f983c8) decoded inaccurately.
inline constexpr const char* exact_lossless_h264 = "exact_lossless_h264";
inline constexpr int exact_lossless_h264_version = 1;

// Metadata mark for pairs with AV1 film grain (or unknown AV1 grain) synthesized via dav1d.
// Enforced outside Windows to invalidate pre-v2.3 macOS VideoToolbox grain scores; Windows
// writes it for compatibility but accepts unmarked scores since all Windows routes matched.
inline constexpr const char* av1_grain_dav1d = "av1_grain_dav1d";
inline constexpr int av1_grain_dav1d_version = 1;

// Decoding validity marks required for a pair's cached scores to be reused.
struct DecodingMarks {
    bool inexact_codec = false;      // requires exact_decoding
    bool lossless_h264 = false;      // requires exact_lossless_h264
    bool av1_grain = false;          // requires av1_grain_dav1d (scored with AV1 grain)
    bool av1_grain_unknown = false;  // requires av1_grain_dav1d (AV1 grain presence unknown)
};

// Pair metadata used to check cached score validity (stale_score, decoded_as_now).
struct PairFacts {
    std::vector<ColourTags> colours;
    DecodingMarks marks;
    bool resolution_test = false;
};

// Populates AV1 grain marks on `marks` from the current VideoInfo pair.
void add_grain_marks(DecodingMarks& marks, const VideoInfo& source, const VideoInfo& distorted);

// Computes DecodingMarks from codec/profile strings or a saved context.json object.
DecodingMarks decoding_marks(const std::string& source_codec, const std::string& source_profile,
                             const std::string& distorted_codec, const std::string& distorted_profile);
DecodingMarks decoding_marks(const nlohmann::json& context);

// Returns true if `metadata` carries all decoding marks required by `marks`.
bool decoded_as_now(const nlohmann::json& metadata, const DecodingMarks& marks);

// Returns true if a saved score is known to be inaccurate and must be recomputed.
bool stale_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos, bool resolution_test);
inline bool stale_score(const MetricProvenance& provenance, const PairFacts& pair) {
    return stale_score(provenance, pair.colours, pair.resolution_test);
}

// Parses and returns the named provenance parameter as JSON, or nullopt if absent.
std::optional<nlohmann::json> parameter(const MetricProvenance& provenance, const std::string& name);

// Returns true if `id` is a GPU Vship compatibility ID (preferred over CPU IDs).
bool is_vship_id(std::string_view id);

// Returns true if `spec` is an auto-routed perceptual request accepting either GPU or CPU.
bool is_auto_perceptual(const MetricRequestSpec& spec);

// Returns true if compatibility ID `value` satisfies an auto-routed perceptual `spec`.
bool auto_perceptual_compatible(const MetricRequestSpec& spec, const std::string& value);

// Returns true if `provenance` is compatible with `spec`.
bool compatible(const MetricRequestSpec& spec, const MetricProvenance& provenance);

}  // namespace vml::cache_parts

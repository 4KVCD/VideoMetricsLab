// Shared JSON serialization for ComparisonResult fields used by both run files
// (run_file.h) and cache context.json (metric_cache.h).
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>

#include "vml/options.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

// Formats `path` using native separators (matching Python `str(Path)`).
std::string python_path_text(const std::filesystem::path& path);

// Serializes/deserializes optional CropBox (null for none; throws std::invalid_argument on bad shape).
nlohmann::ordered_json crop_to_dict(const std::optional<CropBox>& crop);
std::optional<CropBox> crop_from_dict(const nlohmann::json& data);

// Serializes/deserializes VideoInfo (omits transient fields format_name,
// start_offset, lead_in; missing optional fields default, missing required
// fields throw std::invalid_argument).
nlohmann::ordered_json video_info_to_dict(const VideoInfo& info);
VideoInfo video_info_from_dict(const nlohmann::json& data);

// Serializes/deserializes MetricProvenance (throws std::invalid_argument on malformed input).
nlohmann::ordered_json provenance_to_dict(const MetricProvenance& provenance);
MetricProvenance provenance_from_dict(const nlohmann::json& data);

// Serializes/deserializes optional ResampleTarget (omits default scaler; throws std::invalid_argument if invalid).
nlohmann::ordered_json resample_target_to_dict(const std::optional<ResampleTarget>& target);
ResampleTarget resample_target_from_dict(const nlohmann::json& data);

// Serializes/deserializes ScaleDirection ("source_to_distorted" / "distorted_to_source").
const char* scale_direction_value(ScaleDirection direction);
ScaleDirection scale_direction_from(const std::string& value);

// Reads optional `"lead_frames": {"source": N, "distorted": M}` from `parent`
// into `result.leads` (throws std::invalid_argument if present but malformed).
void read_lead_frames(const nlohmann::json& parent, ComparisonResult& result);

}  // namespace vml

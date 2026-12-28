// Lossless JSON serialization for isolated child-process IPC (videos, options,
// crops, and perceptual task outputs).
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>

#include "vml/options.h"
#include "vml/direct_metrics.h"
#include "vml/run_environment.h"
#include "vml/video.h"

namespace vml {

nlohmann::json video_json(const VideoInfo& info);
VideoInfo video_from(const nlohmann::json& text);

nlohmann::json options_json(const VmafOptions& options);
VmafOptions options_from(const nlohmann::json& text);

// Serializes/deserializes optional CropBox (null for none).
nlohmann::json crop_json(const std::optional<CropBox>& crop);
std::optional<CropBox> crop_from(const nlohmann::json& text);

// Deserialized pair inputs passed to an isolated scoring child (environment
// carries only tool paths).
struct PassPair {
    RunEnvironment environment;
    VideoInfo source;
    VideoInfo distorted;
    VmafOptions options;
    CropPair crops;  // {source, distorted}
};
// Serializes/deserializes PassPair for a child-process pass request.
nlohmann::json pair_json(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                         const VmafOptions& options, const CropPair& crops);
PassPair pair_from(const nlohmann::json& request);
std::pair<DirectMetricRequest, CropPair> direct_request_from(const nlohmann::json& request);

// Serializes/deserializes DirectTaskOutput across child-process IPC,
// writing large score arrays (preserving NaN/exact bits) into `folder / file_name`.
nlohmann::json direct_output_json(const DirectTaskOutput& output, const std::filesystem::path& folder,
                                      std::string_view file_name = "perceptual.bin");
DirectTaskOutput direct_output_from(const nlohmann::json& result, const std::filesystem::path& folder,
                                            std::string_view file_name = "perceptual.bin");

}  // namespace vml

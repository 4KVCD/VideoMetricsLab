// What the files of VMAF v1 with the GPU share: vmaf_v1_model_options.cpp,
// vmaf_v1_features.cpp, vmaf_v1_gpu.cpp, vmaf_v1_pass.cpp and vmaf_v1_check.cpp.
// Private to vml_core: in a namespace of its own, so that no name here meets another
// file's own helper of the same name.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>

#include "vml/libvmaf.h"
#include "vml/pair_scorer.h"

namespace vml::v1_parts {

// A feature's options, as its model gives them, in the model's order.
using Options = nlohmann::ordered_json;
using ModelOptions = std::map<std::string, Options>;

// ---- vmaf_v1_model_options.cpp

// An option as libvmaf's parser reads it, as a number, and as the model gives it or
// else `fallback`; a model's four features with their options (VmafV1Error where it is
// none of VMAF v1's); whether SpEED has no block to score at a size.
std::string option_text(const Options& value);
double option_number(const Options& value);
Options option_or(const Options& options, const char* key, const Options& fallback);
ModelOptions model_options(const std::filesystem::path& model);
bool speed_too_small(const Options& speed, int width, int height);

// What vv_v1_cambi and vv_v1_speed take for a feature's options, or nothing where the
// GPU does not calculate it with them.
std::optional<std::array<double, 9>> cambi_gpu_options(const Options& options);
std::optional<std::array<double, 7>> speed_gpu_options(const Options& options);

// ---- vmaf_v1_features.cpp

// For a model: {feature: the name the model's prediction reads it under},
// and {CAMBI and SpEED: the name libvmaf's extractor gives it, with the
// model's options}.
struct FeatureNames {
    std::map<std::string, std::string> model;
    std::map<std::string, std::string> cpu;
};

// The names of a model's features, found once per model and kept (feature_names);
// libvmaf's CPU extractors started for those not `on_gpu` (use_cpu_features).
const FeatureNames& feature_names(const std::filesystem::path& model);
void use_cpu_features(const Libvmaf& library, VmafContext* context, const ModelOptions& options,
                      const std::set<std::string>& on_gpu);

// ---- vmaf_v1_gpu.cpp and vmaf_v1_pass.cpp

// Copies `rows` rows of `row_bytes` bytes from `from` to `to`, whose rows are
// `stride` bytes apart.
inline void copy_rows(const Plane& from, std::size_t row_bytes, std::size_t rows, std::uint8_t* to,
                      std::ptrdiff_t stride) {
    for (std::size_t row = 0; row < rows; ++row) {
        std::memcpy(to + static_cast<std::ptrdiff_t>(row) * stride,
                    from.data + static_cast<std::ptrdiff_t>(row) * from.stride, row_bytes);
    }
}

}  // namespace vml::v1_parts

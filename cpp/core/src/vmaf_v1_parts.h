// Internal helpers shared by the GPU VMAF v1 files (vmaf_v1_model_options.cpp,
// vmaf_v1_features.cpp, vmaf_v1_gpu.cpp, vmaf_v1_pass.cpp, vmaf_v1_check.cpp).
// Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>

#include "vml/libvmaf.h"
#include "vml/pair_scorer.h"

namespace vml::v1_parts {

// Feature options as listed in the model JSON, preserving key order.
using Options = nlohmann::ordered_json;
using ModelOptions = std::map<std::string, Options>;

// ---- vmaf_v1_model_options.cpp

// Model option parsing, validation, and SpEED minimum-size check.
std::string option_text(const Options& value);
double option_number(const Options& value);
Options option_or(const Options& options, const char* key, const Options& fallback);
ModelOptions model_options(const std::filesystem::path& model);
bool speed_too_small(const Options& speed, int width, int height);

// Packs CAMBI/SpEED options for vv_v1_cambi/vv_v1_speed, or returns nullopt if GPU-unsupported.
std::optional<std::array<double, 9>> cambi_gpu_options(const Options& options);
std::optional<std::array<double, 7>> speed_gpu_options(const Options& options);

// ---- vmaf_v1_features.cpp

// Maps feature keys to libvmaf's model prediction names (`model`) and CPU extractor names (`cpu`).
struct FeatureNames {
    std::map<std::string, std::string> model;
    std::map<std::string, std::string> cpu;
};

// Cached per-model feature names and CPU fallback extractor registration.
const FeatureNames& feature_names(const std::filesystem::path& model);
void use_cpu_features(const Libvmaf& library, VmafContext* context, const ModelOptions& options,
                      const std::set<std::string>& on_gpu);

}  // namespace vml::v1_parts

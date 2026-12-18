// VMAF v1 feature containers, libvmaf score prediction, and CPU reference
// scoring for probe verification and tests.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace vml {

// Scored frame indices and per-feature values keyed by libvmaf feature name.
struct V1Features {
    std::vector<unsigned> frames;
    std::map<std::string, std::vector<double>> values;
};

// Predicts per-frame VMAF v1 scores from `features` using `model` via libvmaf.
// Throws VmafV1Error or LibvmafError.
std::vector<double> predict_v1(const std::filesystem::path& model, const V1Features& features);

// Reference CPU VMAF v1 features and rounded scores used to verify V1Scorer.
struct V1Reference {
    V1Features features;
    std::vector<double> scores;
};
V1Reference v1_cpu_reference(const std::filesystem::path& model, int width, int height, int bit_depth,
                             const std::vector<std::vector<std::uint8_t>>& reference,
                             const std::vector<std::vector<std::uint8_t>>& distorted, int n_subsample = 1,
                             int threads = 0);

}  // namespace vml

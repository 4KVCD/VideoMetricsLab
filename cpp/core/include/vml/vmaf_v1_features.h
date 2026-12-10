// The values of VMAF v1's four features, the scores libvmaf predicts from them, and
// both as libvmaf's CPU code alone gives them.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace vml {

// The frames scored, and each of the four features' values for them (by
// the names above).
struct V1Features {
    std::vector<unsigned> frames;
    std::map<std::string, std::vector<double>> values;
};

// The model's scores for its four features' values, predicted by libvmaf
// itself. Throws VmafV1Error, LibvmafError.
std::vector<double> predict_v1(const std::filesystem::path& model, const V1Features& features);

// VMAF v1 of frames in memory with libvmaf's CPU code alone: the frames
// scored and the features' values, and the scores rounded as V1Scorer
// rounds them. The probe and the tests hold V1Scorer to it.
struct V1Reference {
    V1Features features;
    std::vector<double> scores;
};
V1Reference v1_cpu_reference(const std::filesystem::path& model, int width, int height, int bit_depth,
                             const std::vector<std::vector<std::uint8_t>>& reference,
                             const std::vector<std::vector<std::uint8_t>>& distorted, int n_subsample = 1,
                             int threads = 0);

}  // namespace vml

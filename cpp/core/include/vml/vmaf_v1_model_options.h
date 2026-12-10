// A VMAF v1 model's four features and the options it gives them, as the GPU's engine
// takes them, and the smallest picture they can score.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/libvmaf.h"

namespace vml {

// VMAF v1 could not be calculated with the GPU; FFmpeg's libvmaf then
// calculates it on the CPU.
class VmafV1Error : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// libvmaf's names for VMAF v1's four features, as its models list them.
inline constexpr const char* v1_adm3 = "VMAF_integer_feature_adm3_score";
inline constexpr const char* v1_motion3 = "VMAF_integer_feature_motion3_score";
inline constexpr const char* v1_cambi = "Cambi_feature_cambi_score";
inline constexpr const char* v1_speed = "Speed_chroma_feature_speed_chroma_uv_score";

// vv_v1_cambi's nine numbers for CAMBI with these libvmaf options (name,
// value), or nothing when one is an option the GPU does not calculate (the
// enc_* and src_* sizes among them): libvmaf then calculates CAMBI.
std::optional<std::array<double, 9>> cambi_gpu_values(const std::vector<std::pair<std::string, std::string>>& options);

// Why VMAF v1 with `model` (its "path=<file>") cannot score pictures of
// `width` x `height`, the size compared: its SpEED feature has no block to
// score. libvmaf refuses such a picture on every route (upstream libvmaf, as
// FFmpeg's, reads past its buffers instead), so a run fails VMAF v1 alone
// with this reason before scoring anything. Nothing where VMAF v1 can score
// that size, or `model` is not a VMAF v1 model file.
std::optional<std::string> vmaf_v1_size_refusal(const std::string& model, int width, int height);

}  // namespace vml

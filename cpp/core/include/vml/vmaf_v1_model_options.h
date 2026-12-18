// VMAF v1 feature names, GPU CAMBI option packing, and minimum frame-size validation.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/libvmaf.h"

namespace vml {

// Thrown when GPU VMAF v1 fails and should fall back to CPU libvmaf.
class VmafV1Error : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// libvmaf feature names for VMAF v1's four features.
inline constexpr const char* v1_adm3 = "VMAF_integer_feature_adm3_score";
inline constexpr const char* v1_motion3 = "VMAF_integer_feature_motion3_score";
inline constexpr const char* v1_cambi = "Cambi_feature_cambi_score";
inline constexpr const char* v1_speed = "Speed_chroma_feature_speed_chroma_uv_score";

// Packs libvmaf CAMBI (name, value) options into the 9 doubles expected by
// vv_v1_cambi(), or returns nullopt if any option is unsupported on GPU
// (e.g. enc_*/src_*), triggering CPU CAMBI fallback.
std::optional<std::array<double, 9>> cambi_gpu_values(const std::vector<std::pair<std::string, std::string>>& options);

// Returns an error message if `width` x `height` is too small for VMAF v1's
// SpEED feature blocks (preventing upstream libvmaf buffer over-reads), or
// nullopt if valid or not a VMAF v1 model.
std::optional<std::string> vmaf_v1_size_refusal(const std::string& model, int width, int height);

}  // namespace vml

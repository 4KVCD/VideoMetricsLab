// Chroma-plane VMAF scoring for MSU YUV-VMAF (6:1:1): runs the VMAF model on
// U and V planes treated as luma so JobRun can compute (6*Y + U + V) / 8.
#pragma once

#include <libvmaf/picture.h>

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

inline constexpr const char* vmaf_u_key = "vmaf_yuv_u";
inline constexpr const char* vmaf_v_key = "vmaf_yuv_v";
inline bool is_chroma_vmaf(std::string_view key) { return key == vmaf_u_key || key == vmaf_v_key; }

// True if Vulkan VMAF can score 4:2:0 U/V planes on GPU (built-in models, <= 10-bit).
bool chroma_vmaf_fits_gpu(int bit_depth, const std::string& model);

// CPU libvmaf scorer for 4:2:0 U and/or V planes (half resolution, rounded down).
// Every frame must be passed to add() for temporal motion; every `n_subsample`-th is scored.
class ChromaVmaf {
public:
    // `model`: libvmaf model spec ("version=..." or "path=..."); `keys`: U and/or V keys.
    ChromaVmaf(int width, int height, int bit_depth, const std::string& model, const std::vector<std::string>& keys,
               int n_subsample, int threads);
    ~ChromaVmaf();
    ChromaVmaf(const ChromaVmaf&) = delete;
    ChromaVmaf& operator=(const ChromaVmaf&) = delete;

    // Copies and submits the U/V planes of the next frame pair.
    void add(const VmafPicture& reference, const VmafPicture& distorted);

    // Flushes contexts and returns per-plane scores rounded to 6 decimal places.
    std::map<std::string, std::vector<double>> finish();

private:
    struct Plane;
    std::vector<std::unique_ptr<Plane>> planes_;
};

}  // namespace vml

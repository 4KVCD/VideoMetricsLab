// VMAF of a frame's chroma planes, for YUV VMAF (MSU's YUV-VMAF 6:1:1): the
// run's VMAF model applied to the U plane and to the V plane as if each were
// a luma plane (its VIF, ADM and motion), so that YUV VMAF is
// (6 VMAF + VMAF U + VMAF V) / 8 (JobRun combines them with the run's VMAF).
#pragma once

#include <libvmaf/picture.h>

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

// The keys of the two planes' scores.
inline constexpr const char* vmaf_u_key = "vmaf_yuv_u";
inline constexpr const char* vmaf_v_key = "vmaf_yuv_v";
// Whether `key` is one of them: the two parts of VMAF YUV that are scored, apart from VMAF.
inline bool is_chroma_vmaf(std::string_view key) { return key == vmaf_u_key || key == vmaf_v_key; }

// Whether the Vulkan engine can score the U and V planes of 4:2:0 pictures at `bit_depth` with `model` (the run's
// model= value): one of its two built-in models, and 10 bits at most. Beside its other metrics then
// (GpuMetricsScorer); otherwise ChromaVmaf scores them.
bool chroma_vmaf_fits_gpu(int bit_depth, const std::string& model);

// Scores the U and V planes (or one of them) of the libvmaf pictures given,
// 4:2:0 at `width` x `height`, whose chroma planes are half the size rounded
// down, with libvmaf's own VMAF on the CPU: one context for each plane, on
// `threads` threads in all. Every pair is given (motion reads the frame
// before); every `n_subsample`th is scored. Throws LibvmafError.
class ChromaVmaf {
public:
    // `model`: the run's model= value ("version=vmaf_v0.6.1", "path=<file>").
    // `keys`: vmaf_u_key and / or vmaf_v_key.
    ChromaVmaf(int width, int height, int bit_depth, const std::string& model, const std::vector<std::string>& keys,
               int n_subsample, int threads);
    ~ChromaVmaf();
    ChromaVmaf(const ChromaVmaf&) = delete;
    ChromaVmaf& operator=(const ChromaVmaf&) = delete;

    // Scores the next pair. The planes are read (copied) before it returns.
    void add(const VmafPicture& reference, const VmafPicture& distorted);

    // Each plane's scores, by its key, for the frames scored (every
    // n_subsample-th), kept to 6 decimals as the run's VMAF is.
    std::map<std::string, std::vector<double>> finish();

private:
    struct Plane;
    std::vector<std::unique_ptr<Plane>> planes_;
};

}  // namespace vml

// VMAF and VMAF NEG via libvmaf-fast's CUDA backend on NVIDIA GPUs (used when
// GPU backend is set to "CUDA" or Vulkan is unavailable). Shares the chosen
// GPU's primary CUDA context with NVDEC (gpu_frames.h) for device-to-device
// luma copies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vml/libvmaf.h"
#include "vml/pair_scorer.h"

namespace vml {

// Provenance string for CUDA VMAF scores (e.g. "libvmaf-fast v1 (CUDA)").
std::string cuda_library_build();

// Cached CUDA device index for the selected NVIDIA GPU (chosen_cuda_device_among()),
// or nullopt if the selected NVIDIA GPU is not exposed by CUDA.
std::optional<int> chosen_cuda_device();

class CudaUpload;  // host-to-device frame upload helper (vmaf_cuda.cpp)

// CUDA libvmaf PairScorer. Accepts packed 4:2:0 frames (`add`), planar frames
// (`add_planes`), or in-process decoded frames (`add_decoded`); uploads luma only.
class CudaScorer : public PairScorer {
public:
    // `models`: (key, built-in model version) pairs, e.g. {"vmaf", "vmaf_v0.6.1"}.
    // When `on_device` is true, frames are copied on-GPU via add_decoded() and no
    // host upload buffers are allocated. Throws LibvmafError if CUDA is unavailable.
    CudaScorer(int width, int height, int bit_depth, const std::vector<std::pair<std::string, std::string>>& models,
               int n_subsample = 1, bool on_device = false);
    ~CudaScorer() override;
    CudaScorer(const CudaScorer&) = delete;
    CudaScorer& operator=(const CudaScorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Input frame from an in-process decoder: either a GPU-to-GPU luma `copy(dst_ptr, pitch)`
    // or a host `write(dst_ptr)` into packed upload memory.
    struct Decoded {
        std::function<void(std::uint64_t, std::int64_t)> copy;
        std::function<void(std::uint8_t*)> write;
    };

    // Submits one decoded pair (uses `copy` when set, else `write` + upload;
    // `on_device` scorers require `copy`).
    void add_decoded(const Decoded& reference, const Decoded& distorted);

    // Flushes libvmaf and returns scored frame indices and per-model scores
    // rounded to 6 decimals (matching libvmaf JSON). Empty if no frames were added.
    PairScores finish() override;

private:
    // Allocates a reference/distorted VmafPicture pair from libvmaf's pool, invokes `fill`, and submits.
    void add_pictures(const std::function<void(VmafPicture&, VmafPicture&)>& fill);
    void close();

    const Libvmaf& library_;
    unsigned step_ = 1;
    unsigned count_ = 0;
    VmafContext* context_ = nullptr;
    int device_ = 0;                  // CUDA device ordinal (chosen_cuda_device)
    void* device_context_ = nullptr;  // primary CUDA context retained when device_ != 0
    int device_handle_ = 0;           // CUdevice handle for releasing device_context_
    std::vector<std::pair<std::string, VmafModel*>> models_;
    std::unique_ptr<CudaUpload> upload_;
    std::size_t frame_bytes_ = 0;
};

// Result of probing CUDA VMAF support (`text` holds libvmaf version or error).
struct CudaProbe {
    bool available = false;
    std::string text;
};

// Initializes CUDA and scores 3 small frame pairs to verify kernel loading on
// this GPU. Run in an isolated child process to contain driver crashes.
CudaProbe probe_cuda();

}  // namespace vml

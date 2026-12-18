// Decoded GPU frame passed from native_decoder -> native_pool -> native_presentation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#ifdef _WIN32
struct ID3D11Texture2D;
#else
struct __CVBuffer;
#endif

namespace vml::app {

// Per-stage frame queue limits used to size hardware decoder surface pools
// (pool keeps 2 frames before + current + 2 frames after).
constexpr std::size_t decoder_ready_frames = 1;
constexpr std::size_t pool_kept_frames = 5;
constexpr std::size_t presenter_waiting_frames = 2;

// GPU-resident NV12 or P010 frame (D3D11 texture slice on Windows, CVPixelBuffer
// on macOS), kept alive by `keep`.
struct NativeFrame {
    // Timestamp relative to the video's first frame.
    std::int64_t time_ns = 0;
#ifdef _WIN32
    ID3D11Texture2D* texture = nullptr;
    unsigned subresource = 0;
#else
    __CVBuffer* picture = nullptr;  // CVPixelBufferRef
#endif
    // Visible picture dimensions (backing texture may be padded larger).
    int width = 0;
    int height = 0;
    bool ten_bit = false;
    // YUV matrix name (yuv_matrix_name) and range flag.
    std::string matrix = "bt709";
    bool full_range = false;
    // True when presenting PQ/BT.2020 directly to an HDR10 swapchain.
    bool hdr10 = false;
    // True if already cropped and downscaled to target display size.
    bool prepared = false;
    // Owns the underlying decoder frame or uploaded texture.
    std::shared_ptr<void> keep;
};
using NativeFramePtr = std::shared_ptr<const NativeFrame>;

}  // namespace vml::app

// Decoded GPU frame passed from native_decoder -> native_pool -> native_presentation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "vml/yuv_matrix.h"

#ifdef _WIN32
struct ID3D11Texture2D;
#elif defined(__APPLE__)
struct __CVBuffer;
#endif

namespace vml::app {

// Per-stage frame queue limits used to size hardware decoder surface pools
// (pool keeps 2 frames before + current + 2 frames after).
constexpr std::size_t decoder_ready_frames = 1;
constexpr std::size_t pool_kept_frames = 5;
constexpr std::size_t presenter_waiting_frames = 2;

// A decoder's surface may be one slice of a larger allocation. Its shared
// pointer owns the frame reference that leases the slice, or the upload itself.
#ifdef _WIN32
using NativeSurface = ID3D11Texture2D;
#elif defined(__APPLE__)
using NativeSurface = __CVBuffer;
#else
struct NativeSurface;
#endif

struct NativeFrame {
    // Timestamp relative to the video's first frame.
    std::int64_t time_ns = 0;
    std::shared_ptr<NativeSurface> surface;
#ifdef _WIN32
    unsigned subresource = 0;
#endif
    // Visible picture dimensions (backing texture may be padded larger).
    int width = 0;
    int height = 0;
    bool ten_bit = false;
    YuvMatrix matrix = YuvMatrix::bt709;
    bool full_range = false;
    // True when presenting PQ/BT.2020 directly to an HDR10 swapchain.
    bool hdr10 = false;
#ifdef __linux__
    enum class Primaries { bt2020, bt709, p3 };
    Primaries primaries = Primaries::bt2020;
#endif
    // True if already cropped and downscaled to target display size.
    bool prepared = false;
};
using NativeFramePtr = std::shared_ptr<const NativeFrame>;

}  // namespace vml::app

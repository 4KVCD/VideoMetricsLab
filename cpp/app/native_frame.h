// A frame of Video Compare's native playback, as its decoders
// (native_decoder.h) give it to the playback pool (native_pool.h) and the pool
// to the presenter (native_presentation.h).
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

// The decoded frames of one video each holder keeps at most, which size the
// GPU decoders' surface pools (native_decoder.cpp): ready in the decoder to
// be taken; kept by the playback pool (two frames before the one shown, that
// one and two after it); waiting for the presenter to draw them.
constexpr std::size_t decoder_ready_frames = 1;
constexpr std::size_t pool_kept_frames = 5;
constexpr std::size_t presenter_waiting_frames = 2;

// A decoded frame on the GPU: a slice of a decoder's texture array, or the
// upload of a picture decoded in software, in NV12 or P010 (on macOS a
// VideoToolbox pixel buffer, or one a software picture is written to, in
// their layouts). It stays valid while anything holds it.
struct NativeFrame {
    // From the video's first frame.
    std::int64_t time_ns = 0;
#ifdef _WIN32
    ID3D11Texture2D* texture = nullptr;
    unsigned subresource = 0;
#else
    // A CVPixelBufferRef.
    __CVBuffer* picture = nullptr;
#endif
    // The picture's size; its texture can be larger (a decoder pads it).
    int width = 0;
    int height = 0;
    bool ten_bit = false;
    // The name of its YUV matrix (yuv_matrix_name), and its range.
    std::string matrix = "bt709";
    bool full_range = false;
    // PQ video shown as it comes, in BT.2020 (on an HDR display): the
    // swapchain then takes HDR10.
    bool hdr10 = false;
    // Already cropped and scaled to the size it is shown at (the source
    // scaled down to the test video's size): drawn whole.
    bool prepared = false;
    // What keeps the texture (the picture): the decoder's frame, or the
    // uploaded texture.
    std::shared_ptr<void> keep;
};
using NativeFramePtr = std::shared_ptr<const NativeFrame>;

}  // namespace vml::app

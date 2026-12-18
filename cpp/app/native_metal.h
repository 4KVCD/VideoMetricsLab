// Runtime-compiled Metal shaders for macOS native playback (presenter ported
// from native/d3d11_tonemap.cpp HLSL, plus GPU scaler). Pre-compiled off the UI
// thread in NativePresentation::prepare() since Command Line Tools lack `xcrun metal`.
#pragma once

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include <optional>
#include <utility>

namespace vml::app {

// Compile and cache the Metal shader library for `device` (thread-safe); returns nil on error.
id<MTLLibrary> native_metal_library(id<MTLDevice> device, NSError** error);

// Return (luma, chroma) Metal pixel formats for an NV12 or P010 CVPixelBuffer, or nullopt.
std::optional<std::pair<MTLPixelFormat, MTLPixelFormat>> plane_formats(CVPixelBufferRef buffer);

// Wrap one plane of `buffer` as an MTLTexture via `cache`; caller releases the returned CVMetalTextureRef.
std::pair<id<MTLTexture>, CVMetalTextureRef> plane_texture(CVMetalTextureCacheRef cache, CVPixelBufferRef buffer,
                                                         size_t plane, MTLPixelFormat format);

// Float count of the presenter's Draw constant buffer (matches d3d11_tonemap.cpp
// minus trailing `picture`, since CVPixelBuffers have exact picture size).
constexpr int native_metal_constants = 36;

}  // namespace vml::app

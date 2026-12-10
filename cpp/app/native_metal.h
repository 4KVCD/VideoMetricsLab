// Native playback's Metal shaders (macOS), for native_device_mac.mm and
// native_presentation_mac.mm: the presenter's, a port of
// native/d3d11_tonemap.cpp's HLSL with the same arithmetic in the same order,
// and the scaler's. They are compiled from their source when first needed,
// for the device they run on: the Command Line Tools have no offline Metal
// compiler (xcrun metal). NativePool::load() compiles them off the window's
// thread as Video Compare first loads (NativePresentation::prepare), so that
// the window never waits for the compiler.
#pragma once

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include <optional>
#include <utility>

namespace vml::app {

// The shaders' library on `device`, compiled the first time it is asked for
// on that device (thread-safe); nil, with `error` set, when it cannot be.
id<MTLLibrary> native_metal_library(id<MTLDevice> device, NSError** error);

// A pixel buffer's planes as Metal reads and writes them: R and RG, of 8
// bits (NV12's layout) or 16 (P010's); nothing for another layout.
std::optional<std::pair<MTLPixelFormat, MTLPixelFormat>> plane_formats(CVPixelBufferRef buffer);

// A plane of `buffer` as a Metal texture, through `cache`; held by the
// CVMetalTexture returned with it (released by the caller once the GPU is
// done with it), or nothing.
std::pair<id<MTLTexture>, CVMetalTextureRef> plane_texture(CVMetalTextureCacheRef cache, CVPixelBufferRef buffer,
                                                         size_t plane, MTLPixelFormat format);

// The presenter's constants, in floats, laid out as the shader's Draw (and
// as native/d3d11_tonemap.cpp's cbuffer Draw, but for its last member,
// `picture`: a pixel buffer here is the picture's own size).
constexpr int native_metal_constants = 36;

}  // namespace vml::app

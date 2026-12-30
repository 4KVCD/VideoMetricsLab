// Shared GPU device and bundled FFmpeg library loader for Video Compare's
// native playback (D3D11 on Windows, Metal + VideoToolbox on macOS). Decoding
// and presenting synchronize via `lock()`, never held across display waits.
#pragma once

#ifdef _WIN32
#include <d3d11.h>
#include <wrl/client.h>
#endif

#include <array>  // IWYU pragma: keep (used by the macOS NativeDevice)
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

struct AVBufferRef;
#ifdef __APPLE__
struct __CVBuffer;
#endif

namespace vml::app {

// Load bundled FFmpeg libraries from tools/ffmpeg once per process so delay-
// loaded calls resolve them. Returns an error message on failure, or nullopt.
std::optional<std::string> load_ffmpeg_libraries();

#ifdef __APPLE__
// CoreVideo pixel buffer (CVPixelBufferRef) backed by an IOSurface (NV12 or P010).
using PixelBuffer = ::__CVBuffer*;
using HeldPixelBuffer = std::shared_ptr<::__CVBuffer>;
#endif

class NativeDevice {
public:
    // Lazily share a device across playback sessions, replacing it after loss.
    static std::shared_ptr<NativeDevice> shared();
    static void release_shared();

#ifdef _WIN32
    // Create a device on DXGI adapter `adapter` (tests iterate adapters).
    explicit NativeDevice(unsigned adapter = 0);
#else
    NativeDevice();
#endif
    ~NativeDevice();
    NativeDevice(const NativeDevice&) = delete;
    NativeDevice& operator=(const NativeDevice&) = delete;

    // Borrowed FFmpeg context. Decoder sessions hold their own references.
    AVBufferRef* hardware() const { return hardware_; }
    std::recursive_mutex& lock() { return mutex_; }
    bool lost() const;
    std::vector<std::string> gpu_decoders() const;

#ifdef _WIN32
    ID3D11Device* device() const { return device_.Get(); }
    ID3D11DeviceContext* context() const { return context_.Get(); }
#elif defined(__APPLE__)
    // Raw id<MTLDevice> and CVMetalTextureCacheRef for presenter and scaler.
    void* metal() const { return metal_; }
    void* texture_cache() const { return texture_cache_; }
    // Zero for a surface the Metal presenter cannot sample.
    static int picture_depth(PixelBuffer picture);
    // Allocate a pooled even-sized NV12 (8-bit) or P010 (10-bit) CVPixelBuffer.
    HeldPixelBuffer take_buffer(int width, int height, bool ten_bit);
    // Crop (`x, y, w, h`) and area-filter `picture` to `size` on the GPU.
    HeldPixelBuffer scale(PixelBuffer picture, const std::array<int, 4>& crop, std::pair<int, int> size);
#endif

private:
    static std::shared_ptr<NativeDevice> create();
    std::recursive_mutex mutex_;
    AVBufferRef* hardware_ = nullptr;
#ifdef _WIN32
    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
#elif defined(__APPLE__)
    struct Pools;
    void* metal_ = nullptr;
    void* texture_cache_ = nullptr;
    std::unique_ptr<Pools> pools_;
#endif
};

}  // namespace vml::app

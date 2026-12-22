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
#ifndef _WIN32
struct __CVBuffer;
#endif

namespace vml::app {

// Load bundled FFmpeg libraries from tools/ffmpeg once per process so delay-
// loaded calls resolve them. Returns an error message on failure, or nullopt.
std::optional<std::string> load_ffmpeg_libraries();

#ifdef _WIN32
class NativeDevice {
public:
    // Return the process-wide D3D11 device (created lazily and recreated if
    // lost; ~140 ms driver init). Throws std::runtime_error on failure.
    static std::shared_ptr<NativeDevice> shared();
    // Drop the shared reference; a new device is created on the next shared() call.
    static void release_shared();

    // Create a device on DXGI adapter `adapter` (tests iterate adapters).
    explicit NativeDevice(unsigned adapter = 0);
    ~NativeDevice();
    NativeDevice(const NativeDevice&) = delete;
    NativeDevice& operator=(const NativeDevice&) = delete;

    ID3D11Device* device() const { return device_.Get(); }
    ID3D11DeviceContext* context() const { return context_.Get(); }
    // FFmpeg D3D11VA hardware device context shared by decoders.
    AVBufferRef* hardware() const { return hardware_; }
    // D3D11VA passes reference lists explicitly per frame, so flushes don't leak stale refs.
    static constexpr bool keeps_references = false;
    static constexpr bool warm_prores = false;
    // Synchronizes immediate-context use across FFmpeg decode, uploads, and presentation.
    std::recursive_mutex& lock() { return mutex_; }
    bool lost() const;
    // Hardware-supported D3D11 video decoder names ("H.264", "HEVC 10-bit", ...).
    std::vector<std::string> gpu_decoders() const;

private:
    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    AVBufferRef* hardware_ = nullptr;
    std::recursive_mutex mutex_;
};
#else
// CoreVideo pixel buffer (CVPixelBufferRef) backed by an IOSurface (NV12 or P010).
using PixelBuffer = ::__CVBuffer*;
using HeldPixelBuffer = std::shared_ptr<::__CVBuffer>;

class NativeDevice {
public:
    // Return the process-wide Metal/VideoToolbox device; throws if unavailable.
    static std::shared_ptr<NativeDevice> shared();
    static void release_shared();

    NativeDevice();
    ~NativeDevice();
    NativeDevice(const NativeDevice&) = delete;
    NativeDevice& operator=(const NativeDevice&) = delete;

    // Raw id<MTLDevice> and CVMetalTextureCacheRef for presenter and scaler.
    void* metal() const { return metal_; }
    void* texture_cache() const { return texture_cache_; }
    // FFmpeg VideoToolbox hardware device context.
    AVBufferRef* hardware() const { return hardware_; }
    // FFmpeg 9.0.2 does not flush VideoToolbox's internal reference list.
    static constexpr bool keeps_references = true;
    static constexpr bool warm_prores = true;
    // Zero for a surface the Metal presenter cannot sample.
    static int picture_depth(PixelBuffer picture);
    // Synchronizes texture cache, scaler, and presenter work.
    std::recursive_mutex& lock() { return mutex_; }
    bool lost() const { return false; }
    // Hardware-supported VideoToolbox decoder names ("H.264", "AV1", ...).
    std::vector<std::string> gpu_decoders() const;
    // Allocate a pooled even-sized NV12 (8-bit) or P010 (10-bit) CVPixelBuffer.
    HeldPixelBuffer take_buffer(int width, int height, bool ten_bit);
    // Crop (`x, y, w, h`) and area-filter `picture` to `size` on the GPU.
    HeldPixelBuffer scale(PixelBuffer picture, const std::array<int, 4>& crop, std::pair<int, int> size);

private:
    struct Pools;
    void* metal_ = nullptr;
    void* texture_cache_ = nullptr;
    std::unique_ptr<Pools> pools_;
    AVBufferRef* hardware_ = nullptr;
    std::recursive_mutex mutex_;
};
#endif

}  // namespace vml::app

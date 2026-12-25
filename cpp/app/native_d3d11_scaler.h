// Windows D3D11 texture pool and VideoProcessor crop/downscale helper for
// Video Compare native playback.
#pragma once

#include <d3d11.h>
#include <wrl/client.h>

#include <memory>
#include <mutex>
#include <vector>

#include "vml/frame_extract.h"

namespace vml::app {

// Pool of reusable D3D11 textures (for software uploads or downscaled outputs),
// reset whenever requested dimensions or format change.
class UploadTextures : public std::enable_shared_from_this<UploadTextures> {
public:
    UploadTextures(Microsoft::WRL::ComPtr<ID3D11Device> device, UINT bind = D3D11_BIND_SHADER_RESOURCE);

    // Acquire a `width` x `height` texture in `format`; returns to pool on release.
    std::shared_ptr<ID3D11Texture2D> take(int width, int height, DXGI_FORMAT format);

private:
    void give_back(ID3D11Texture2D* texture, int width, int height, DXGI_FORMAT format);

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    UINT bind_;
    std::mutex mutex_;
    std::vector<Microsoft::WRL::ComPtr<ID3D11Texture2D>> spare_;
    int width_ = 0;
    int height_ = 0;
    DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
};

// Crops and downscales reference frames to the test video's size via D3D11
// VideoProcessor, preserving pixel format and colour space.
//
// Copies the crop region into an exact-sized intermediate texture first:
// NVIDIA's VideoProcessor (driver 621.24) bleeds pixels outside SourceRect
// (decoder padding or black bars) into edge columns, and rejects textures
// bound only as SHADER_RESOURCE (E_INVALIDARG).
class Downscaler {
public:
    // Create a scaler cropping `crop` from `picture` to `output` in `format`.
    // Leaves colour space unset (passthrough) because NVIDIA driver 616.92
    // outputs blank frames when HDR10 is set on both input and output.
    Downscaler(ID3D11Device* device, ID3D11DeviceContext* context, Size picture, RECT crop, Size output,
               DXGI_FORMAT format);

    // Returns true if this scaler matches the given picture size, crop, and format.
    bool fits(Size picture, RECT crop, DXGI_FORMAT format) const;

    // Scale `texture` slice `subresource` (caller must hold the device lock).
    std::shared_ptr<ID3D11Texture2D> scale(ID3D11Texture2D* texture, unsigned subresource);

private:
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    Microsoft::WRL::ComPtr<ID3D11VideoDevice> video_device_;
    Microsoft::WRL::ComPtr<ID3D11VideoContext> video_context_;
    Microsoft::WRL::ComPtr<ID3D11VideoProcessorEnumerator> enumerator_;
    Microsoft::WRL::ComPtr<ID3D11VideoProcessor> processor_;
    std::shared_ptr<UploadTextures> outputs_;
    // Intermediate textures holding cropped inputs for the video processor.
    std::shared_ptr<UploadTextures> inputs_;
    Size picture_;
    RECT crop_;
    Size output_;
    DXGI_FORMAT format_ = DXGI_FORMAT_NV12;
    D3D11_BOX box_{};
    RECT source_{};
};

// Create or recreate `texture` if its dimensions or format differ.
bool ensure_texture(ID3D11Device* device, Microsoft::WRL::ComPtr<ID3D11Texture2D>& texture, UINT width, UINT height,
                    DXGI_FORMAT format, D3D11_USAGE usage, UINT bind, UINT cpu_access = 0);

}  // namespace vml::app

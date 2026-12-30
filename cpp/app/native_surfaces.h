#pragma once

#include <QString>

#include <memory>
#include <optional>

#include "ffmpeg_api.h"
#include "native_frame.h"
#include "vml/frame_extract.h"

#ifdef _WIN32
#include "native_d3d11_scaler.h"
#endif

namespace vml::app {

class NativeDevice;

struct SurfaceFormat {
    QString pixel;
    QString memory;
};
SurfaceFormat surface_format(const NativeFrame& frame);

// One per opened decoder. Scratch space never crosses threads. Only the
// finished NativeFrame and its lease are passed on to the presenter.
class NativeSurfaces {
public:
    NativeSurfaces() = default;
    NativeSurfaces(const NativeSurfaces&) = delete;
    NativeSurfaces& operator=(const NativeSurfaces&) = delete;
    ~NativeSurfaces();

    bool prepare(NativeDevice& device, const AVFrame& source, NativeFrame& frame,
                 const std::optional<CropBox>& crop, const std::optional<Size>& target);

private:
    bool upload(NativeDevice& device, const AVFrame* picture, NativeFrame& frame);
    bool scale(NativeDevice& device, NativeFrame& frame, const std::optional<CropBox>& crop, Size target);
    static bool attach(std::shared_ptr<AVFrame> owner, NativeFrame& frame);

    SwsContext* converter_ = nullptr;
    bool scaling_failed_ = false;
#ifdef _WIN32
    Microsoft::WRL::ComPtr<ID3D11Texture2D> staging_;
    std::shared_ptr<UploadTextures> uploads_;
    std::unique_ptr<Downscaler> downscaler_;
#endif
};

}  // namespace vml::app

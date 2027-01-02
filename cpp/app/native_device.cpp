#include "native_device.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ffmpeg_d3d11.h"
#include "vml/platform/system.h"

using Microsoft::WRL::ComPtr;

namespace vml::app {

std::shared_ptr<NativeDevice> NativeDevice::create() {
    const std::optional<unsigned> adapter = platform::first_gpu_adapter();
    if (!adapter) {
        throw std::runtime_error("D3D11 device unavailable");  // VML_GPU_VENDOR matched no adapter.
    }
    return std::make_shared<NativeDevice>(*adapter);
}

NativeDevice::NativeDevice(unsigned adapter_index) {
    ComPtr<IDXGIFactory1> factory;
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapters1(adapter_index, &adapter))) {
        throw std::runtime_error("D3D11 device unavailable");
    }
    // Enable video decoding + BGRA swapchain support; disable driver worker
    // threads that stall under full CPU load (see native/video_device.h).
    constexpr UINT flags = D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT |
                           D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS;
    constexpr std::array levels{D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    const HRESULT made =
        D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels.data(),
                          static_cast<UINT>(levels.size()), D3D11_SDK_VERSION, &device_, nullptr, &context_);
    if (FAILED(made)) {
        throw std::runtime_error("D3D11 device unavailable");
    }
    ComPtr<ID3D10Multithread> multithread;
    if (SUCCEEDED(device_.As(&multithread))) {
        multithread->SetMultithreadProtected(TRUE);
    }
    // The profile list belongs to this adapter. Share it across playback
    // sessions and the self-test instead of opening an unsupported decoder.
    ComPtr<ID3D11VideoDevice> video;
    if (SUCCEEDED(device_.As(&video))) {
        const UINT count = video->GetVideoDecoderProfileCount();
        profiles_.reserve(count);
        for (UINT index = 0; index < count; ++index) {
            GUID profile{};
            if (SUCCEEDED(video->GetVideoDecoderProfile(index, &profile))) profiles_.push_back(profile);
        }
    }
    hardware_ = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_D3D11VA);
    if (hardware_ == nullptr) {
        throw std::runtime_error("FFmpeg's D3D11 decoding device could not be made");
    }
    auto* context = reinterpret_cast<AVHWDeviceContext*>(hardware_->data);
    auto* d3d11 = static_cast<AVD3D11VADeviceContext*>(context->hwctx);
    device_->AddRef();  // Released by FFmpeg when `hardware_` is freed.
    d3d11->device = device_.Get();
    d3d11->lock = [](void* mutex) { static_cast<std::recursive_mutex*>(mutex)->lock(); };
    d3d11->unlock = [](void* mutex) { static_cast<std::recursive_mutex*>(mutex)->unlock(); };
    d3d11->lock_ctx = &mutex_;
    if (av_hwdevice_ctx_init(hardware_) < 0) {
        av_buffer_unref(&hardware_);
        throw std::runtime_error("FFmpeg's D3D11 decoding device could not be made");
    }
}

NativeDevice::~NativeDevice() { av_buffer_unref(&hardware_); }

bool NativeDevice::lost() const { return device_->GetDeviceRemovedReason() != S_OK; }

bool NativeDevice::has_vc1_profile(std::span<const GUID> profiles) {
    // FFmpeg accepts either VLD profile for both VC-1 Advanced and WMV3.
    return std::any_of(profiles.begin(), profiles.end(), [](const GUID& profile) {
        return profile == D3D11_DECODER_PROFILE_VC1_D2010 || profile == D3D11_DECODER_PROFILE_VC1_VLD;
    });
}

std::vector<std::string> NativeDevice::gpu_decoders() const {
    // D3D11VA profiles used by FFmpeg, in display order.
    const std::array<std::pair<GUID, const char*>, 8> known{{
        {D3D11_DECODER_PROFILE_H264_VLD_NOFGT, "H.264"},
        {D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, "HEVC"},
        {D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, "HEVC 10-bit"},
        {D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0, "AV1"},
        {D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0, "VP9"},
        {D3D11_DECODER_PROFILE_VP9_VLD_10BIT_PROFILE2, "VP9 10-bit"},
        {D3D11_DECODER_PROFILE_MPEG2_VLD, "MPEG-2"},
        {D3D11_DECODER_PROFILE_MPEG2and1_VLD, "MPEG-2"},
    }};
    std::vector<std::string> found;
    for (const auto& [profile, name] : known) {
        const bool taken = std::any_of(profiles_.begin(), profiles_.end(),
                                       [&profile](const GUID& offered) { return offered == profile; });
        if (taken && std::find(found.begin(), found.end(), name) == found.end()) {
            found.emplace_back(name);
        }
    }
    if (supports_vc1()) found.emplace_back("VC-1 / WMV3");
    return found;
}

}  // namespace vml::app

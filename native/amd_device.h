// Selects the DXGI adapter for AMD decoders (`amf_frames.cpp` and `mf_frames.cpp`) using DXGI adapter
// index (`Params::device`, matching `d3d11va_adapter` in `hardware_decoding.h`). A negative index picks
// the first AMD GPU (used by unit tests).

#pragma once

#include <string>

#include "video_device.h"

// Creates a D3D11 video-capable device on the requested AMD DXGI adapter, or returns nullptr with `error`.
inline ID3D11Device *amd_video_device(int adapter_index, std::string &error) {
    IDXGIFactory1 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) {
        error = "DirectX could not list the GPUs";
        return nullptr;
    }
    ID3D11Device *device = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    bool named_is_amd = false;
    for (UINT index = 0; factory->EnumAdapters1(index, &adapter) != DXGI_ERROR_NOT_FOUND; index++) {
        DXGI_ADAPTER_DESC1 desc;
        const bool amd = SUCCEEDED(adapter->GetDesc1(&desc)) && (desc.VendorId == 0x1002 || desc.VendorId == 0x1022);
        const bool wanted = adapter_index < 0 ? amd : static_cast<int>(index) == adapter_index;
        if (wanted && amd) {
            named_is_amd = true;
            device = video_device(adapter);
        }
        adapter->Release();
        if (device || (wanted && adapter_index >= 0)) break;
    }
    factory->Release();
    if (!device) {
        if (adapter_index < 0) {
            error = "no AMD GPU with a Direct3D 11 video device";
        } else if (named_is_amd) {
            error = "DirectX's GPU " + std::to_string(adapter_index) + " (AMD's) has no Direct3D 11 video device";
        } else {
            error = "DirectX lists no AMD GPU numbered " + std::to_string(adapter_index);
        }
    }
    return device;
}

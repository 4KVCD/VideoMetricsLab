// D3D11 video-device creation helpers for AMD (`amf_frames.cpp`, `mf_frames.cpp`) and Intel (`vpl_frames.cpp`).
//
// Uses `D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS`: without it, Intel's driver spawns
// 24-48 lowest-priority background threads that starve when the CPU is busy (e.g. during an encode or build),
// causing D3D11 device release on decoder close to block for 5-32 s instead of 0.1 s.

#pragma once

#include <d3d10.h>
#include <d3d11.h>
#include <dxgi.h>

// Creates a video-capable D3D11 device on `adapter`, or returns nullptr on failure.
inline ID3D11Device *video_device(IDXGIAdapter1 *adapter) {
    ID3D11Device *device = nullptr;
    const UINT flags = D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS;
    const HRESULT made = D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, nullptr, 0,
                                           D3D11_SDK_VERSION, &device, nullptr, nullptr);
    return SUCCEEDED(made) ? device : nullptr;
}

// Creates a multithread-protected D3D11 video device on the DXGI adapter matching `luid` (used by oneVPL).
inline ID3D11Device *video_device_on(const LUID &luid) {
    IDXGIFactory1 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) return nullptr;
    ID3D11Device *device = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    bool found = false;
    for (UINT index = 0; !found && factory->EnumAdapters1(index, &adapter) != DXGI_ERROR_NOT_FOUND; index++) {
        DXGI_ADAPTER_DESC1 desc;
        found = SUCCEEDED(adapter->GetDesc1(&desc)) && desc.AdapterLuid.LowPart == luid.LowPart
                && desc.AdapterLuid.HighPart == luid.HighPart;
        if (found) device = video_device(adapter);
        adapter->Release();
    }
    factory->Release();
    ID3D10Multithread *lock = nullptr;
    if (device && SUCCEEDED(device->QueryInterface(__uuidof(ID3D10Multithread), reinterpret_cast<void **>(&lock)))) {
        lock->SetMultithreadProtected(TRUE);
        lock->Release();
    }
    return device;
}

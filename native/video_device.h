// The Direct3D 11 devices the frame decoders decode on: amf_frames.cpp and
// mf_frames.cpp (through amd_device.h), and vpl_frames.cpp.
//
// Made with PREVENT_INTERNAL_THREADING_OPTIMIZATIONS. Without it the GPU's
// driver starts threads of its own in this process at the lowest priority
// (Intel's 24 to 48, from the first shader on), and releasing the device waits
// for them. While other programs keep the CPU full (an encode, a build),
// Windows does not let such threads run: closing Intel's decoder then took 5
// to 32 s instead of 0.1 s.

#pragma once

#include <d3d10.h>
#include <d3d11.h>
#include <dxgi.h>

// A device with video support on that GPU, or nullptr.
inline ID3D11Device *video_device(IDXGIAdapter1 *adapter) {
    ID3D11Device *device = nullptr;
    const UINT flags = D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS;
    const HRESULT made = D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, nullptr, 0,
                                           D3D11_SDK_VERSION, &device, nullptr, nullptr);
    return SUCCEEDED(made) ? device : nullptr;
}

// The same on the GPU Windows names `luid`, for a library that uses it from
// threads of its own beside ours (oneVPL): each call waits for the others'.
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

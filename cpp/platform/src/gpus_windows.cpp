// Windows GPU enumeration, VRAM queries, D3D11VA codec discovery, and driver fingerprinting.
#include "vml/platform/gpus.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <d3d11.h>
#include <dxgi.h>
#include <winternl.h>  // Must precede d3dkmthk.h (provides NTSTATUS).

#include <d3dkmthk.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <utility>

#include "vml/platform/this_process.h"

namespace vml::platform {

namespace {

// Returns PCI vendor IDs matching VML_GPU_VENDOR, or std::nullopt if unset (all vendors).
std::optional<std::vector<unsigned>> named_vendor_ids() {
    std::optional<std::string> maker = environment_variable("VML_GPU_VENDOR");
    if (!maker || maker->empty()) {
        return std::nullopt;
    }
    std::transform(maker->begin(), maker->end(), maker->begin(),
                   [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    if (*maker == "nvidia") {
        return std::vector<unsigned>{nvidia_pci_vendor};
    }
    if (*maker == "intel") {
        return std::vector<unsigned>{intel_pci_vendor};
    }
    if (*maker == "amd") {
        return std::vector<unsigned>(std::begin(amd_pci_vendors), std::end(amd_pci_vendors));
    }
    return std::vector<unsigned>{};  // Unknown vendor name: match no GPUs.
}

// Enumerates hardware DXGI adapters as (adapter_index, vendor_id) in DXGI order,
// filtered by VML_GPU_VENDOR if set.
std::vector<std::pair<UINT, unsigned>> listed_gpus() {
    std::vector<std::pair<UINT, unsigned>> gpus;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        return gpus;
    }
    const std::optional<std::vector<unsigned>> named = named_vendor_ids();
    IDXGIAdapter1* adapter = nullptr;
    for (UINT index = 0; factory->EnumAdapters1(index, &adapter) != DXGI_ERROR_NOT_FOUND; ++index) {
        DXGI_ADAPTER_DESC1 description{};
        if (SUCCEEDED(adapter->GetDesc1(&description)) && !(description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
            (!named || std::find(named->begin(), named->end(), description.VendorId) != named->end())) {
            gpus.emplace_back(index, description.VendorId);
        }
        adapter->Release();
    }
    factory->Release();
    return gpus;
}

}  // namespace

std::vector<unsigned> gpu_vendor_ids() {
    std::vector<unsigned> vendors;
    for (const auto& [index, vendor] : listed_gpus()) {
        vendors.push_back(vendor);
    }
    return vendors;
}

bool lists_gpus() { return true; }

namespace {

// Formats a 64-bit DXGI driver version as four 16-bit dotted numbers (e.g. "32.0.15.9692").
std::string driver_version_text(const LARGE_INTEGER& version) {
    const auto high = static_cast<unsigned long>(version.HighPart);
    const auto low = static_cast<unsigned long>(version.LowPart);
    return std::to_string(high >> 16) + "." + std::to_string(high & 0xFFFF) + "." + std::to_string(low >> 16) + "." +
           std::to_string(low & 0xFFFF);
}

// Summarizes every hardware DXGI adapter (ignoring VML_GPU_VENDOR, which is
// hashed separately into the probe cache key) in DXGI order.
std::vector<std::string> gpu_lines() {
    std::vector<std::string> lines;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        return lines;
    }
    IDXGIAdapter1* adapter = nullptr;
    for (UINT index = 0; factory->EnumAdapters1(index, &adapter) != DXGI_ERROR_NOT_FOUND; ++index) {
        DXGI_ADAPTER_DESC1 description{};
        if (SUCCEEDED(adapter->GetDesc1(&description)) && !(description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            char ids[64];
            std::snprintf(ids, sizeof ids, "%04X:%04X:%08X:%02X", description.VendorId, description.DeviceId,
                          description.SubSysId, description.Revision);
            // User-mode driver version shared by the D3D, Vulkan, and CUDA packages.
            LARGE_INTEGER version{};
            const std::string driver = SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version))
                                           ? driver_version_text(version)
                                           : "unknown";
            lines.push_back(narrow(description.Description) + " " + ids + " driver " + driver);
        }
        adapter->Release();
    }
    factory->Release();
    return lines;
}

// Reads registry value names under `root\path` (Khronos stores each Vulkan
// manifest path as a registry value name).
std::vector<std::filesystem::path> manifests_named_in(HKEY root, const wchar_t* path) {
    std::vector<std::filesystem::path> manifests;
    HKEY key = nullptr;
    if (RegOpenKeyExW(root, path, 0, KEY_QUERY_VALUE, &key) != ERROR_SUCCESS) {
        return manifests;
    }
    for (DWORD index = 0;; ++index) {
        wchar_t name[2048];
        DWORD length = static_cast<DWORD>(std::size(name));
        const LSTATUS status = RegEnumValueW(key, index, name, &length, nullptr, nullptr, nullptr, nullptr);
        if (status == ERROR_NO_MORE_ITEMS) {
            break;
        }
        if (status == ERROR_SUCCESS) {
            manifests.emplace_back(std::wstring(name, length));
        }
    }
    RegCloseKey(key);
    return manifests;
}

// Appends one (REG_SZ) or multiple (REG_MULTI_SZ) manifest paths from `device\value`.
void add_manifests_of(HKEY device, const wchar_t* value, std::vector<std::filesystem::path>& manifests) {
    DWORD bytes = 0;
    if (RegGetValueW(device, nullptr, value, RRF_RT_REG_SZ | RRF_RT_REG_MULTI_SZ, nullptr, nullptr, &bytes) !=
            ERROR_SUCCESS ||
        bytes == 0) {
        return;
    }
    std::wstring text(bytes / sizeof(wchar_t), L'\0');
    if (RegGetValueW(device, nullptr, value, RRF_RT_REG_SZ | RRF_RT_REG_MULTI_SZ, nullptr, text.data(), &bytes) !=
        ERROR_SUCCESS) {
        return;
    }
    for (std::size_t start = 0; start < text.size();) {
        const std::size_t end = text.find(L'\0', start);
        const std::size_t stop = end == std::wstring::npos ? text.size() : end;
        if (stop > start) {
            manifests.emplace_back(text.substr(start, stop - start));
        }
        start = stop + 1;
    }
}

// Enumerates device-class subkeys ("0000", "0001", ...) and collects
// VulkanDriverName and VulkanImplicitLayers manifest paths.
void add_class_manifests(const wchar_t* class_key, std::vector<std::filesystem::path>& manifests) {
    HKEY devices = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, class_key, 0, KEY_ENUMERATE_SUB_KEYS, &devices) != ERROR_SUCCESS) {
        return;
    }
    for (DWORD index = 0;; ++index) {
        wchar_t name[256];
        DWORD length = static_cast<DWORD>(std::size(name));
        const LSTATUS status = RegEnumKeyExW(devices, index, name, &length, nullptr, nullptr, nullptr, nullptr);
        if (status == ERROR_NO_MORE_ITEMS) {
            break;
        }
        HKEY device = nullptr;
        if (status != ERROR_SUCCESS || RegOpenKeyExW(devices, name, 0, KEY_QUERY_VALUE, &device) != ERROR_SUCCESS) {
            continue;  // Skips admin-only subkeys such as "Properties".
        }
        add_manifests_of(device, L"VulkanDriverName", manifests);
        add_manifests_of(device, L"VulkanImplicitLayers", manifests);
        RegCloseKey(device);
    }
    RegCloseKey(devices);
}

// Returns the full path to `name` inside Windows' System32 directory.
std::filesystem::path system_file(const wchar_t* name) {
    wchar_t folder[MAX_PATH];
    const UINT length = GetSystemDirectoryW(folder, MAX_PATH);
    return std::filesystem::path(std::wstring(folder, length < MAX_PATH ? length : 0)) / name;
}

}  // namespace

std::optional<GpuDriverFacts> gpu_driver_facts() {
    GpuDriverFacts facts;
    facts.gpus = gpu_lines();
    if (facts.gpus.empty()) {
        return std::nullopt;  // Only software adapters present; nothing to fingerprint.
    }
    // Collect Vulkan ICD and implicit-layer manifests from the locations the
    // Khronos Windows loader searches: Khronos registry keys plus display
    // adapter and software-component device class keys.
    for (const HKEY root : {HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER}) {
        for (const wchar_t* path : {L"SOFTWARE\\Khronos\\Vulkan\\Drivers", L"SOFTWARE\\Khronos\\Vulkan\\ImplicitLayers"}) {
            for (std::filesystem::path& manifest : manifests_named_in(root, path)) {
                facts.vulkan_manifests.push_back(std::move(manifest));
            }
        }
    }
    add_class_manifests(L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}",
                        facts.vulkan_manifests);
    add_class_manifests(L"SYSTEM\\CurrentControlSet\\Control\\Class\\{5c4c3332-344d-483c-8739-259e934c9cc8}",
                        facts.vulkan_manifests);
    facts.driver_files = {system_file(L"vulkan-1.dll"), system_file(L"nvcuda.dll")};
    return facts;
}

std::optional<unsigned> first_gpu_adapter() {
    if (!named_vendor_ids()) {
        return 0;
    }
    const std::vector<std::pair<UINT, unsigned>> gpus = listed_gpus();
    return gpus.empty() ? std::nullopt : std::optional<unsigned>(gpus.front().first);
}

// Microsoft's PCI vendor ID (Basic Render Driver, occasionally reported without
// DXGI_ADAPTER_FLAG_SOFTWARE on some systems).
constexpr unsigned microsoft_pci_vendor = 0x1414;

std::vector<GpuAdapter> gpu_adapters() {
    std::vector<GpuAdapter> adapters;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        return adapters;
    }
    for (const auto& [index, vendor] : listed_gpus()) {
        if (vendor == microsoft_pci_vendor) {
            continue;  // Skip Microsoft Basic Render Driver.
        }
        IDXGIAdapter1* adapter = nullptr;
        DXGI_ADAPTER_DESC1 description{};
        std::uint64_t luid = 0;
        if (SUCCEEDED(factory->EnumAdapters1(index, &adapter))) {
            if (SUCCEEDED(adapter->GetDesc1(&description))) {
                static_assert(sizeof(description.AdapterLuid) == sizeof(luid));
                std::memcpy(&luid, &description.AdapterLuid, sizeof(luid));
            }
            adapter->Release();
        }
        adapters.push_back({index, vendor, narrow(description.Description), luid});
    }
    factory->Release();
    return adapters;
}

std::optional<std::uint64_t> gpu_free_memory(std::uint64_t luid) {
    D3DKMT_QUERYSTATISTICS asked{};
    asked.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
    std::memcpy(&asked.AdapterLuid, &luid, sizeof(luid));
    if (D3DKMTQueryStatistics(&asked) < 0) {
        return std::nullopt;
    }
    // Sum non-aperture (dedicated VRAM) memory segments; aperture segments are shared system RAM.
    const ULONG segments = asked.QueryResult.AdapterInformation.NbSegments;
    std::uint64_t size = 0;
    std::uint64_t used = 0;
    for (ULONG segment = 0; segment < segments; ++segment) {
        asked.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        asked.QuerySegment.SegmentId = segment;
        if (D3DKMTQueryStatistics(&asked) < 0) {
            return std::nullopt;
        }
        const auto& said = asked.QueryResult.SegmentInformation;
        if (!said.Aperture) {
            size += said.CommitLimit;
            used += said.BytesResident;
        }
    }
    return size == 0 ? std::nullopt : std::optional(size > used ? size - used : 0);
}

std::optional<std::set<std::string>> d3d11va_codecs(std::optional<unsigned> adapter_index) {
    // D3D11VA decoder profiles recognized by FFmpeg (dxva_modes in libavcodec/dxva2.c),
    // including Intel's custom H.264 profile GUID.
    static constexpr GUID intel_h264 = {0x604f8e68, 0x4951, 0x4c54, {0x88, 0xfe, 0xab, 0xd2, 0x5c, 0x15, 0xb3, 0xd6}};
    const std::array<std::pair<const GUID*, const char*>, 12> known{{
        {&D3D11_DECODER_PROFILE_MPEG2_VLD, "mpeg2video"},
        {&D3D11_DECODER_PROFILE_MPEG2and1_VLD, "mpeg2video"},
        {&D3D11_DECODER_PROFILE_H264_VLD_FGT, "h264"},
        {&D3D11_DECODER_PROFILE_H264_VLD_NOFGT, "h264"},
        {&intel_h264, "h264"},
        {&D3D11_DECODER_PROFILE_VC1_D2010, "vc1"},
        {&D3D11_DECODER_PROFILE_VC1_VLD, "vc1"},
        {&D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, "hevc"},
        {&D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, "hevc"},
        {&D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0, "vp9"},
        {&D3D11_DECODER_PROFILE_VP9_VLD_10BIT_PROFILE2, "vp9"},
        {&D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0, "av1"},
    }};
    // Create a video-capable D3D11 device on the target adapter without internal
    // driver worker threads so device release does not stall (native/video_device.h).
    IDXGIAdapter1* adapter = nullptr;
    if (adapter_index) {
        IDXGIFactory1* factory = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
            if (FAILED(factory->EnumAdapters1(*adapter_index, &adapter))) {
                adapter = nullptr;
            }
            factory->Release();
        }
    }
    ID3D11Device* device = nullptr;
    const HRESULT made =
        D3D11CreateDevice(adapter, adapter != nullptr ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr,
                          D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS,
                          nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, nullptr);
    if (adapter != nullptr) {
        adapter->Release();
    }
    if (FAILED(made)) {
        return std::nullopt;
    }
    ID3D11VideoDevice* video = nullptr;
    const HRESULT asked = device->QueryInterface(__uuidof(ID3D11VideoDevice), reinterpret_cast<void**>(&video));
    device->Release();
    if (FAILED(asked)) {
        return std::nullopt;
    }
    std::set<std::string> codecs;
    for (UINT index = 0; index < video->GetVideoDecoderProfileCount(); ++index) {
        GUID profile{};
        if (FAILED(video->GetVideoDecoderProfile(index, &profile))) {
            continue;
        }
        for (const auto& [ffmpeg_profile, codec] : known) {
            if (profile == *ffmpeg_profile) {
                codecs.insert(codec);
            }
        }
    }
    video->Release();
    return codecs;
}

}  // namespace vml::platform

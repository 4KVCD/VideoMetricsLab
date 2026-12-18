// GPU enumeration, hardware decoder capabilities, and driver-version fingerprinting.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace vml::platform {

// PCI vendor IDs for supported GPU vendors (AMD uses two vendor IDs).
inline constexpr unsigned nvidia_pci_vendor = 0x10DE;
inline constexpr unsigned intel_pci_vendor = 0x8086;
inline constexpr unsigned amd_pci_vendors[] = {0x1002, 0x1022};

// Returns PCI vendor IDs of hardware GPUs enumerated by DXGI (Windows only;
// empty on macOS/Linux). If VML_GPU_VENDOR is set to nvidia, intel, or amd,
// filters to that vendor so single-vendor paths can be tested on multi-GPU PCs
// (paired with CUDA_VISIBLE_DEVICES and VK_LOADER_DRIVERS_DISABLE).
std::vector<unsigned> gpu_vendor_ids();
// Returns true on platforms where gpu_vendor_ids() enumerates hardware GPUs
// (Windows); false on macOS/Linux where it always returns empty.
bool lists_gpus();

// Returns the DXGI adapter index for Video Compare (0 unless VML_GPU_VENDOR
// selects another vendor, or std::nullopt if no adapter matches that vendor).
std::optional<unsigned> first_gpu_adapter();
// Metadata for a hardware GPU reported by DXGI.
struct GpuAdapter {
    unsigned index = 0;
    unsigned vendor_id = 0;
    std::string name;
    // Windows adapter LUID (raw 8 bytes), also reported by CUDA for matching
    // adapters; 0 if unavailable.
    std::uint64_t luid = 0;
};
// Returns hardware GPUs in DXGI order (filtered by VML_GPU_VENDOR if set),
// excluding Microsoft's Basic Render Driver. Empty on non-Windows platforms.
std::vector<GpuAdapter> gpu_adapters();
// Returns currently free dedicated GPU memory in bytes for adapter `luid`
// (matching Task Manager's "Dedicated GPU memory", queried via D3DKMT in
// microseconds). Returns std::nullopt on non-Windows or GPUs without dedicated VRAM.
std::optional<std::uint64_t> gpu_free_memory(std::uint64_t luid);
// Returns the FFmpeg codec names (h264, hevc, vp9, av1, vc1, mpeg2video)
// supported by D3D11VA on `adapter` (or the default D3D11 adapter if unset).
// Returns std::nullopt on non-Windows or if no D3D11 video device is available.
std::optional<std::set<std::string>> d3d11va_codecs(std::optional<unsigned> adapter);

// Snapshot of installed GPUs and driver files collected without loading Vulkan
// or CUDA, used to invalidate cached GPU probe results (gpu_checks.h) whenever
// hardware or drivers change.
struct GpuDriverFacts {
    // One summary line per hardware GPU in system order: name, PCI IDs, and
    // driver version (on macOS, OS build and Mac model).
    std::vector<std::string> gpus;
    // Vulkan ICD and implicit-layer JSON manifest paths read by the Vulkan loader.
    std::vector<std::filesystem::path> vulkan_manifests;
    // Additional driver binaries loaded by probes (e.g. vulkan-1.dll, nvcuda.dll).
    std::vector<std::filesystem::path> driver_files;
};
// Returns std::nullopt when driver state cannot be fingerprinted (Linux, or no
// hardware GPUs present such as in a remote session), forcing fresh probes on startup.
std::optional<GpuDriverFacts> gpu_driver_facts();

}  // namespace vml::platform

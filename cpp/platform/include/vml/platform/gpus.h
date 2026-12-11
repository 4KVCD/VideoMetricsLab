// The GPUs the system lists, what their decoders take, and their drivers.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace vml::platform {

// The PCI vendor IDs of the GPU makers the app knows. AMD's GPUs report
// either of its two.
inline constexpr unsigned nvidia_pci_vendor = 0x10DE;
inline constexpr unsigned intel_pci_vendor = 0x8086;
inline constexpr unsigned amd_pci_vendors[] = {0x1002, 0x1022};

// The PCI vendor IDs of the hardware GPUs DirectX lists (Windows only; empty
// elsewhere). With
// VML_GPU_VENDOR set to nvidia, intel or amd, only that maker's, as on a PC
// with no other: for testing one maker's route on a PC that has several
// (CUDA_VISIBLE_DEVICES and VK_LOADER_DRIVERS_DISABLE hide the others from
// CUDA and Vulkan).
std::vector<unsigned> gpu_vendor_ids();
// Whether this system lists its GPUs in gpu_vendor_ids: Windows does; on
// macOS and Linux the list is empty whatever GPU there is.
bool lists_gpus();

// DirectX's number for the GPU that Video Compare decodes and draws on: 0,
// the first, unless VML_GPU_VENDOR names another maker's; nothing when it
// names a maker with no GPU here (as with no GPU, none to draw on).
std::optional<unsigned> first_gpu_adapter();
// A hardware GPU as DirectX lists it: its adapter number, its maker's PCI
// vendor ID and its name ("AMD Radeon(TM) Graphics").
struct GpuAdapter {
    unsigned index = 0;
    unsigned vendor_id = 0;
    std::string name;
    // Windows' locally unique identifier of the adapter (its LUID's 8 bytes
    // as they are in memory), which CUDA also reports for its GPUs; 0 where
    // it is not known.
    std::uint64_t luid = 0;
};
// The hardware GPUs DirectX lists, in its order, as gpu_vendor_ids lists them
// (only VML_GPU_VENDOR's maker's when it is set), but for Windows' Basic
// Render Driver. None on other systems.
std::vector<GpuAdapter> gpu_adapters();
// What no program holds now of the memory of its own that the GPU `luid` (GpuAdapter's) has, in bytes: Task Manager's
// "Dedicated GPU memory", read in microseconds. Nothing where it is not known: other systems, or a GPU with none.
std::optional<std::uint64_t> gpu_free_memory(std::uint64_t luid);
// The codecs, as FFmpeg names them (h264, hevc, vp9, av1, vc1, mpeg2video),
// for which the GPU that FFmpeg's D3D11VA decoding uses (adapter `adapter`,
// or D3D11's default adapter, which FFmpeg takes when given none) offers one
// of the decoder profiles FFmpeg decodes them with. Nothing where that cannot
// be known: other systems, or no D3D11 video device.
std::optional<std::set<std::string>> d3d11va_codecs(std::optional<unsigned> adapter);

// What tells this PC's GPUs and their drivers apart, read without loading
// Vulkan or CUDA, for the GPU checks whose passes are kept between starts
// (gpu_checks.h): any change to them makes the checks run again.
struct GpuDriverFacts {
    // One line for each hardware GPU, in the system's order: its name, PCI
    // IDs and driver version (macOS: the system's build, whose drivers it is).
    std::vector<std::string> gpus;
    // The JSON manifests the Vulkan loader reads, of its drivers and of the
    // layers it loads unasked; each names a library (gpu_checks.cpp).
    std::vector<std::filesystem::path> vulkan_manifests;
    // Other driver files the checks load, where present: the Vulkan loader,
    // NVIDIA's CUDA driver.
    std::vector<std::filesystem::path> driver_files;
};
// Nothing where they cannot be told (Linux, or no hardware GPU listed, as in
// a remote session): the checks then run at every start.
std::optional<GpuDriverFacts> gpu_driver_facts();

}  // namespace vml::platform

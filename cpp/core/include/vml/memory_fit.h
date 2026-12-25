// Memory-pressure detection and recursive pass splitting (plan_routing.cpp's
// score_fitting): when a combined pass exceeds VRAM or RAM, it is aborted and
// split into two sequential half-passes (producing identical scores).
// Each half decodes both videos again, so a pass the GPU scores is only split
// for the PC's memory where the halves hold clearly less (split_frees_memory).
//
// Because Windows pages VRAM to RAM and RAM to disk instead of failing
// allocations (causing 3-5x slowdowns), MemoryWatch monitors early progress
// reports for memory pressure in addition to catching allocation failures.
#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vml {

// Groups `keys` into atomic units that must stay in the same pass (each YUV
// metric with its planes; VMAF YUV U/V with VMAF; every other metric alone).
std::vector<std::vector<std::string>> memory_groups(const std::vector<std::string>& keys);

// Returns true if `group` can allocate GPU memory: VMAF's models, the Vulkan engine's metrics and Vship's.
bool group_uses_gpu_memory(const std::vector<std::string>& group);

// Counts splittable groups in `keys` for GPU memory (`gpu == true`) or RAM.
std::size_t memory_split_groups(const std::vector<std::string>& keys, bool gpu);

// Splits `keys` into two balanced half-passes by group (keeping CPU-only groups
// in the first half for GPU splits), or std::nullopt if fewer than 2 groups can split.
std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>> halve_metrics(
    const std::vector<std::string>& keys, bool gpu);

// Whether the halves of a pass whose `keys` the GPU scores would each hold clearly less memory than the pass
// (512 MB). PSNR, SSIM, XPSNR and VMAF do not: the decoded pictures, which each half needs again, are most of it.
// An estimate, by gpu_task_cost(): an integrated GPU's memory is the PC's, a discrete one's is not.
bool split_frees_memory(const std::vector<std::string>& keys, int width, int height, double fps, bool deep);

// Per-process GPU memory snapshot from Vulkan (in bytes).
struct GpuMemory {
    std::uint64_t used = 0;     // allocated by this process
    std::uint64_t budget = 0;   // driver budget for this process
    std::uint64_t spilled = 0;  // device-local allocations spilled to system RAM
};

// Describes a detected VRAM or RAM shortage.
struct MemoryShortage {
    bool gpu = false;  // true = VRAM shortage, false = system RAM shortage
    std::string text;
};

// Classifies an allocation-failure exception as VRAM (true), RAM (false), or
// unrelated (std::nullopt), inspecting message text across thread/process boundaries.
std::optional<bool> memory_refused(const std::exception& error);

// Thrown to abort an oversized pass immediately (bypassing route fallbacks)
// so score_fitting() can split and retry it in halves.
class MemoryShort : public std::runtime_error {
public:
    explicit MemoryShort(MemoryShortage shortage)
        : std::runtime_error(shortage.text), gpu_(shortage.gpu) {}
    // True for GPU memory shortage, false for system RAM shortage.
    bool gpu() const { return gpu_; }

private:
    bool gpu_;
};

// Monitors the first few progress ticks of a splittable pass for VRAM spill
// or low system RAM headroom.
class MemoryWatch {
public:
    using GpuReader = std::function<std::optional<GpuMemory>()>;
    using HeadroomReader = std::function<std::optional<unsigned long long>()>;

    // `split_frees_ram`: whether a pass short of the PC's memory is to be split. A refused allocation and a full
    // GPU split it either way.
    MemoryWatch(const std::vector<std::string>& keys, GpuReader gpu_memory, HeadroomReader headroom,
                bool split_frees_ram = true);

    // True if either GPU or RAM watching is enabled for this pass.
    bool active() const { return watch_gpu_ || watch_ram_; }
    // Samples memory at progress tick `done`; returns true on the first detected shortage.
    bool check(long long done);
    std::optional<MemoryShortage> shortage() const;

    // Number of progress ticks inspected after the first scored frames (buffers settled).
    static constexpr int checks = 3;
    // Minimum free system RAM (1 GiB) below which a pass is split.
    static constexpr unsigned long long headroom_floor = 1ull << 30;

private:
    std::optional<MemoryShortage> look();

    bool watch_gpu_;
    bool watch_ram_;
    GpuReader gpu_memory_;
    HeadroomReader headroom_;
    bool split_frees_ram_;
    bool told_ = false;  // the log has the line on a pass that goes on with little memory left
    mutable std::mutex mutex_;
    std::optional<long long> first_done_;
    int checked_ = 0;
    std::optional<MemoryShortage> shortage_;
};

// Parses a test-override environment variable (MB -> bytes) capping VRAM
// (`VML_GPU_MEMORY_BUDGET_MB`) or RAM (`VML_MEMORY_HEADROOM_MB`), or std::nullopt.
std::optional<std::uint64_t> memory_test_cap(const char* variable);

}  // namespace vml

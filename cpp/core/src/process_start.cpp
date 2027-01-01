#include "vml/process_start.h"

#include <cstdlib>
#include <filesystem>

#include "vml/gpu_choice.h"
#include "vml/platform/library.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/vship.h"

namespace vml {

void prepare_process_environment() {
    point_vulkan_at_bundled_moltenvk();
#ifdef __linux__
    // WSLg's default ICD may expose only llvmpipe. The optional VML
    // Dozen installation is private to this process and its workers.
    if (!std::getenv("WSL_DISTRO_NAME")) return;
    std::error_code error;
    if (!std::filesystem::exists("/dev/dxg", error)) return;

    // A D3D12 probe installs a thread-exit callback in libd3d12core. The
    // worker can outlive the Vulkan instance (also when the user selected
    // Dozen externally). Retain the module containing that callback.
    try {
        static const platform::DynamicLibrary core("/usr/lib/wsl/lib/libd3d12core.so");
    } catch (const platform::LibraryError&) {
        return;
    }
    for (const char* variable : {"VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES",
                                 "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE"}) {
        if (std::getenv(variable)) return;
    }
    constexpr auto manifest = "/opt/vml-dozen/share/vulkan/icd.d/dzn_icd.x86_64.json";
    if (std::filesystem::is_regular_file(manifest, error) &&
        std::filesystem::is_regular_file("/opt/vml-dozen/lib/x86_64-linux-gnu/libvulkan_dzn.so", error)) {
        setenv("VK_DRIVER_FILES", manifest, 0);
    }
#endif
}

std::optional<int> run_if_isolated_task(const std::vector<std::string>& words,
                                        std::span<const IsolatedTask> more_tasks) {
    const bool waiting = words.size() == 4 && words[1] == waiting_task;
    if ((words.size() == 3 || waiting) && words[0] == isolated_argument) {
        // Bind FFmpeg's D3D11VA adapter to the chosen GPU (not D3D11's default adapter)
        // to match the parent process.
        use_d3d11va_adapter(d3d11va_adapter());
        if (waiting) {  // pre-warmed worker (ChildrenAhead): words[2] = warm-up flags, words[3] = pipe path
            return run_waiting_task(words[2], words[3], more_tasks);
        }
        return run_isolated_task(words[1], platform::path_from_text(words[2]), more_tasks);
    }
    set_isolation_program(platform::executable_path());
    return std::nullopt;
}

GpuChoiceSource choose_process_gpu(const std::optional<std::string>& asked,
                                   const std::optional<std::string>& from_settings) {
    GpuChoiceSource source = GpuChoiceSource::automatic;
    if (asked) {
        choose_gpu(*asked == "auto" ? std::nullopt : asked);
        source = GpuChoiceSource::command_line;
    } else if (chosen_gpu()) {
        source = GpuChoiceSource::environment;
    } else if (from_settings) {
        choose_gpu(from_settings->empty() ? std::nullopt : from_settings);
        source = GpuChoiceSource::settings;
    }
    resolve_chosen_gpu();  // resolve full adapter name so child processes inherit it
    use_d3d11va_adapter(d3d11va_adapter());
    return source;
}

}  // namespace vml

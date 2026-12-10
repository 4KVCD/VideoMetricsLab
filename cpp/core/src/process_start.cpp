#include "vml/process_start.h"

#include "vml/gpu_choice.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/vship.h"

namespace vml {

void prepare_process_environment() { point_vulkan_at_bundled_moltenvk(); }

std::optional<int> run_if_isolated_task(const std::vector<std::string>& words,
                                        std::span<const IsolatedTask> more_tasks) {
    const bool waiting = words.size() == 4 && words[1] == waiting_task;
    if ((words.size() == 3 || waiting) && words[0] == isolated_argument) {
        // FFmpeg's D3D11VA decoding on the AMD (or chosen Intel) GPU, not D3D11's default
        // adapter (another maker's on a PC with two), as in the parent.
        use_d3d11va_adapter(d3d11va_adapter());
        if (waiting) {  // started ahead of its pass (ChildrenAhead): what it warms up, its pipe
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
    resolve_chosen_gpu();  // the processes this one starts inherit the whole name
    use_d3d11va_adapter(d3d11va_adapter());
    return source;
}

}  // namespace vml

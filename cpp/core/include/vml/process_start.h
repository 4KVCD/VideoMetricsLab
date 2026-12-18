// Unified startup sequence shared by GUI (app/main.cpp) and CLI (cli/main.cpp):
//
//     prepare_process_environment();
//     if (const std::optional<int> code = run_if_isolated_task(words)) {
//         return *code;  // ran as an isolated child worker
//     }
//     ... parse arguments / load settings (single-threaded) ...
//     choose_process_gpu(asked_gpu, settings_gpu);
#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "vml/isolated.h"

namespace vml {

// Initializes required process environment variables (such as bundled MoltenVK
// ICD path) before any threads start. No environment mutations should occur
// after choose_process_gpu() because concurrent setenv()/posix_spawn() is
// unsafe on macOS/Linux.
void prepare_process_environment();

// If `words` invokes isolated worker mode (`--vml-isolated`), executes the
// task (inheriting VML_GPU without reading Settings) and returns its exit code.
// Otherwise registers this executable as isolation_program() and returns std::nullopt.
std::optional<int> run_if_isolated_task(const std::vector<std::string>& words,
                                        std::span<const IsolatedTask> more_tasks = {});

// Precedence source of the active GPU selection.
enum class GpuChoiceSource {
    command_line,  // CLI --gpu
    environment,   // pre-existing VML_GPU
    settings,      // Settings::gpu
    automatic,     // no explicit GPU chosen
};

// Selects the process-wide scoring GPU (priority: `asked` > `VML_GPU` >
// `from_settings` > automatic), canonicalizes it via resolve_chosen_gpu(), and
// configures the D3D11VA adapter. Call once at startup before launching FFmpeg.
GpuChoiceSource choose_process_gpu(const std::optional<std::string>& asked,
                                   const std::optional<std::string>& from_settings);

}  // namespace vml

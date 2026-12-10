// How both programs start, the window (app/main.cpp) and the command line
// (cli/main.cpp), in one place so that they cannot start differently:
//
//     prepare_process_environment();
//     if (const std::optional<int> code = run_if_isolated_task(words)) {
//         return *code;  // this process was one of the program's own tasks
//     }
//     ... the front end's arguments and the settings, read once ...
//     choose_process_gpu(asked_gpu, settings_gpu);
//
// Between the last two calls each front end does what is its own (the
// window's Qt start, the command line's parsing), starting no thread.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "vml/isolated.h"

namespace vml {

// Sets the environment variables this process and the programs it starts
// need (the bundled Vulkan's: point_vulkan_at_bundled_moltenvk): the first
// thing a program linking the engine does, before it starts any thread.
// After the start (choose_process_gpu's VML_GPU is the last change) the
// environment is never changed: on macOS and Linux a setenv beside another
// thread's program start (posix_spawn reads `environ`) or getenv can read
// memory the setenv freed ("could not start ffmpeg (Bad address)").
void prepare_process_environment();

// When this process was started as an isolated task (isolated.h: this program
// again, with isolated_argument, a task's name and its request file): runs the
// task and returns its exit code. The task decodes with D3D11VA on the GPU its
// parent chose (it inherits VML_GPU, gpu_choice.h) and never reads the
// settings: a GPU chosen in Settings during a run would otherwise move the
// run's later passes to it. Otherwise makes this program the one isolated
// tasks run in, and returns nothing. `more_tasks`: the program's own tasks
// beside the app's (the tests' program has some).
std::optional<int> run_if_isolated_task(const std::vector<std::string>& words,
                                        std::span<const IsolatedTask> more_tasks = {});

// Where the GPU a process scores on was chosen.
enum class GpuChoiceSource {
    command_line,  // the command line's --gpu
    environment,   // VML_GPU, set before this process started
    settings,      // Settings' GPU (automatic when it is empty)
    automatic,     // nothing chose one
};

// Chooses the GPU this process scores on, which the processes it starts
// inherit: `asked` (the command line's --gpu; "auto" for automatic) beats the
// one the environment names, which beats `from_settings` (Settings::gpu, given
// only for work that scores or lists GPUs). Then makes the choice the name of
// a GPU DirectX lists (resolve_chosen_gpu) and decodes with D3D11VA on it
// (use_d3d11va_adapter). Once, as the process starts, before any FFmpeg
// command is made.
GpuChoiceSource choose_process_gpu(const std::optional<std::string>& asked,
                                   const std::optional<std::string>& from_settings);

}  // namespace vml

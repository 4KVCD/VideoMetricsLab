// The child's side of a process of its own (isolated.h): becoming a child, its messages to
// its parent, and the tasks it can run.

#include "isolated_parts.h"

#include <nlohmann/json.hpp>

#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <ios>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vml/app_log.h"
#include "vml/av2_probe.h"
#include "vml/cancel.h"
#include "vml/decoder_choice.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_share.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/perceptual_cpu.h"
#include "vml/platform/console.h"
#include "vml/platform/paths.h"
#include "vml/platform/process.h"
#include "vml/platform/this_process.h"
#include "vml/range_seek_proof.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_v1_check.h"
#include "vml/vmaf_vulkan.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml {

using namespace isolated_parts;

namespace {

// The child's side: its parent's ask to stop (isolated_stop_token). Never destroyed: the thread that cancels it may
// do so while this process exits.
CancelToken& stop_token() {
    static CancelToken* const token = new CancelToken;
    return *token;
}

}  // namespace

const CancelToken& isolated_stop_token() { return stop_token(); }

void send_isolated_message(const nlohmann::json& message) {
    const std::string line =
        std::string(message_mark) + message.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    // One line at a time: the run's threads say their statuses and logs at once (DetectionStatus's thread)
    static std::mutex writing;
    const std::lock_guard lock(writing);
    platform::write_text(platform::Stream::output, line);
}

namespace {

// Makes this process a child (its files are given with its task: report_crashes_to).
void become_child() {
    platform::crash_quietly();  // its parent reports a crash; no dialog waits for the user
    // What it starts (FFmpeg) is ended and paused with it, by its parent's
    // Cancel and Pause.
    platform::start_programs_in_this_group();
    // Its log's lines go to the app that started it, which writes them.
    app_log::forward_lines([](int level, std::string_view name, std::string_view text) {
        send_isolated_message({{"log", {{"name", std::string(name)}, {"level", level}, {"text", std::string(text)}}}});
    });
    // Its parent asks it to stop by a line on its standard input (ChildProcess::ask_to_stop), or its end.
    platform::on_standard_input([] { stop_token().cancel(); });
}

// Where a crash happened, for the parent to put in its log (from `folder`): a crash ends this process before it
// could send anything.
void report_crashes_into(const std::filesystem::path& folder) {
    platform::report_crashes_to(folder / crash_report_name);
}

// A child started ahead's warm-up (ChildWarmUp). What fails is left to the task's own first use, which reports it.
void warm_up(ChildWarmUp what) {
    if (what.vulkan) {
        try {
            static_cast<void>(vulkan_devices());
        } catch (const std::exception&) {
        }
    }
    // Whatever the task: a CPU pass may decode with VideoToolbox too. Nothing off a Mac (hardware_decoding.h).
    warm_video_toolbox();
}

int run_task(std::string_view task, const std::filesystem::path& request_file,
             std::span<const IsolatedTask> more_tasks);

}  // namespace

int run_isolated_task(std::string_view task, const std::filesystem::path& request_file,
                      std::span<const IsolatedTask> more_tasks) {
    become_child();
    report_crashes_into(request_file.parent_path());
    return run_task(task, request_file, more_tasks);
}

int run_waiting_task(std::string_view warm_up_argument, const std::string& pipe_path,
                     std::span<const IsolatedTask> more_tasks) {
    become_child();
    // Opened at once: its parent made the pipe before starting it, and holds its writing end.
    std::ifstream tasks(platform::path_from_text(pipe_path), std::ios::binary);
    std::string task;
    std::string folder;
    {
        // The task waits for the warm-up (the future's end), as it would for its own first use of the drivers.
        const std::future<void> warming =
            std::async(std::launch::async, [what = warm_up_from(warm_up_argument)] { warm_up(what); });
        if (!tasks || !std::getline(tasks, task) || task.empty() || !std::getline(tasks, folder) || folder.empty()) {
            return 0;  // its parent closed the pipe: not needed
        }
    }
    const std::filesystem::path files = platform::path_from_text(folder);
    report_crashes_into(files);
    send_isolated_message({{"started", true}});
    return run_task(task, files / request_name, more_tasks);
}

namespace {

// The app's tasks: the GPU probes, the passes and the picture feed.
constexpr IsolatedTask app_tasks[] = {
    {"vulkan-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const VulkanProbe probe = probe_vulkan();
         return {{"available", probe.available},
                 {"device", probe.device ? nlohmann::json(*probe.device) : nlohmann::json(nullptr)},
                 {"text", probe.text},
                 {"failed", probe.failed}};
     }},
    {"vmaf-v1-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const V1Probe probe = probe_v1();
         return {{"available", probe.available},
                 {"text", probe.text},
                 {"failed", probe.failed},
                 {"lasting", probe.lasting},
                 {"speed", probe.speed}};
     }},
    {"cuda-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const CudaProbe probe = probe_cuda();
         return {{"available", probe.available}, {"text", probe.text}};
     }},
    {"cpu-perceptual", cpu_perceptual_task},
    {"vship-pass", vship_pass_task},
    {"av2-probe", [](const nlohmann::json& request, const std::filesystem::path&) { return av2_probe_task(request); }},
    {"gpu-kind",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const std::optional<bool> small = chosen_gpu_small_integrated();
         return {{"available", small.has_value()}, {"small_integrated", small.value_or(false)}};
     }},
    {"nvdec-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         return {{"h264_10bit", nvidia_decodes_10bit_h264()}, {"other_chroma", other_chroma_decoded(nvidia_decoder)}};
     }},
    {"vpl-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         return {{"other_chroma", other_chroma_decoded(intel_decoder)}};
     }},
    {"vulkan-prores-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         return {{"decodes", vulkan_decodes_prores()}};
     }},
    {"vship-probe",
     [](const nlohmann::json& request, const std::filesystem::path&) {
         SkippedGpus skipped;
         for (const nlohmann::json& skip : request.value("skip", nlohmann::json::array())) {
             skipped.emplace_back(skip.at(0).get<int>(), skip.at(1).get<std::string>());
         }
         return vship_probe_result(probe_vship_device(
             vship_build_from(request.value("vship_build", std::string())), skipped,
             [](int gpu_id, const std::string& name) { send_isolated_message({{"checking", {gpu_id, name}}}); }));
     }},
    {"gpu-run", scoring_task},
    {"cpu-metrics", scoring_task},
    {"grain-feed",
     [](const nlohmann::json& request, const std::filesystem::path&) {
         return picture_feed_task(request, [](const nlohmann::json& message) { send_isolated_message(message); });
     }},
    // For the window's self-test: that a process of its own starts.
    {"process-id",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json { return platform::process_id(); }},
};

// The task named `name`: the app's, else one of `more_tasks`.
const IsolatedTask* find_task(std::string_view name, std::span<const IsolatedTask> more_tasks) {
    for (const std::span<const IsolatedTask> tasks : {std::span<const IsolatedTask>(app_tasks), more_tasks}) {
        for (const IsolatedTask& task : tasks) {
            if (task.name == name) {
                return &task;
            }
        }
    }
    return nullptr;
}

int run_task(std::string_view task, const std::filesystem::path& request_file,
             std::span<const IsolatedTask> more_tasks) {
    int exit_code = 0;
    try {
        std::ifstream file(request_file, std::ios::binary);
        const nlohmann::json request = nlohmann::json::parse(file);
        apply_parent_notes(request);
        const IsolatedTask* found = find_task(task, more_tasks);
        if (found == nullptr) {
            throw std::invalid_argument("there is no task " + std::string(task));
        }
        stop_token().throw_if_cancelled();  // asked to stop before its task began
        const nlohmann::json result = found->run(request, request_file.parent_path());
        // The seeks' proofs it made, for its parent's later passes: before its result, after which it is ended.
        if (const std::vector<std::filesystem::path> videos = request_videos(request); !videos.empty()) {
            send_isolated_message({{"range_proofs", range_proofs_json(range_proofs_of(videos))}});
        }
        send_isolated_message({{"result", result}});
    } catch (const std::exception& error) {
        send_isolated_message(child_error_json(error));
        exit_code = 1;
    }
    if (stuck_decoders() > 0) {
        // A decoder never finished closing, and its thread holds the
        // driver's locks, which a normal exit, unloading every library in
        // turn, could wait on forever. What the parent needs has been sent.
        platform::end_process_now(exit_code);
    }
    return exit_code;
}

}  // namespace

}  // namespace vml

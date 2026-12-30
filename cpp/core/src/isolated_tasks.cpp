// Child-process side of isolated.h: child initialization, parent messaging, and task dispatch.

#include "isolated_parts.h"
#include "vml/decode_timing.h"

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
#include <utility>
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
#include "vml/structural_gpu.h"
#include "vml/direct_builtin.h"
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

// Child-side cancellation token triggered when the parent signals stdin. Intentionally leaked
// so the stdin listener thread can safely cancel it during process exit.
CancelToken& stop_token() {
    static CancelToken* const token = new CancelToken;
    return *token;
}

}  // namespace

const CancelToken& isolated_stop_token() { return stop_token(); }

void send_isolated_message(const nlohmann::json& message) {
    const std::string line =
        std::string(message_mark) + message.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    // Serialize writes so concurrent status/log threads do not interleave partial JSON lines.
    static std::mutex writing;
    const std::lock_guard lock(writing);
    platform::write_text(platform::Stream::output, line);
}

namespace {

// Configures this process as an isolated child (crash suppression, job group, log forwarding, stdin cancel).
void become_child() {
    platform::crash_quietly();  // Suppress OS crash dialogs; parent logs the crash.
    // Put subprocesses (e.g. FFmpeg) in this job group so parent Cancel/Pause propagates to them.
    platform::start_programs_in_this_group();
    // Forward log entries to the parent process over stdout.
    app_log::forward_lines([](int level, std::string_view name, std::string_view text) {
        send_isolated_message({{"log", {{"name", std::string(name)}, {"level", level}, {"text", std::string(text)}}}});
    });
    // Trigger stop_token() when the parent writes to or closes stdin (ChildProcess::ask_to_stop).
    platform::on_standard_input([] { stop_token().cancel(); });
}

// Writes crash stack traces into `folder` so the parent can log them after an unexpected exit.
void report_crashes_into(const std::filesystem::path& folder) {
    platform::report_crashes_to(folder / crash_report_name);
}

// Pre-warms GPU drivers in a standby child; errors are ignored here and reported on actual task use.
void warm_vulkan() {
    try {
        static_cast<void>(vulkan_devices());
    } catch (const std::exception&) {
    }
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
    // Open the handoff pipe created by the parent before launching this child.
    std::ifstream tasks(platform::path_from_text(pipe_path), std::ios::binary);
    std::string task;
    std::string folder;
    const auto what = warm_up_from(warm_up_argument);
    // Keep the future through run_task. VideoToolbox can initialize while
    // the task starts, and its once_flag also covers the task's own warm-up.
    // Do not block handoff. The scorer uses this same instance once ready.
    const std::future<void> structural =
        what.structural ? std::async(std::launch::async, warm_structural_gpu) : std::future<void>{};
    const std::future<void> apple =
        what.video_toolbox ? std::async(std::launch::async, warm_video_toolbox) : std::future<void>{};
    {
        // Finish any requested Vulkan enumeration before using the device list.
        const std::future<void> warming =
            what.vulkan ? std::async(std::launch::async, warm_vulkan) : std::future<void>{};
        if (!tasks || !std::getline(tasks, task) || task.empty() || !std::getline(tasks, folder) || folder.empty()) {
            return 0;  // Parent closed the pipe without assigning a task.
        }
    }
    const std::filesystem::path files = platform::path_from_text(folder);
    report_crashes_into(files);
    send_isolated_message({{"started", true}});
    return run_task(task, files / request_name, more_tasks);
}

namespace {

// Built-in isolated tasks: GPU probes, scoring passes, and picture feeds.
constexpr IsolatedTask app_tasks[] = {
    {"vulkan-probe",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         if (request.contains("device12")) {
             return {{"available", vulkan_12_bit_matches(request.at("device12").get<int>())}};
         }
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
    {"cpu-perceptual", direct_builtin_task},  // legacy IPC task name kept for compatibility
    {"vship-pass", vship_pass_task},
    {"av2-probe", [](const nlohmann::json& request, const std::filesystem::path&) { return av2_probe_task(request); }},
    {"gpu-kind",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         // Structural-only previews have no VMAF probe. Resolve the same Vulkan
         // selection as the scorer without running a frame or opening a device.
         if (request.value("name_only", false)) {
             const auto gpu = chosen_vulkan_device(vulkan_devices());
             return {{"name", gpu ? gpu->name : std::string{}}};
         }
         const std::optional<bool> small = chosen_gpu_small_integrated();
         return {{"available", small.has_value()}, {"small_integrated", small.value_or(false)}};
     }},
    {"nvdec-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         // Resolve visibility here in the worker so the parent can plan
         // the input and filter graph together without loading CUDA.
         if (!chosen_cuda_device()) return {{"device_missing", true}};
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
    // Used by the GUI self-test to verify isolated child startup.
    {"process-id",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json { return platform::process_id(); }},
};

// Looks up a task by name in `app_tasks`, then `more_tasks`.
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
        const auto imported = range_proof_count();
        if (is_pass_task(task)) {
            app_log::Logger("vml.isolated").mark(std::string(task) + " worker ready");
        }
        const IsolatedTask* found = find_task(task, more_tasks);
        if (found == nullptr) {
            throw std::invalid_argument("there is no task " + std::string(task));
        }
        stop_token().throw_if_cancelled();  // Honor stop signal received before task execution began.
        if (is_pass_task(task) && request.value("time_decoder", false)) {
            static decode_timing::Pair timing;  // One task per isolated process.
            decode_timing::worker = &timing;
        }
        nlohmann::json result = found->run(request, request_file.parent_path());
        // Most workers only reuse proofs supplied by the parent.
        if (range_proof_count() != imported) {
            const auto proofs = range_proofs_of(request_videos(request));
            if (!proofs.empty()) send_isolated_message({{"range_proofs", range_proofs_json(proofs)}});
        }
        nlohmann::json reply;
        reply["result"] = std::move(result);
        if (decode_timing::worker) {
            if (const auto measurement = decode_timing::worker->measured()) {
                reply["decoder"] = {{"pairs", measurement->pairs}, {"fps", measurement->fps}};
            }
        }
        send_isolated_message(reply);
    } catch (const std::exception& error) {
        send_isolated_message(child_error_json(error));
        exit_code = 1;
    }
    if (stuck_decoders() > 0) {
        // A hung decoder close thread may hold driver locks that deadlock normal DLL unload; exit immediately.
        platform::end_process_now(exit_code);
    }
    return exit_code;
}

}  // namespace

}  // namespace vml

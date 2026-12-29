#include "vml/gpu_checks.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "vml/app_log.h"
#include "vml/build_info.h"
#include "vml/isolated.h"
#include "vml/libvmaf.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/stored_file.h"
#include "vml/temp_files.h"
#include "vml/vmaf_vulkan.h"
#include "vml/vship.h"

namespace vml {
namespace {

// Max cached GPU probe answers kept on disk (LRU cap).
constexpr std::size_t kept_answers = 16;

// Serializes read-modify-write access to gpu_checks.json across probe threads.
std::mutex file_mutex;
std::atomic<bool> read_only{false};

// Returns [path, size, modified_ns] for `file`, or null if unreadable.
nlohmann::json stamp(const std::filesystem::path& file) {
    const std::optional<platform::FileStamp> read = platform::file_stamp(file);
    return read ? nlohmann::json{platform::path_text(file), read->size, read->modified_ns} : nlohmann::json(nullptr);
}

// The values of "library_path" anywhere in a manifest: a driver's ("ICD"),
// a layer's ("layer"), each of a list's ("layers").
void add_library_paths(const nlohmann::json& value, std::vector<std::string>& paths) {
    if (value.is_object()) {
        for (const auto& [name, item] : value.items()) {
            if (name == "library_path" && item.is_string()) {
                paths.push_back(item.get<std::string>());
            } else {
                add_library_paths(item, paths);
            }
        }
    } else if (value.is_array()) {
        for (const nlohmann::json& item : value) {
            add_library_paths(item, paths);
        }
    }
}

// The answers a gpu_checks.json holds, oldest first; none when it was not read or is not one.
nlohmann::json answers_in(const nlohmann::json& content) {
    return content.is_object() && content.contains("answers") && content["answers"].is_array()
               ? content["answers"]
               : nlohmann::json::array();
}

// Collects environment variables that affect GPU/driver selection or test behavior.
nlohmann::json steering_environment() {
    nlohmann::json values = nlohmann::json::array();
    for (const char* prefix : {"VK_", "VMAF_FAST_TEST_"}) {
        for (std::string& variable : platform::environment_starting_with(prefix)) {
            values.push_back(std::move(variable));
        }
    }
    for (const char* name : {"VML_GPU", "VML_GPU_VENDOR", "VML_VMAF_VULKAN_DEVICE", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                             "ROCR_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR", "VML_VULKAN_PRORES"}) {
        if (const std::optional<std::string> value = platform::environment_variable(name)) {
            values.push_back(std::string(name) + "=" + *value);
        }
    }
    return values;
}

// The stamps of the files the checks run: this program (the checks' code),
// the GPU libraries they load, the VMAF v1 models they score with.
nlohmann::json check_files() {
    nlohmann::json files = nlohmann::json::array();
    if (const std::optional<std::filesystem::path> program = isolation_program()) {
        files.push_back(stamp(*program));
    }
    files.push_back(stamp(vulkan_engine_path()));
    files.push_back(stamp(libvmaf_folder() / platform::shared_library_name("libvmaf")));
    files.push_back(stamp(vship_library_path(VshipBuild::fast)));
    files.push_back(stamp(vship_library_path(VshipBuild::stock)));
    std::error_code error;
    for (const auto& model : std::filesystem::directory_iterator(resource_folder() / "models", error)) {
        files.push_back(stamp(model.path()));
    }
    return files;
}

// Captures machine fingerprint (app build, GPU binaries, adapters, drivers,
// Vulkan manifests, steering env vars) once per process without loading Vulkan/CUDA.
const std::optional<nlohmann::json>& this_pc() {
    static const std::optional<nlohmann::json> pc = []() -> std::optional<nlohmann::json> {
        const std::optional<platform::GpuDriverFacts> facts = platform::gpu_driver_facts();
        if (!facts) {
            return std::nullopt;
        }
        nlohmann::json driver_files = nlohmann::json::array();
        for (const std::filesystem::path& file : facts->driver_files) {
            driver_files.push_back(stamp(file));
        }
        std::vector<std::filesystem::path> manifests = facts->vulkan_manifests;
        std::sort(manifests.begin(), manifests.end());
        return nlohmann::json{{"app", std::string(VML_VERSION) + " " + build_commit()},
                              {"files", check_files()},
                              {"gpus", facts->gpus},
                              {"vulkan", vulkan_manifest_stamps(manifests)},
                              {"driver_files", driver_files},
                              {"environment", steering_environment()}};
    }();
    return pc;
}

}  // namespace

void read_only_gpu_checks() { read_only = true; }

std::filesystem::path gpu_checks_file() { return Settings::file().parent_path() / "gpu_checks.json"; }

nlohmann::json vulkan_manifest_stamps(const std::vector<std::filesystem::path>& manifests) {
    nlohmann::json stamps = nlohmann::json::array();
    for (const std::filesystem::path& manifest : manifests) {
        nlohmann::json entry = {{"manifest", stamp(manifest)}};
        std::ifstream in(manifest, std::ios::binary);
        std::vector<std::string> libraries;
        add_library_paths(nlohmann::json::parse(in, nullptr, false), libraries);
        nlohmann::json library_stamps = nlohmann::json::array();
        for (const std::string& library : libraries) {
            // Relative paths with a directory are resolved against the manifest folder;
            // bare library names are recorded as-is.
            const std::filesystem::path path = platform::path_from_text(library);
            library_stamps.push_back(path.has_parent_path() ? stamp(manifest.parent_path() / path)
                                                            : nlohmann::json(library));
        }
        entry["libraries"] = std::move(library_stamps);
        stamps.push_back(std::move(entry));
    }
    return stamps;
}

bool gpu_check_lasts(std::string_view task, const nlohmann::json& answer) {
    if (!answer.is_object()) {
        return false;
    }
    if (task == "vship-probe") {
        return answer.contains("device") && answer["device"].is_object();
    }
    if (task == "nvdec-probe") {
        return answer.value("h264_10bit", nlohmann::json()).is_boolean();
    }
    if (task == "vpl-probe") {
        return answer.value("other_chroma", nlohmann::json()).is_array();
    }
    if (task == "vulkan-prores-probe") {
        return answer.value("decodes", nlohmann::json()).is_boolean();
    }
    // "speed" is VMAF v1's alone (V1Probe::speed): false may be one disturbed check, so it is asked again.
    return answer.value("available", false) && !answer.value("failed", false) && answer.value("speed", true);
}

std::optional<nlohmann::json> saved_gpu_check(const std::filesystem::path& file, const nlohmann::json& key) {
    // Lock reads too so Windows doesn't reject atomic replacement while another thread reads.
    const std::lock_guard lock(file_mutex);
    for (const nlohmann::json& entry : answers_in(read_stored_json(file).content)) {
        if (entry.is_object() && entry.value("key", nlohmann::json()) == key && entry.contains("answer")) {
            return entry["answer"];
        }
    }
    return std::nullopt;
}

void save_gpu_check(const std::filesystem::path& file, const nlohmann::json& key, const nlohmann::json& answer) {
    const std::lock_guard lock(file_mutex);
    const auto [state, saved] = read_stored_json(file);
    if (state == StoredState::unreadable) {
        return;  // written over, every other check's answer would be lost; this check runs again next start
    }
    nlohmann::json answers = answers_in(saved);
    answers.erase(std::remove_if(answers.begin(), answers.end(),
                                 [&key](const nlohmann::json& entry) {
                                     return !entry.is_object() || entry.value("key", nlohmann::json()) == key;
                                 }),
                  answers.end());
    answers.push_back({{"key", key}, {"answer", answer}});
    if (answers.size() > kept_answers) {
        answers.erase(answers.begin(), answers.end() - static_cast<std::ptrdiff_t>(kept_answers));
    }
    const nlohmann::json content = {{"answers", answers}};
    std::error_code ignored;
    std::filesystem::create_directories(file.parent_path(), ignored);
    try {
        write_file_whole(file, [&](std::ostream& out) { out << content.dump() << '\n'; });
    } catch (const std::runtime_error&) {
        // Not saved: the check runs again next start.
    }
}

nlohmann::json gpu_check_key(nlohmann::json pc, std::string_view task, nlohmann::json request) {
    if (request.is_object()) {
        request.erase("skip");
    }
    pc["check"] = {{"task", task}, {"request", std::move(request)}};
    return pc;
}

nlohmann::json run_gpu_check(std::string_view task, std::string_view what, const nlohmann::json& request,
                             const CancelToken& cancel, const std::function<void(const nlohmann::json&)>& on_message) {
    cancel.throw_if_cancelled();
    std::optional<nlohmann::json> key;
    if (const std::optional<nlohmann::json>& pc = this_pc()) {
        key = gpu_check_key(*pc, task, request);
        if (std::optional<nlohmann::json> saved = saved_gpu_check(gpu_checks_file(), *key)) {
            app_log::write(app_log::Level::info, "vml.gpu_checks",
                           std::string(what) + ": the answer of an earlier start, on this GPU and driver");
            return std::move(*saved);
        }
    }
    nlohmann::json answer = run_isolated(task, what, request, on_message, cancel);
    if (!read_only && key && gpu_check_lasts(task, answer)) {
        save_gpu_check(gpu_checks_file(), *key, answer);
    }
    return answer;
}

namespace {
// Monotonic process-wide flag set once any Vulkan probe succeeds; atomic so
// scoring passes can read it lock-free while other probes hold their locks.
std::atomic<bool> vulkan_proven_here{false};
}  // namespace

void note_vulkan_proven() { vulkan_proven_here.store(true, std::memory_order_relaxed); }

bool vulkan_proven() { return vulkan_proven_here.load(std::memory_order_relaxed); }

void forget_gpu_checks() {
    if (read_only) return;
    const std::lock_guard lock(file_mutex);
    std::error_code error;
    if (std::filesystem::remove(gpu_checks_file(), error)) {
        app_log::write(app_log::Level::info, "vml.gpu_checks", "The GPU checks will run again at the next start");
    }
}

}  // namespace vml

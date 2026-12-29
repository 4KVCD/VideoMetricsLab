// Persistent cache for isolated GPU capability probes (~0.5-2 s each):
// caches successful GPU probes (plus definitive yes/no hardware-decoder probes)
// across launches until the app, GPU libraries, adapters, drivers, or relevant
// environment variables change. Failures and partial VMAF v1 (no SpEED) results
// are re-probed on each launch.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "vml/cancel.h"

namespace vml {

// Read saved hardware answers without modifying them for the rest of this
// process. Called before the CLI preview launches any probe threads.
void read_only_gpu_checks();

// Path to gpu_checks.json stored alongside the settings file.
std::filesystem::path gpu_checks_file();

// Runs an isolated GPU probe (`vulkan-probe`, `cuda-probe`, `vmaf-v1-probe`,
// `vship-probe`, `nvdec-probe`, `vpl-probe`, `vulkan-prores-probe`, or
// `gpu-kind`), returning a cached answer if valid for the current environment
// and persisting cacheable results (gpu_check_lasts). Throws run_isolated errors or Cancelled.
nlohmann::json run_gpu_check(std::string_view task, std::string_view what, const nlohmann::json& request,
                             const CancelToken& cancel,
                             const std::function<void(const nlohmann::json&)>& on_message = {});

// Builds the cache key from machine fingerprint `pc`, `task`, and `request`
// (omitting skipped-GPU lists so a retried Vship probe caches under the original
// request and skips the crashing GPU on future startups).
nlohmann::json gpu_check_key(nlohmann::json pc, std::string_view task, nlohmann::json request);

// Tracks whether Vulkan has been verified working on the chosen GPU in this
// process (gates loading the Vulkan driver in-process for free-memory queries).
void note_vulkan_proven();
bool vulkan_proven();

// Deletes gpu_checks.json so all GPU probes re-run (called after a GPU fault
// or when running explicit diagnostics like self-test / `vml-cli devices`).
void forget_gpu_checks();

// Returns true if `answer` for `task` should be cached across restarts (passing
// GPU probes, and definitive yes/no decoder capability probes).
bool gpu_check_lasts(std::string_view task, const nlohmann::json& answer);

// Looks up `key` in `file`, returning std::nullopt if missing, unreadable, or corrupt.
std::optional<nlohmann::json> saved_gpu_check(const std::filesystem::path& file, const nlohmann::json& key);

// Atomically persists `answer` under `key` in `file` (retaining recent entries
// for multi-GPU / driver switches); silently ignores write errors.
void save_gpu_check(const std::filesystem::path& file, const nlohmann::json& key, const nlohmann::json& answer);

// Returns file metadata stamps (path, size, mtime) for Vulkan ICD manifests
// and the driver libraries they reference.
nlohmann::json vulkan_manifest_stamps(const std::vector<std::filesystem::path>& manifests);

}  // namespace vml

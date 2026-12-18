// Shared fallback handling when an in-app decoder fails mid-pass (used by GPU
// VMAF, CPU metrics, Vship, and GPU-fed CPU perceptual passes): logging, status
// notifications, and decoder state updates before the caller retries.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/run_errors.h"

namespace vml {

// Records that a pair must use FFmpeg decoding for subsequent passes and
// notifies the run via `on_status` (used after repeated packet timestamps).
void refuse_app_decoding(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const StatusCallback& on_status);

// Handles a mid-pass Vulkan decoder failure in pass `where` (e.g., "the Vship
// pass"): logs the error, emits decoder_fallback, and disables that Vulkan
// decoder for the run so the retry uses the app's CPU decoder while other GPU
// decoders remain trusted.
void fall_back_to_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                          const StatusCallback& on_status);
// Disables the named Vulkan decoder (`vvdec-vulkan` or `vulkan-prores`) for the run.
void turn_off_vulkan_decoder(std::string_view decoder, const std::string& reason, const StatusCallback& on_status);

// Logs and reports fallback to the app's CPU decoder for a non-Vulkan GPU
// decoder (used with other_chroma_on_the_cpu).
void say_decoded_on_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                            const StatusCallback& on_status);

// Handles a mid-pass in-app decoder failure that falls back to FFmpeg (VVC
// still uses CPU VVdeC): logs with prefix `failed`, marks `repeating` via
// refuse_app_decoding() if timestamps repeated, and emits decoder_fallback.
// Callers separately distrust GPU decoding if error.gpu_decoder() is set.
void fall_back_to_ffmpeg(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                         const StatusCallback& on_status,
                         const std::pair<std::filesystem::path, std::filesystem::path>* repeating = nullptr);

// Builds a retry HardwareDecoding plan that moves non-4:2:0 GPU-decoded videos
// to the app's CPU decoder (faster than FFmpeg pipes); moves both videos if
// `gpu_wrong` is true. Returns std::nullopt if no video qualifies (caller falls
// back to FFmpeg).
std::optional<HardwareDecoding> other_chroma_on_the_cpu(const HardwareDecoding& decoding, const VideoInfo& source,
                                                        const VideoInfo& distorted, bool gpu_wrong);

// Retries a child-process pass `attempt(vvdec_used)` once with Vulkan decoders
// disabled if it crashes or throws a recoverable runtime_error while using
// vvdec-vulkan or vulkan-prores. Rethrows GpuMetricsFailed, fatal run errors,
// and second failures immediately.
template <class Attempt>
auto again_without_vulkan_decoders(const Attempt& attempt, const HardwareDecoding& decoding,
                                   const StatusCallback& on_status) {
    for (bool retried = false;; retried = true) {
        bool vvdec_used = false;
        try {
            return attempt(vvdec_used);
        } catch (const GpuMetricsFailed&) {
            throw;
        } catch (const std::runtime_error& error) {
            const HardwareDecoding now = decoding_now(decoding);
            const bool prores = now.source == vulkan_prores_hwaccel || now.distorted == vulkan_prores_hwaccel;
            const bool vvc = vvdec_used && !vvdec_turned_off();
            if (ends_the_run(error) || retried || !(prores || vvc)) {
                throw;
            }
            const std::string reason = std::string("its pass failed: ") + error.what();
            if (vvc) {
                turn_off_vvdec(reason, on_status);
            }
            if (prores) {
                turn_off_vulkan_prores(reason, on_status);
            }
        }
    }
}

// Returns true if a GPU task that failed concurrently with other GPU tasks
// should retry solo on the GPU (and reports the retry via `on_status`).
bool retry_alone_on_gpu(const CancelToken& cancel, const std::vector<std::string>& metrics,
                        const StatusCallback& on_status);

}  // namespace vml

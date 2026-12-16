// A pass whose app decoders fail, the same at every pass that decodes in the app (score_plan_as_planned for VMAF on
// the GPU and the CPU's metrics, remade_vship_pass for Vship, score_cpu_task's GPU feeds for SSIMULACRA2 and
// Butteraugli on the CPU): what is logged, said (the run's statuses) and switched for the run before the pass is
// made again another way. Each pass keeps what "again" means for it, and its own extras.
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

// The pair's later passes decode with FFmpeg, in this process and (told: app_decoding_refused) in the run's, as
// after the app's decoder failed on a video whose packets repeat timestamps.
void refuse_app_decoding(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const StatusCallback& on_status);

// One of the app's Vulkan decoders (decodes_with_vulkan(error.backend())) failed partway, in the pass `where` ("the
// Vship pass"): logged on the pass's `log`, said (decoder_fallback), and turned off for the run. The pass is then made
// again with the app's decoder on the CPU; the other GPU decoders stay trusted.
void fall_back_to_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                          const StatusCallback& on_status);
// The Vulkan decoder `decoder` turned off for the run (turn_off_vvdec, turn_off_vulkan_prores), for `reason`.
void turn_off_vulkan_decoder(std::string_view decoder, const std::string& reason, const StatusCallback& on_status);

// The same of another GPU's decoder whose video the app's CPU decoder takes next (other_chroma_on_the_cpu): logged
// and said.
void say_decoded_on_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                            const StatusCallback& on_status);

// Another of the app's decoders failed partway: logged as `failed` ("Decoding in the Vship pass failed") on the
// pass's `log`; where it says the packets repeat timestamps, the pair `repeating` (source, test video) refused
// the app's decoding (refuse_app_decoding; nullptr: not noted); and said (decoder_fallback). The pass is then made
// again with FFmpeg decoding the videos (VVC still with the app's VVdeC), its caller distrusting a GPU's decoder
// (distrust_failed_decoder).
void fall_back_to_ffmpeg(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                         const StatusCallback& on_status,
                         const std::pair<std::filesystem::path, std::filesystem::path>* repeating = nullptr);

// What a pass whose decoders refused or failed is made again with, where `decoding` has a GPU decode a video that is
// not 4:2:0: that video on the app's CPU decoder, which takes every such one, rather than FFmpeg's slower pipes; both
// videos where the GPU's decoder was found wrong (`gpu_wrong`: GpuDecodeFailedError::gpu_decoder). Nothing where it
// has none: FFmpeg's then.
std::optional<HardwareDecoding> other_chroma_on_the_cpu(const HardwareDecoding& decoding, const VideoInfo& source,
                                                        const VideoInfo& distorted, bool gpu_wrong);

// A pass run in a process of its own, `attempt(vvdec_used)`, that decoded with one of the app's Vulkan decoders
// (vvdec-vulkan where it sets vvdec_used, FFmpeg's where the run's plan `decoding` has it) and then failed or crashed (a
// std::runtime_error that does not end the run) where it did not turn that decoder off itself: made once more with it
// off (the app's decoders on the CPU). Its other failures, a second, and one of the GPU's metrics beside VMAF
// (GpuMetricsFailed), which no decoder mends, are thrown as they are.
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

// Whether a GPU task whose `metrics` failed beside other GPU tasks runs again on the GPU alone (gpu_retry_alone),
// the run told so (gpu_retry_alone_status).
bool retry_alone_on_gpu(const CancelToken& cancel, const std::vector<std::string>& metrics,
                        const StatusCallback& on_status);

}  // namespace vml

// A pass whose app decoders fail, the same at every pass that decodes in the app (score_plan_as_planned for VMAF on
// the GPU and the CPU's metrics, remade_vship_pass for Vship, score_cpu_task's GPU feeds for SSIMULACRA2 and
// Butteraugli on the CPU): what is logged, said (the run's statuses) and switched for the run before the pass is
// made again another way. Each pass keeps what "again" means for it, and its own extras.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_frames.h"
#include "vml/run_errors.h"

namespace vml {

// The pair's later passes decode with FFmpeg, in this process and (told: app_decoding_refused) in the run's, as
// after the app's decoder failed on a video whose packets repeat timestamps.
void refuse_app_decoding(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const StatusCallback& on_status);

// vvdec-vulkan failed partway: logged as `failed` ("vvdec-vulkan failed in the Vship pass") on the pass's `log`,
// said (decoder_fallback), and turned off for the run (turn_off_vvdec). The pass is then made again with the
// app's VVdeC on the CPU; the other GPU decoders stay trusted.
void fall_back_to_vvdec_cpu(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                            const StatusCallback& on_status);

// Another of the app's decoders failed partway: logged as `failed` ("Decoding in the Vship pass failed") on the
// pass's `log`; where it says the packets repeat timestamps, the pair `repeating` (source, test video) refused
// the app's decoding (refuse_app_decoding; nullptr: not noted); and said (decoder_fallback). The pass is then made
// again with FFmpeg decoding the videos (VVC still with the app's VVdeC), its caller distrusting a GPU's decoder
// (distrust_failed_decoder).
void fall_back_to_ffmpeg(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                         const StatusCallback& on_status,
                         const std::pair<std::filesystem::path, std::filesystem::path>* repeating = nullptr);

// A pass run in a process of its own, `attempt(vvdec_used)`, that opened vvdec-vulkan (vvdec_used) and then failed or
// crashed (a std::runtime_error that does not end the run) where it did not turn vvdec-vulkan off itself: made once
// more with vvdec-vulkan off (the app's VVdeC on the CPU). Its other failures, and a second, are thrown as they are.
template <class Attempt>
auto again_without_vvdec(const Attempt& attempt, const StatusCallback& on_status) {
    for (bool retried = false;; retried = true) {
        bool vvdec_used = false;
        try {
            return attempt(vvdec_used);
        } catch (const std::runtime_error& error) {
            if (ends_the_run(error) || retried || !vvdec_used || vvdec_turned_off()) {
                throw;
            }
            turn_off_vvdec(std::string("its pass failed: ") + error.what(), on_status);
        }
    }
}

// Whether a GPU task whose `metrics` failed beside other GPU tasks runs again on the GPU alone (gpu_retry_alone),
// the run told so (gpu_retry_alone_status).
bool retry_alone_on_gpu(const CancelToken& cancel, const std::vector<std::string>& metrics,
                        const StatusCallback& on_status);

}  // namespace vml

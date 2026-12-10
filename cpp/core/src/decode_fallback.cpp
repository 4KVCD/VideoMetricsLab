#include "vml/decode_fallback.h"

#include "vml/gpu_share.h"
#include "vml/platform/system.h"

namespace vml {

void refuse_app_decoding(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const StatusCallback& on_status) {
    note_app_decoding_refused(source, distorted);
    if (on_status) {
        on_status({platform::path_text(source) + "\n" + platform::path_text(distorted), StatusKind::app_decoding_refused});
    }
}

void fall_back_to_vvdec_cpu(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                            const StatusCallback& on_status) {
    log.warning(std::string(failed) + "; decoding with VVdeC on the CPU instead: " + error.what());
    if (on_status) {
        on_status({decoding_failed_status(error, "with VVdeC on the CPU"), StatusKind::decoder_fallback, Activity::none,
                   Restart::other_decoder});
    }
    turn_off_vvdec(error.what(), on_status);
}

void fall_back_to_ffmpeg(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                         const StatusCallback& on_status,
                         const std::pair<std::filesystem::path, std::filesystem::path>* repeating) {
    log.warning(std::string(failed) + "; decoding through FFmpeg instead: " + error.what());
    if (repeating != nullptr && error.kind() == DecodeFailure::timestamps_repeat) {
        refuse_app_decoding(repeating->first, repeating->second, on_status);
    }
    if (on_status) {
        on_status({decoding_failed_status(error, "through FFmpeg"), StatusKind::decoder_fallback, Activity::none,
                   Restart::other_decoder});
    }
}

bool retry_alone_on_gpu(const CancelToken& cancel, const std::vector<std::string>& metrics,
                        const StatusCallback& on_status) {
    return gpu_retry_alone(cancel, [&](bool waits) {
        if (on_status) {
            on_status(gpu_retry_alone_status(metrics, waits));
        }
    });
}

}  // namespace vml

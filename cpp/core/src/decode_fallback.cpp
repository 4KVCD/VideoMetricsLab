#include "vml/decode_fallback.h"

#include "vml/gpu_decoders.h"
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

void turn_off_vulkan_decoder(std::string_view decoder, const std::string& reason, const StatusCallback& on_status) {
    (decoder == vvdec_decoder ? turn_off_vvdec : turn_off_vulkan_prores)(reason, on_status);
}

void fall_back_to_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                          const StatusCallback& on_status) {
    const bool vvc = error.backend() == vvdec_decoder;
    const std::string instead = vvc ? "with VVdeC on the CPU" : "on the CPU";
    log.warning(std::string(vvc ? "vvdec-vulkan" : "FFmpeg's Vulkan decoder") + " failed in " + std::string(where) +
                "; decoding " + instead + " instead: " + error.what());
    if (on_status) {
        on_status(other_decoder_status(error, instead));
    }
    turn_off_vulkan_decoder(error.backend(), error.what(), on_status);
}

void say_decoded_on_the_cpu(const GpuDecodeFailedError& error, std::string_view where, const app_log::Logger& log,
                            const StatusCallback& on_status) {
    const std::string instead = "on the CPU";
    log.warning("The GPU's decoder failed in " + std::string(where) + "; decoding " + instead +
                " instead: " + error.what());
    if (on_status) {
        on_status(other_decoder_status(error, instead));
    }
}

void fall_back_to_ffmpeg(const GpuDecodeFailedError& error, std::string_view failed, const app_log::Logger& log,
                         const StatusCallback& on_status,
                         const std::pair<std::filesystem::path, std::filesystem::path>* repeating) {
    log.warning(std::string(failed) + "; decoding through FFmpeg instead: " + error.what());
    if (repeating != nullptr && error.kind() == DecodeFailure::timestamps_repeat) {
        refuse_app_decoding(repeating->first, repeating->second, on_status);
    }
    if (on_status) {
        on_status(other_decoder_status(error, "through FFmpeg"));
    }
}

std::optional<HardwareDecoding> other_chroma_on_the_cpu(const HardwareDecoding& decoding, const VideoInfo& source,
                                                        const VideoInfo& distorted, bool gpu_wrong) {
    const bool of_source = decoding.source && !downloads_from_gpu(source.pix_fmt, source.width, source.height);
    const bool of_test = decoding.distorted && !downloads_from_gpu(distorted.pix_fmt, distorted.width, distorted.height);
    if (!of_source && !of_test) {
        return std::nullopt;
    }
    if (gpu_wrong) {
        return HardwareDecoding{};
    }
    return HardwareDecoding{of_source ? std::nullopt : decoding.source, of_test ? std::nullopt : decoding.distorted};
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

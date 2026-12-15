#include "vml/decoding_trust.h"

#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "gpu_frames_parts.h"
#include "vml/gpu_decoders.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace frames_parts;

std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead) {
    const std::string what = error.backend() == software_decoder ? "Decoding in VideoMetricsLab" : "GPU decoding";
    return what + " failed (" + std::string(without_full_stop(error.what())) + "); decoding " + std::string(instead) +
           " instead…";
}

namespace {

// distrust_gpu_decoding's state: the first reason, once tripped; and whether vvdec-vulkan was turned off
// (turn_off_vvdec_vulkan), and FFmpeg's Vulkan decoder (note_vulkan_prores_failed)
std::mutex distrust_mutex;
std::optional<std::string> distrust_reason;
bool vvdec_off = false;
bool vulkan_prores_off = false;
bool range_seek_off = false;

}  // namespace

bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu) {
    return gpu_decode && vvc_on_gpu && !vvdec_turned_off();
}

void turn_off_vvdec_vulkan(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!vvdec_off) {
        vvdec_off = true;
        logger.warning("vvdec-vulkan, the GPU's VVC decoder, refused or failed (" + reason +
                       "): the rest of this run decodes VVC with VVdeC on the CPU");
    }
}

bool vvdec_turned_off() {
    const std::lock_guard lock(distrust_mutex);
    return vvdec_off;
}

void note_vulkan_prores_failed(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!vulkan_prores_off) {
        vulkan_prores_off = true;
        logger.warning("The GPU's ProRes decoder (FFmpeg's, with Vulkan) refused or failed (" + reason +
                       "): the rest of this run decodes ProRes on the CPU");
    }
}

bool vulkan_prores_turned_off() {
    const std::lock_guard lock(distrust_mutex);
    return vulkan_prores_off;
}

bool vvdec_vulkan_bundled() {
    std::error_code missing;
    return std::filesystem::is_regular_file(library_path(vvdec_decoder), missing);
}

void distrust_gpu_decoding(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!distrust_reason) {
        distrust_reason = reason;
        logger.warning("The GPU's video decoding failed (" + reason + "): nothing more of this run decodes on the GPU");
    }
}

std::optional<std::string> gpu_decoding_distrusted() {
    const std::lock_guard lock(distrust_mutex);
    return distrust_reason;
}

void trust_gpu_decoding() {
    const std::lock_guard lock(distrust_mutex);
    distrust_reason.reset();
    vvdec_off = false;
    vulkan_prores_off = false;
    range_seek_off = false;
}

bool range_seek_turned_off() {
    if (platform::environment_variable("VML_RANGE_SEEK").value_or("") == "0") {
        return true;
    }
    const std::lock_guard lock(distrust_mutex);
    return range_seek_off;
}

void turn_off_range_seek(const std::string& reason) {
    logger.info("Ranges are decoded from the video's start for the rest of this run: " + reason);
    const std::lock_guard lock(distrust_mutex);
    range_seek_off = true;
}

}  // namespace vml

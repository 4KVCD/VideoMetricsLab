#include "vml/vmaf_v1_check.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_vmaf_backend.h"
#include "vml/isolated.h"
#include "vml/libvmaf.h"
#include "vml/model_select.h"
#include "vml/platform/paths.h"
#include "vml/vmaf_v1_features.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace v1_parts;

namespace {

const app_log::Logger logger("vml.vmaf_v1_gpu");

}  // namespace

namespace {

// The models the probe holds the GPU to libvmaf's CPU values with, and the
// bits of the frames it gives each.
constexpr std::array<std::pair<const char*, int>, 2> probe_models{{
    {"vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json", 8},
    {"vmaf_v1.0.16_hfr/vmaf_v1.0.16_hfr_1d5h_2160.json", 10},
}};

}  // namespace

VulkanProbeFrames v1_probe_frames(int bits, int count) {
    constexpr int width = v1_probe_width, height = v1_probe_height;
    const std::int64_t peak = (std::int64_t{1} << bits) - 1;
    const bool wide = bits != 8;
    const auto pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const auto at = [](int x, int y) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    };
    // A sample as the frames hold it: scaled to `bits`, little-endian.
    const auto append = [peak, wide](std::vector<std::uint8_t>& frame, std::int64_t value) {
        const std::int64_t sample = value * peak / 255;
        frame.push_back(static_cast<std::uint8_t>(sample & 0xFF));
        if (wide) {
            frame.push_back(static_cast<std::uint8_t>(sample >> 8));
        }
    };
    std::vector<std::int64_t> noise(pixels), reference(pixels), distorted(pixels);
    VulkanProbeFrames frames;
    for (int index = 0; index < count; ++index) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                // numpy's 64-bit product wraps around, and its >> keeps the sign.
                const auto mixed = static_cast<std::uint64_t>(std::int64_t{x} * 2654435761LL +
                                                              std::int64_t{y} * 40503LL + std::int64_t{index} * 69069LL);
                const auto product = static_cast<std::int64_t>(mixed * 1103515245ULL);
                noise[at(x, y)] = (product >> 16) & 0xFF;
                reference[at(x, y)] = (((x * 3 + y * 2 + index * 7) % 256) + noise[at(x, y)]) / 2;
            }
        }
        // Blurred along each row (the first and last columns kept), then noisy.
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                std::int64_t value = reference[at(x, y)];
                if (x > 0 && x < width - 1) {
                    value = (reference[at(x - 1, y)] + 2 * reference[at(x, y)] + reference[at(x + 1, y)]) / 4;
                }
                distorted[at(x, y)] = std::clamp<std::int64_t>(value + noise[at(x, y)] % 9 - 4, 0, 255);
            }
        }
        for (const bool test_frame : {false, true}) {
            const std::int64_t shift = test_frame ? 3 : 0;
            const std::vector<std::int64_t>& luma = test_frame ? distorted : reference;
            std::vector<std::uint8_t> frame;
            frame.reserve((pixels + pixels / 2) * (wide ? 2 : 1));
            for (const std::int64_t value : luma) {
                append(frame, value);
            }
            for (const bool v_plane : {false, true}) {
                for (int cy = 0; cy < height / 2; ++cy) {
                    for (int cx = 0; cx < width / 2; ++cx) {
                        append(frame, v_plane ? (cx + cy * 2 + index * 5 + 2 * shift) % 256
                                              : (cx * 2 + cy + index * 3 + shift) % 256);
                    }
                }
            }
            (test_frame ? frames.distorted : frames.reference).push_back(std::move(frame));
        }
    }
    return frames;
}

V1Probe probe_v1() {
    try {
        const VulkanProbe vulkan = probe_vulkan();
        if (!vulkan.available) {
            return {.text = vulkan.text, .failed = vulkan.failed, .lasting = vulkan.failed};
        }
        for (const auto& [model, bits] : probe_models) {
            const std::filesystem::path path = resource_folder() / "models" / platform::path_from_text(model);
            std::error_code error;
            if (!std::filesystem::is_regular_file(path, error)) {
                return {.text = "the VMAF v1 models are not bundled", .lasting = true};
            }
            const VulkanProbeFrames frames = v1_probe_frames(bits);
            const V1Reference expected =
                v1_cpu_reference(path, v1_probe_width, v1_probe_height, bits, frames.reference, frames.distorted);
            V1Features got;
            {
                V1Scorer scorer(v1_probe_width, v1_probe_height, bits, path, {.device = vulkan.device, .threads = 2});
                for (std::size_t i = 0; i < frames.reference.size(); ++i) {
                    scorer.add(frames.reference[i], frames.distorted[i]);
                }
                got = scorer.features();
            }
            for (const char* feature : {v1_adm3, v1_motion3, v1_cambi, v1_speed}) {
                const std::vector<double>& mine = got.values.at(feature);
                const std::vector<double>& theirs = expected.features.values.at(feature);
                // Bit for bit: the same doubles, NaN for NaN.
                if (mine.size() != theirs.size() ||
                    (!mine.empty() && std::memcmp(mine.data(), theirs.data(), mine.size() * sizeof(double)) != 0)) {
                    return {.text = "the GPU calculates VMAF v1 wrongly (" + std::to_string(bits) + "-bit self-test)",
                            .failed = true,
                            .lasting = true};
                }
            }
        }
        return {true, vulkan.text};
    } catch (const LibvmafError& error) {
        return {false, error.what()};
    } catch (const std::filesystem::filesystem_error& error) {
        return {false, error.what()};
    }
}

namespace {

// The probe's result and when it was found, kept for the process, and the lock held while it runs.
std::timed_mutex v1_probe_mutex;  // held for the whole of a probe
std::optional<V1Probe> v1_probed;
std::chrono::steady_clock::time_point v1_probed_at;

// Whether the kept answer is a failure to ask about again; v1_probe_mutex held.
bool v1_answer_stale() {
    return v1_probed &&
           stale_failure(!v1_probed->available && !v1_probed->lasting, std::chrono::steady_clock::now() - v1_probed_at);
}

}  // namespace

bool v1_probe_ready() {
    const std::unique_lock lock(v1_probe_mutex, std::try_to_lock);
    return lock.owns_lock() && v1_probed.has_value() && !v1_answer_stale();
}

void forget_failed_v1_probe() {
    const std::lock_guard lock(v1_probe_mutex);
    if (v1_answer_stale()) {
        v1_probed.reset();
    }
}

V1Probe v1_available(const CancelToken& cancel) {
    std::optional<V1Probe>& probed = v1_probed;
    const std::unique_lock lock = lock_unless_cancelled(v1_probe_mutex, cancel);
    if (!probed) {
        try {
            if (!isolation_program()) {
                probed = probe_v1();
            } else {
                const nlohmann::json result =
                    run_gpu_check("vmaf-v1-probe", "the GPU VMAF v1 probe", nlohmann::json::object(), cancel);
                probed = V1Probe{result.at("available").get<bool>(), result.at("text").get<std::string>(),
                                 result.value("failed", false), result.value("lasting", false)};
            }
        } catch (const IsolatedCrashError& error) {
            probed = V1Probe{false, error.what(), true};
        } catch (const Cancelled&) {
            throw;  // the run's Cancel, or the app ending (stop_gpu_probes): no answer, nothing kept
        } catch (const std::exception& error) {
            logger.warning(std::string("The GPU VMAF v1 probe failed: ") + error.what());
            probed = V1Probe{false, std::string("the GPU probe failed: ") + error.what(), true};
        }
        v1_probed_at = std::chrono::steady_clock::now();
        logger.info(std::string("VMAF v1 with the GPU") + (probed->available ? "" : " unavailable") + ": " +
                    probed->text);
    }
    return *probed;
}

bool v1_on_gpu(const std::string& model, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
               std::string* check_failure) {
    Options speed = Options::object();
    if (!model.empty()) {
        const std::string_view file = model_file_of(model).value_or(model);
        try {
            speed = model_options(platform::path_from_text(file)).at(v1_speed);
        } catch (const VmafV1Error&) {
            return false;
        }
    }
    if (size && speed_too_small(speed, size->first, size->second)) {
        return false;
    }
    const V1Probe probe = v1_available(cancel);
    if (!probe.available && probe.failed && check_failure != nullptr) {
        *check_failure = probe.text;
    }
    return probe.available;
}

}  // namespace vml

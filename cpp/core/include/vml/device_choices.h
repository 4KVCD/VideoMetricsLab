// Per-metric compute backend selection (GPU, CPU, or stock Vship builds), shared
// across settings, run options, reports, CLI flags, and the Options panel.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/metrics.h"

namespace vml {

// Bundled Vship backend build: Vship-fast (Vulkan, matching libjxl/pycvvdp) or
// stock Vship (Vulkan 5.1.2, HIP 5.1.1, CUDA 5.1.2). Vship-fast scores are
// cached separately from stock Vship's three builds.
enum class VshipBuild { fast, stock, hip, cuda };
inline constexpr std::array<VshipBuild, 4> vship_builds{VshipBuild::fast, VshipBuild::stock, VshipBuild::hip,
                                                        VshipBuild::cuda};

// Serialized tokens ("vship-fast", "vship", "vship-hip", "vship-cuda") and log labels.
std::string_view vship_build_value(VshipBuild build);
VshipBuild vship_build_from(std::string_view value);
std::string_view vship_build_label(VshipBuild build);

// `gpu` uses Vship-fast for Vship metrics; the last three select stock Vship builds (Vship metrics only).
enum class MetricDevice { gpu, cpu, vship, vship_hip, vship_cuda };
inline constexpr std::array<MetricDevice, 5> metric_devices{MetricDevice::gpu, MetricDevice::cpu, MetricDevice::vship,
                                                            MetricDevice::vship_hip, MetricDevice::vship_cuda};

// Serialized device names ("gpu", "cpu", "vship", "vship-hip", "vship-cuda") for settings, reports, and CLI.
std::string_view metric_device_word(MetricDevice device);
std::optional<MetricDevice> metric_device_named(std::string_view word);

// Maps between VshipBuild and MetricDevice (`gpu` corresponds to VshipBuild::fast).
MetricDevice device_of_build(VshipBuild build);
VshipBuild build_of_device(MetricDevice device);

// Returns the valid compute devices for `key` (e.g. CVVDP is GPU-only; stock Vship applies only to Vship metrics).
std::vector<MetricDevice> devices_of_metric(std::string_view key);
bool can_be_on(std::string_view key, MetricDevice device);

// Metrics that have an independent device choice, in table order (YUV planes inherit their parent metric's device).
const std::vector<std::string_view>& metrics_with_a_device();

// Per-metric device selection (defaults to GPU; hardware availability is checked separately).
class DeviceChoices {
public:
    MetricDevice of(std::string_view key) const;
    // True for any GPU backend (everything except CPU).
    bool on_gpu(std::string_view key) const { return of(key) != MetricDevice::cpu; }
    VshipBuild vship_build(std::string_view key) const { return build_of_device(of(key)); }

    // Sets `key` to `device`; returns false without modifying state if unsupported.
    bool set(std::string_view key, MetricDevice device);
    // Sets every compatible metric to `device`, leaving incompatible metrics unchanged.
    void set_all(MetricDevice device);

    bool operator==(const DeviceChoices&) const = default;

private:
    std::array<MetricDevice, metric_count> devices_{};
};

// JSON serialization mapping metric keys to device names; missing or unknown entries keep their existing value.
template <class Json>
void to_json(Json& json, const DeviceChoices& choices) {
    json = Json::object();
    for (const std::string_view key : metrics_with_a_device()) {
        json[std::string(key)] = std::string(metric_device_word(choices.of(key)));
    }
}
template <class Json>
void from_json(const Json& json, DeviceChoices& choices) {
    for (const auto& [key, word] : json.items()) {
        if (const std::optional<MetricDevice> device =
                word.is_string() ? metric_device_named(word.template get<std::string>()) : std::nullopt) {
            choices.set(key, *device);
        }
    }
}

}  // namespace vml

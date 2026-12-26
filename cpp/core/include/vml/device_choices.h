// What calculates each metric: the GPU, the CPU, or one of the original Vships. Every metric has its own choice, which
// settings, options, run files, reports, the command line and the options panel all read from here.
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

// `gpu` is Vship-fast for the metrics Vship scores; the last three are the original Vships, for those metrics only.
enum class MetricDevice { gpu, cpu, vship, vship_hip, vship_cuda };
inline constexpr std::array<MetricDevice, 5> metric_devices{MetricDevice::gpu, MetricDevice::cpu, MetricDevice::vship,
                                                            MetricDevice::vship_hip, MetricDevice::vship_cuda};

// The word for `device` in settings.json, reports and on the command line ("gpu", "cpu", "vship", "vship-hip",
// "vship-cuda"), and the device of a word.
std::string_view metric_device_word(MetricDevice device);
std::optional<MetricDevice> metric_device_named(std::string_view word);

// The device that scores with `build`, and the build a device scores with (Vship-fast for `gpu`).
MetricDevice device_of_build(VshipBuild build);
VshipBuild build_of_device(MetricDevice device);

// The devices `key` can be given: no CPU for CVVDP, the original Vships only for the metrics Vship scores.
std::vector<MetricDevice> devices_of_metric(std::string_view key);
bool can_be_on(std::string_view key, MetricDevice device);

// The metrics with a choice of their own, in the table's order. A plane goes by its metric's.
const std::vector<std::string_view>& metrics_with_a_device();

// The device chosen for each metric; the GPU unless chosen otherwise. Whether a chosen GPU is there is not known here.
class DeviceChoices {
public:
    MetricDevice of(std::string_view key) const;
    // True for every device but the CPU.
    bool on_gpu(std::string_view key) const { return of(key) != MetricDevice::cpu; }
    VshipBuild vship_build(std::string_view key) const { return build_of_device(of(key)); }

    // Returns false, changing nothing, where the metric cannot be on `device`.
    bool set(std::string_view key, MetricDevice device);
    // Every metric on `device`; those that cannot be keep what they had.
    void set_all(MetricDevice device);

    bool operator==(const DeviceChoices&) const = default;

private:
    std::array<MetricDevice, metric_count> devices_{};
};

// As JSON: a device's word for each metric. Read, a metric left out or with an unknown word keeps what `choices` has.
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

#include "vml/device_choices.h"

#include <algorithm>
#include <cstddef>

#include "vship_builds.h"

namespace vml {

namespace {

// In MetricDevice's order.
constexpr std::array<std::string_view, metric_devices.size()> device_words{"gpu", "cpu", "vship", "vship-hip",
                                                                           "vship-cuda"};

bool supports_device(const MetricDefinition& metric, MetricDevice device) {
    switch (device) {
    case MetricDevice::gpu: return true;
    case MetricDevice::cpu: return metric.scorer != MetricScorer::vship_only;
    case MetricDevice::vship:
    case MetricDevice::vship_hip:
    case MetricDevice::vship_cuda:
        return metric.scorer == MetricScorer::vship_or_cpu || metric.scorer == MetricScorer::vship_only;
    }
    return false;
}

// Both lookups return entries in metrics(). A plane stores its choice on the parent, not its saved-score alias.
std::size_t device_index(const MetricDefinition& metric) {
    const auto& owner = metric.is_plane() ? metric_definition(metric.plane_of) : metric;
    return static_cast<std::size_t>(&owner - metrics().data());
}

}  // namespace

std::string_view vship_build_value(VshipBuild build) { return vship_build_facts(build).value; }

VshipBuild vship_build_from(std::string_view value) {
    const auto found = std::ranges::find(vship_build_table, value, &VshipBuildFacts::value);
    return found != vship_build_table.end() ? found->build : VshipBuild::fast;
}

std::string_view vship_build_label(VshipBuild build) { return vship_build_facts(build).label; }

std::string_view metric_device_word(MetricDevice device) { return device_words[static_cast<std::size_t>(device)]; }

std::optional<MetricDevice> metric_device_named(std::string_view word) {
    const auto found = std::ranges::find(device_words, word);
    return found != device_words.end() ? std::optional(static_cast<MetricDevice>(found - device_words.begin()))
                                       : std::nullopt;
}

MetricDevice device_of_build(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock: return MetricDevice::vship;
    case VshipBuild::hip: return MetricDevice::vship_hip;
    case VshipBuild::cuda: return MetricDevice::vship_cuda;
    case VshipBuild::fast: break;
    }
    return MetricDevice::gpu;
}

VshipBuild build_of_device(MetricDevice device) {
    switch (device) {
    case MetricDevice::vship: return VshipBuild::stock;
    case MetricDevice::vship_hip: return VshipBuild::hip;
    case MetricDevice::vship_cuda: return VshipBuild::cuda;
    case MetricDevice::gpu:
    case MetricDevice::cpu: break;
    }
    return VshipBuild::fast;
}

bool can_be_on(std::string_view key, MetricDevice device) {
    const auto* metric = find_metric(key);
    return metric && supports_device(*metric, device);
}

std::vector<MetricDevice> devices_of_metric(std::string_view key) {
    std::vector<MetricDevice> devices;
    if (const auto* metric = find_metric(key)) {
        for (const auto device : metric_devices) {
            if (supports_device(*metric, device)) devices.push_back(device);
        }
    }
    return devices;
}

const std::vector<std::string_view>& metrics_with_a_device() {
    static const std::vector<std::string_view> keys = [] {
        std::vector<std::string_view> own;
        for (const MetricDefinition& metric : metrics()) {
            if (!metric.is_plane()) {
                own.push_back(metric.key);
            }
        }
        return own;
    }();
    return keys;
}

MetricDevice DeviceChoices::of(std::string_view key) const {
    const auto* metric = find_metric(key);
    return metric ? devices_[device_index(*metric)] : MetricDevice::gpu;
}

bool DeviceChoices::set(std::string_view key, MetricDevice device) {
    const auto* metric = find_metric(key);
    if (!metric || !supports_device(*metric, device)) return false;
    devices_[device_index(*metric)] = device;
    return true;
}

void DeviceChoices::set_all(MetricDevice device) {
    const auto definitions = metrics();
    for (std::size_t i = 0; i < definitions.size(); ++i) {
        if (!definitions[i].is_plane() && supports_device(definitions[i], device)) devices_[i] = device;
    }
}

}  // namespace vml

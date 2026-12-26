#include "vml/device_choices.h"

#include <algorithm>
#include <cstddef>
#include <iterator>

#include "vship_builds.h"

namespace vml {

namespace {

// In MetricDevice's order.
constexpr std::array<std::string_view, metric_devices.size()> device_words{"gpu", "cpu", "vship", "vship-hip",
                                                                           "vship-cuda"};

bool scored_by_vship(const MetricDefinition& metric) {
    return metric.scorer == MetricScorer::vship_or_cpu || metric.scorer == MetricScorer::vship_only;
}

// The place in metrics() of the metric whose choice `key` goes by, a plane's being its metric's.
std::optional<std::size_t> place_of(std::string_view key) {
    const MetricDefinition* const metric = find_metric(key);
    if (metric == nullptr) {
        return std::nullopt;
    }
    const std::string_view chosen = metric->is_plane() ? metric->plane_of : metric->key;
    const auto found = std::ranges::find(metrics(), chosen, &MetricDefinition::key);
    return static_cast<std::size_t>(found - metrics().begin());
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
    const MetricDefinition* const metric = find_metric(key);
    if (metric == nullptr) {
        return false;
    }
    switch (device) {
    case MetricDevice::gpu: return true;
    case MetricDevice::cpu: return metric->scorer != MetricScorer::vship_only;
    case MetricDevice::vship:
    case MetricDevice::vship_hip:
    case MetricDevice::vship_cuda: return scored_by_vship(*metric);
    }
    return false;
}

std::vector<MetricDevice> devices_of_metric(std::string_view key) {
    std::vector<MetricDevice> devices;
    std::ranges::copy_if(metric_devices, std::back_inserter(devices),
                         [key](MetricDevice device) { return can_be_on(key, device); });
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
    const std::optional<std::size_t> place = place_of(key);
    return place ? devices_[*place] : MetricDevice::gpu;
}

bool DeviceChoices::set(std::string_view key, MetricDevice device) {
    const std::optional<std::size_t> place = place_of(key);
    if (!place || !can_be_on(key, device)) {
        return false;
    }
    devices_[*place] = device;
    return true;
}

void DeviceChoices::set_all(MetricDevice device) {
    for (const std::string_view key : metrics_with_a_device()) {
        set(key, device);
    }
}

}  // namespace vml

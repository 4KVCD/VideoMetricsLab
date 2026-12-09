// The CPU or the GPU: where a metric is set to run (PerceptualBackends), where a
// pass ran (PassTiming::on), what a speed was measured on (SpeedSample), a
// task's queue and what it waits for (job_runner.h). Written as text only at
// its boundaries, in the words it has always been written in: "cpu" and "gpu"
// (the run record, the speed history, the child processes' requests).
#pragma once

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace vml {

enum class Device { cpu, gpu };

// As files and logs write it: "cpu" or "gpu".
constexpr std::string_view device_text(Device device) { return device == Device::gpu ? "gpu" : "cpu"; }

// The device device_text() writes as `text`; nothing for other text.
constexpr std::optional<Device> device_named(std::string_view text) {
    for (const Device device : {Device::cpu, Device::gpu}) {
        if (text == device_text(device)) {
            return device;
        }
    }
    return std::nullopt;
}

// JSON holds a device as its words (device_text), never as a number; reading
// other text throws std::invalid_argument.
inline void to_json(nlohmann::json& json, Device device) { json = device_text(device); }
inline void from_json(const nlohmann::json& json, Device& device) {
    const std::string text = json.get<std::string>();
    const std::optional<Device> named = device_named(text);
    if (!named) {
        throw std::invalid_argument("Not a device: '" + text + "'");
    }
    device = *named;
}

// Where SSIMULACRA2 and Butteraugli are each set to run (the GPU where not
// given).
using PerceptualBackends = std::map<std::string, Device, std::less<>>;

}  // namespace vml

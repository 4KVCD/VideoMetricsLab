// Execution device enum (CPU or GPU) used for metric routing, pass timing,
// speed history, and task scheduling. Serialized as "cpu" or "gpu" at I/O
// boundaries (run records, speed history, and child-process requests).
#pragma once

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace vml {

enum class Device { cpu, gpu };

// Serialized name for a Device ("cpu" or "gpu").
constexpr std::string_view device_text(Device device) { return device == Device::gpu ? "gpu" : "cpu"; }

// Parses a Device name produced by device_text(), or std::nullopt.
constexpr std::optional<Device> device_named(std::string_view text) {
    for (const Device device : {Device::cpu, Device::gpu}) {
        if (text == device_text(device)) {
            return device;
        }
    }
    return std::nullopt;
}

// JSON serialization using "cpu"/"gpu" strings (throws std::invalid_argument on unknown text).
inline void to_json(nlohmann::json& json, Device device) { json = device_text(device); }
inline void from_json(const nlohmann::json& json, Device& device) {
    const std::string text = json.get<std::string>();
    const std::optional<Device> named = device_named(text);
    if (!named) {
        throw std::invalid_argument("Not a device: '" + text + "'");
    }
    device = *named;
}

// Per-metric device selection for SSIMULACRA2 and Butteraugli (defaults to GPU if absent).
using PerceptualBackends = std::map<std::string, Device, std::less<>>;

}  // namespace vml

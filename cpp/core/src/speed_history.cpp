#include "vml/speed_history.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <limits>
#include <system_error>

#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/job_runner.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/settings.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// 2: samples carry their machine (1 had none: read as no history).
constexpr int speeds_format = 2;

bool is_plane(const std::string& key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->is_plane();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

// The seconds a frame of `pixels` takes by `samples`: the median of those at the pixel count nearest to it, scaled by
// the ratio of the two counts.
double scaled_to(const std::vector<SpeedSample>& samples, long long pixels) {
    // The nearest pixel count by ratio (1080p is as far from 4K as 540p from 1080p).
    long long nearest = 0;
    double distance = std::numeric_limits<double>::infinity();
    for (const SpeedSample& sample : samples) {
        const double apart = std::abs(std::log(static_cast<double>(sample.pixels) / static_cast<double>(pixels)));
        if (apart < distance) {
            distance = apart;
            nearest = sample.pixels;
        }
    }
    std::vector<double> at_nearest;
    for (const SpeedSample& sample : samples) {
        if (sample.pixels == nearest) {
            at_nearest.push_back(sample.seconds_per_frame);
        }
    }
    return median(std::move(at_nearest)) * static_cast<double>(pixels) / static_cast<double>(nearest);
}

// What a pass is known by: each of its metrics with its place, in one order ("psnr:cpu vmaf:gpu").
std::string pass_key(std::vector<std::pair<std::string, Device>> metrics) {
    std::sort(metrics.begin(), metrics.end());
    std::string name;
    for (const auto& [key, place] : metrics) {
        name += (name.empty() ? "" : " ") + key + ":" + std::string(device_text(place));
    }
    return name;
}

Device device_of(const std::vector<std::pair<std::string, Device>>& metrics) {
    return std::any_of(metrics.begin(), metrics.end(), [](const auto& metric) { return metric.second == Device::gpu; })
               ? Device::gpu
               : Device::cpu;
}

}  // namespace

std::string speed_machine(const MachineFacts& machine, Device on) {
    if (machine.cpu.empty()) {
        return {};
    }
    if (on != Device::gpu) {
        return "cpu:" + machine.cpu;
    }
    return machine.scoring_gpu.empty() ? std::string() : "gpu:" + machine.cpu + " + " + machine.scoring_gpu;
}

void SpeedHistory::add(const std::string& key, SpeedSample sample) { add_to(samples_, key, std::move(sample)); }

void SpeedHistory::add_to(Samples& samples, const std::string& key, SpeedSample sample) {
    std::vector<SpeedSample>& kept = samples[{key, sample.on, sample.machine}];
    kept.push_back(std::move(sample));
    if (kept.size() > samples_kept) {
        kept.erase(kept.begin(), kept.end() - static_cast<std::ptrdiff_t>(samples_kept));
    }
}

void SpeedHistory::add_whole(const PassTiming& pass, long long pixels, const MachineFacts& machine) {
    std::vector<std::pair<std::string, Device>> metrics;
    for (const std::string& key : pass.metric_keys) {
        const bool on_gpu = std::find(pass.gpu_keys.begin(), pass.gpu_keys.end(), key) != pass.gpu_keys.end();
        metrics.emplace_back(key, on_gpu ? Device::gpu : Device::cpu);
    }
    const Device on = device_of(metrics);
    const std::string made_on = speed_machine(machine, on);
    if (pass.end == "done" && pass.frames > 0 && pass.fps > 0 && !made_on.empty()) {
        add_to(passes_, pass_key(std::move(metrics)), SpeedSample{on, pixels, 1.0 / pass.fps, made_on});
    }
}

void SpeedHistory::add_run(const RunFacts& facts, const MachineFacts& machine) {
    const long long pixels = static_cast<long long>(facts.settings.source.width) * facts.settings.source.height;
    if (pixels <= 0) {
        return;
    }
    for (const PassTiming& pass : facts.passes) {
        add_whole(pass, pixels, machine);
        std::vector<std::string> keys;
        for (const std::string& key : pass.metric_keys) {
            if (!is_plane(key) && std::find(keys.begin(), keys.end(), key) == keys.end()) {
                keys.push_back(key);
            }
        }
        const double seconds = pass.seconds - pass.paused_seconds;
        if (pass.end != "done" || pass.frames <= 0 || pass.fps <= 0 || seconds <= 0 || keys.empty()) {
            continue;
        }
        const std::string made_on = speed_machine(machine, pass.on);
        if (made_on.empty()) {
            continue;  // on a device whose model isn't known: no speed to keep for it
        }
        const double each = seconds / static_cast<double>(pass.frames) / static_cast<double>(keys.size());
        for (const std::string& key : keys) {
            add(key, SpeedSample{pass.on, pixels, each, made_on});
        }
    }
}

std::optional<double> SpeedHistory::seconds_per_frame(const std::string& key, Device on, long long pixels,
                                                      const MachineFacts& machine) const {
    // Only this machine's samples: its device first, else its other device.
    const Device other = on == Device::gpu ? Device::cpu : Device::gpu;
    const std::string here = speed_machine(machine, on);
    const std::string there = speed_machine(machine, other);
    auto found = here.empty() ? samples_.end() : samples_.find({key, on, here});
    if ((found == samples_.end() || found->second.empty()) && !there.empty()) {
        found = samples_.find({key, other, there});
    }
    if (found == samples_.end() || found->second.empty() || pixels <= 0) {
        return std::nullopt;
    }
    return scaled_to(found->second, pixels);
}

std::optional<double> SpeedHistory::pass_seconds_per_frame(const PassState& pass, long long pixels,
                                                           const MachineFacts& machine) const {
    std::vector<std::pair<std::string, Device>> metrics;
    for (const MetricState& metric : pass.metrics) {
        metrics.emplace_back(metric.key, metric.place);
    }
    const Device on = device_of(metrics);
    const auto found = passes_.find({pass_key(metrics), on, speed_machine(machine, on)});
    if (found == passes_.end() || found->second.empty() || pixels <= 0) {
        return std::nullopt;
    }
    return scaled_to(found->second, pixels);
}

nlohmann::json SpeedHistory::to_json() const {
    return {{"format", speeds_format}, {"samples", json_of(samples_)}, {"passes", json_of(passes_)}};
}

nlohmann::json SpeedHistory::json_of(const Samples& from) {
    nlohmann::json samples = nlohmann::json::object();
    for (const auto& [which, kept] : from) {
        // A metric and device's machines, one after another in one list.
        nlohmann::json& list = samples[std::get<0>(which)][std::string(device_text(std::get<1>(which)))];
        if (!list.is_array()) {
            list = nlohmann::json::array();
        }
        for (const SpeedSample& sample : kept) {
            list.push_back({sample.pixels, sample.seconds_per_frame, sample.machine});
        }
    }
    return samples;
}

SpeedHistory SpeedHistory::from_json(const nlohmann::json& data) {
    SpeedHistory history;
    // Anything else (another format, a value of the wrong type, a file cut
    // short) reads as no history: the next run's samples start it again.
    if (!data.is_object() || !data.contains("format") || !data["format"].is_number_integer() ||
        data["format"].get<long long>() != speeds_format || !data.contains("samples") ||
        !data["samples"].is_object()) {
        return history;
    }
    read_into(history.samples_, data["samples"]);
    if (data.contains("passes") && data["passes"].is_object()) {  // not from before they were kept
        read_into(history.passes_, data["passes"]);
    }
    return history;
}

void SpeedHistory::read_into(Samples& samples, const nlohmann::json& data) {
    for (const auto& [key, devices] : data.items()) {
        if (!devices.is_object()) {
            continue;
        }
        for (const auto& [name, list] : devices.items()) {
            const std::optional<Device> on = device_named(name);
            if (!on || !list.is_array()) {
                continue;
            }
            for (const nlohmann::json& item : list) {
                if (item.is_array() && item.size() == 3 && item[0].is_number_integer() && item[1].is_number() &&
                    item[2].is_string() && item[0].get<long long>() > 0 && item[1].get<double>() > 0 &&
                    !item[2].get<std::string>().empty()) {
                    add_to(
                        samples, key,
                        SpeedSample{*on, item[0].get<long long>(), item[1].get<double>(), item[2].get<std::string>()});
                }
            }
        }
    }
}

std::filesystem::path speed_history_file() { return app_data_folder() / "speeds.json"; }

SpeedHistory load_speed_history(const std::filesystem::path& file) {
    const std::optional<std::string> text = platform::read_file(file);
    if (!text) {
        return {};
    }
    try {
        return SpeedHistory::from_json(nlohmann::json::parse(*text, nullptr, false));
    } catch (const std::exception&) {
        return {};
    }
}

bool record_run_speeds(const RunFacts& facts, const MachineFacts& machine, const std::filesystem::path& file) {
    SpeedHistory added;
    added.add_run(facts, machine);
    if (added.empty()) {
        return false;
    }
    // Only a history read, or a file not there, is written over: not one there that couldn't be read (held by
    // antivirus or a backup), which would lose every sample, nor one of a later format than this version's, which it
    // would cut down to its own. (One of an earlier format or damaged reads as none, and starts again.)
    const std::optional<std::string> text = platform::read_file(file);
    std::error_code unknown;
    if (!text && (std::filesystem::exists(file, unknown) || unknown)) {
        app_log::write(app_log::Level::warning, "vml.speeds", "speeds.json could not be read: this run's speeds "
                                                              "are not kept, so as not to write over it");
        return false;
    }
    const nlohmann::json read = text ? nlohmann::json::parse(*text, nullptr, false) : nlohmann::json();
    if (read.is_object() && read.contains("format") && read["format"].is_number_integer() &&
        read["format"].get<long long>() > speeds_format) {
        app_log::write(app_log::Level::warning, "vml.speeds", "speeds.json is of a later version's format (" +
                                                              std::to_string(read["format"].get<long long>()) +
                                                              "): this run's speeds are not kept in it");
        return false;
    }
    SpeedHistory history;
    try {
        history = SpeedHistory::from_json(read);
    } catch (const std::exception&) {
    }
    history.add_run(facts, machine);
    try {
        write_file_whole(file, python_json_compact(history.to_json()));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

Device metric_device(const Settings& settings, std::string_view key) {
    VmafOptions options;
    settings.take_default_routes(options);
    const GpuChecks checks = gpu_checks_for(options, {std::string(key)}, automatic_perceptual_backends);
    return checks.vmaf || checks.v1 || !checks.vship.empty() ? Device::gpu : Device::cpu;
}

}  // namespace vml

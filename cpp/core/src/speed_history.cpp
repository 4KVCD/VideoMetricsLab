#include "vml/speed_history.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <limits>

#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/job_runner.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/settings.h"
#include "vml/stored_file.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// Format v2 tags each sample with its machine; v1 had no machine field and is ignored.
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

// Estimates seconds per frame for `pixels` by taking the median of samples at the
// closest resolution (by pixel-count ratio) and scaling linearly with pixel count.
double scaled_to(const std::vector<SpeedSample>& samples, long long pixels) {
    // Compare resolutions in log space so 1080p is equidistant from 4K and 540p.
    // Prefer real measurements, falling back to equal shares only when necessary.
    const bool measured = std::ranges::any_of(samples, [](const auto& sample) { return !sample.inferred; });
    long long nearest = 0;
    double distance = std::numeric_limits<double>::infinity();
    for (const SpeedSample& sample : samples) {
        if (measured && sample.inferred) continue;
        const double apart = std::abs(std::log(static_cast<double>(sample.pixels) / static_cast<double>(pixels)));
        if (apart < distance) {
            distance = apart;
            nearest = sample.pixels;
        }
    }
    std::vector<double> at_nearest;
    for (const SpeedSample& sample : samples) {
        if (sample.pixels == nearest && (!measured || !sample.inferred)) {
            at_nearest.push_back(sample.seconds_per_frame);
        }
    }
    return median(std::move(at_nearest)) * static_cast<double>(pixels) / static_cast<double>(nearest);
}

// Canonical pass identifier: sorted "metric:device" pairs (e.g., "psnr:cpu vmaf:gpu").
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
    if (kept.size() == samples_kept) {
        // A burst of shared jobs must never evict the only measured solo cost.
        const auto inferred = std::ranges::find(kept, true, &SpeedSample::inferred);
        if (inferred == kept.end() && sample.inferred) return;
        kept.erase(inferred == kept.end() ? kept.begin() : inferred);
    }
    kept.push_back(std::move(sample));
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
        // An inferred fraction of a mixed run depends on the GPU as well.
        if ((!pass.gpu_keys.empty() || pass.on == Device::gpu) && speed_machine(machine, Device::gpu).empty())
            continue;
        const double each = seconds / static_cast<double>(pass.frames) / static_cast<double>(keys.size());
        for (const std::string& key : keys) {
            const auto on = pass.gpu_keys.empty() ? pass.on
                : std::ranges::find(pass.gpu_keys, key) != pass.gpu_keys.end() ? Device::gpu : Device::cpu;
            auto machine_key = speed_machine(machine, on);
            if (!machine_key.empty())
                add(key, SpeedSample{on, pixels, each, std::move(machine_key), keys.size() > 1});
        }
    }
}

std::optional<double> SpeedHistory::seconds_per_frame(const std::string& key, Device on, long long pixels,
                                                      const MachineFacts& machine) const {
    // Use only this machine's samples: prefer the requested device, fall back to the other.
    const auto cost = estimate_metric(key, on, pixels, machine);
    return cost ? std::optional(cost->seconds_per_frame) : std::nullopt;
}

std::optional<SpeedEstimate> SpeedHistory::estimate_metric(const std::string& key, Device on, long long pixels,
                                                           const MachineFacts& machine) const {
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
    const auto basis = std::get<1>(found->first) != on ? SpeedBasis::other_device
                       : std::ranges::all_of(found->second, &SpeedSample::inferred) ? SpeedBasis::shared
                                                                                   : SpeedBasis::solo;
    return SpeedEstimate{scaled_to(found->second, pixels), basis};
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

std::optional<SpeedEstimate> SpeedHistory::estimate(const PassState& pass, long long pixels,
                                                    const MachineFacts& machine) const {
    if (auto cost = pass_seconds_per_frame(pass, pixels, machine)) return SpeedEstimate{*cost, SpeedBasis::pass};
    if (pass.metrics.size() != 1) return {};
    const auto& only = pass.metrics.front();
    return estimate_metric(only.key, only.place, pixels, machine);
}

nlohmann::json SpeedHistory::to_json() const {
    return {{"format", speeds_format}, {"samples", json_of(samples_, true)}, {"passes", json_of(passes_)}};
}

nlohmann::json SpeedHistory::json_of(const Samples& from, bool metric) {
    nlohmann::json samples = nlohmann::json::object();
    for (const auto& [which, kept] : from) {
        // Flatten samples across machines into one array per (metric, device).
        nlohmann::json& list = samples[std::get<0>(which)][std::string(device_text(std::get<1>(which)))];
        if (!list.is_array()) {
            list = nlohmann::json::array();
        }
        for (const SpeedSample& sample : kept) {
            list.push_back({sample.pixels, sample.seconds_per_frame, sample.machine});
            if (metric) list.back().push_back(sample.inferred ? "shared" : "solo");
        }
    }
    return samples;
}

SpeedHistory SpeedHistory::from_json(const nlohmann::json& data) {
    SpeedHistory history;
    // Treat unsupported versions, malformed fields, or truncated files as empty history.
    if (!data.is_object() || !data.contains("format") || !data["format"].is_number_integer() ||
        data["format"].get<long long>() != speeds_format || !data.contains("samples") ||
        !data["samples"].is_object()) {
        return history;
    }
    read_into(history.samples_, data["samples"], true);
    if (data.contains("passes") && data["passes"].is_object()) {  // Optional: absent in older v2 files.
        read_into(history.passes_, data["passes"]);
    }
    return history;
}

void SpeedHistory::read_into(Samples& samples, const nlohmann::json& data, bool metric) {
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
                if (item.is_array() && (item.size() == 3 || (metric && item.size() == 4 &&
                                             (item[3] == "shared" || item[3] == "solo"))) &&
                    item[0].is_number_integer() && item[1].is_number() &&
                    item[2].is_string() && item[0].get<long long>() > 0 && item[1].get<double>() > 0 &&
                    !item[2].get<std::string>().empty()) {
                    add_to(
                        samples, key,
                        SpeedSample{*on, item[0].get<long long>(), item[1].get<double>(), item[2].get<std::string>(),
                                    // Legacy metric triples include unmarked equal shares. Keep
                                    // them for gap reports but never trust them as solo timings.
                                    metric && (item.size() == 3 || item[3] != "solo")});
                }
            }
        }
    }
}

std::filesystem::path speed_history_file() { return app_data_folder() / "speeds.json"; }

SpeedHistory load_speed_history(const std::filesystem::path& file) {
    try {
        return SpeedHistory::from_json(read_stored_json(file).content);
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
    // Only overwrite speeds.json if it was readable or missing. Avoid clobbering an unreadable
    // file (e.g., locked by antivirus) or downgrading a newer schema written by a later version.
    // Older-format or corrupt files are treated as empty and rebuilt.
    const auto [state, read] = read_stored_json(file);
    if (state == StoredState::unreadable) {
        app_log::write(app_log::Level::warning, "vml.speeds", "speeds.json could not be read: this run's speeds "
                                                              "are not kept, so as not to write over it");
        return false;
    }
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
    const GpuChecks checks = gpu_checks_for(options, {std::string(key)}, metric_backends_of(options.devices));
    return checks.vmaf || checks.v1 || checks.structural || !checks.vship.empty() ? Device::gpu : Device::cpu;
}

}  // namespace vml

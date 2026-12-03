#include "vml/speed_history.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>

#include "vml/analysis_request.h"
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

}  // namespace

std::string speed_machine(const MachineFacts& machine, const std::string& on) {
    if (machine.cpu.empty()) {
        return {};
    }
    if (on != "gpu") {
        return "cpu:" + machine.cpu;
    }
    return machine.scoring_gpu.empty() ? std::string() : "gpu:" + machine.cpu + " + " + machine.scoring_gpu;
}

void SpeedHistory::add(const std::string& key, SpeedSample sample) {
    std::vector<SpeedSample>& kept = samples_[{key, sample.on, sample.machine}];
    kept.push_back(std::move(sample));
    if (kept.size() > samples_kept) {
        kept.erase(kept.begin(), kept.end() - static_cast<std::ptrdiff_t>(samples_kept));
    }
}

void SpeedHistory::add_run(const RunFacts& facts, const MachineFacts& machine) {
    const long long pixels = static_cast<long long>(facts.settings.source.width) * facts.settings.source.height;
    if (pixels <= 0) {
        return;
    }
    for (const PassTiming& pass : facts.passes) {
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

std::optional<double> SpeedHistory::seconds_per_frame(const std::string& key, const std::string& on,
                                                      long long pixels, const MachineFacts& machine) const {
    // Only this machine's samples: its device first, else its other device.
    const std::string other = on == "gpu" ? "cpu" : "gpu";
    const std::string here = speed_machine(machine, on);
    const std::string there = speed_machine(machine, other);
    auto found = here.empty() ? samples_.end() : samples_.find({key, on, here});
    if ((found == samples_.end() || found->second.empty()) && !there.empty()) {
        found = samples_.find({key, other, there});
    }
    if (found == samples_.end() || found->second.empty() || pixels <= 0) {
        return std::nullopt;
    }
    // The nearest pixel count by ratio (1080p is as far from 4K as 540p from 1080p).
    long long nearest = 0;
    double distance = std::numeric_limits<double>::infinity();
    for (const SpeedSample& sample : found->second) {
        const double apart = std::abs(std::log(static_cast<double>(sample.pixels) / static_cast<double>(pixels)));
        if (apart < distance) {
            distance = apart;
            nearest = sample.pixels;
        }
    }
    std::vector<double> at_nearest;
    for (const SpeedSample& sample : found->second) {
        if (sample.pixels == nearest) {
            at_nearest.push_back(sample.seconds_per_frame);
        }
    }
    return median(std::move(at_nearest)) * static_cast<double>(pixels) / static_cast<double>(nearest);
}

nlohmann::json SpeedHistory::to_json() const {
    nlohmann::json samples = nlohmann::json::object();
    for (const auto& [which, kept] : samples_) {
        // A metric and device's machines, one after another in one list.
        nlohmann::json& list = samples[std::get<0>(which)][std::get<1>(which)];
        if (!list.is_array()) {
            list = nlohmann::json::array();
        }
        for (const SpeedSample& sample : kept) {
            list.push_back({sample.pixels, sample.seconds_per_frame, sample.machine});
        }
    }
    return {{"format", speeds_format}, {"samples", std::move(samples)}};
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
    for (const auto& [key, devices] : data["samples"].items()) {
        if (!devices.is_object()) {
            continue;
        }
        for (const auto& [on, list] : devices.items()) {
            if ((on != "gpu" && on != "cpu") || !list.is_array()) {
                continue;
            }
            for (const nlohmann::json& item : list) {
                if (item.is_array() && item.size() == 3 && item[0].is_number_integer() && item[1].is_number() &&
                    item[2].is_string() && item[0].get<long long>() > 0 && item[1].get<double>() > 0 &&
                    !item[2].get<std::string>().empty()) {
                    history.add(key, SpeedSample{on, item[0].get<long long>(), item[1].get<double>(),
                                                 item[2].get<std::string>()});
                }
            }
        }
    }
    return history;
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
    SpeedHistory history = load_speed_history(file);
    history.add_run(facts, machine);
    try {
        write_file_whole(file, python_json_compact(history.to_json()));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

std::string metric_device(const Settings& settings, std::string_view key) {
    VmafOptions options;
    settings.take_default_routes(options);
    const GpuChecks checks =
        gpu_checks_for(options, {std::string(key)},
                       PerceptualBackends(automatic_perceptual_backends.begin(), automatic_perceptual_backends.end()));
    return checks.vmaf || checks.v1 || !checks.vship.empty() ? "gpu" : "cpu";
}

}  // namespace vml

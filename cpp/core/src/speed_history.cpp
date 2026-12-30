#include "vml/speed_history.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <map>
#include <ranges>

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

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

// How many times one picture size's pixels are another's, 1 or more.
double times_larger(long long a, long long b) {
    return static_cast<double>(std::max(a, b)) / static_cast<double>(std::min(a, b));
}

// Estimates seconds per frame for `pixels` from the median at each size measured. A frame costs some time whatever
// its size, so time grows more slowly than the pixels do: a line through two sizes says how much more slowly.
// With one size only, time is taken to grow with the pixels.
SpeedEstimate scaled_to(const std::vector<SpeedSample>& samples, long long pixels, SpeedBasis basis) {
    // Prefer real measurements, falling back to equal shares only when necessary.
    const bool measured = std::ranges::any_of(samples, [](const auto& sample) { return !sample.inferred; });
    if (!measured && basis == SpeedBasis::solo) basis = SpeedBasis::shared;
    std::map<long long, std::vector<double>> by_size;
    for (const SpeedSample& sample : samples) {
        if (!measured || !sample.inferred) by_size[sample.pixels].push_back(sample.seconds_per_frame);
    }
    // Ratios, so that 1080p is as near to 4K as to 540p.
    const auto nearest_to = [](long long wanted, const auto& sizes) {
        return *std::ranges::min_element(sizes, {}, [&](long long size) { return times_larger(size, wanted); });
    };
    const long long nearest = nearest_to(pixels, std::views::keys(by_size));
    const double nearest_seconds = median(by_size.at(nearest));
    const double in_proportion = nearest_seconds * static_cast<double>(pixels) / static_cast<double>(nearest);
    if (nearest == pixels) return {nearest_seconds, basis};

    // The line's other end, on the other side of `pixels` where there is one. Sizes closer together than this
    // (1080p with and without black bars) differ by less than their timings scatter.
    constexpr double least_apart = 1.5;
    std::vector<long long> beyond, behind;
    for (const long long size : std::views::keys(by_size)) {
        if (times_larger(size, nearest) < least_apart) continue;
        ((size > pixels) == (nearest < pixels) ? beyond : behind).push_back(size);
    }
    if (beyond.empty() && behind.empty()) return {in_proportion, basis};
    const long long other = nearest_to(nearest, beyond.empty() ? behind : beyond);
    const double per_pixel = (median(by_size.at(other)) - nearest_seconds) / static_cast<double>(other - nearest);
    const double on_line = nearest_seconds + per_pixel * static_cast<double>(pixels - nearest);
    if (!beyond.empty()) return {on_line, basis};
    // Beyond what was measured, never below both or above both of the simple answers.
    const auto [least, most] = std::minmax(nearest_seconds, in_proportion);
    return {std::clamp(on_line, least, most), basis};
}

// Canonical pass identifier: sorted "metric:device" pairs (e.g., "psnr:cpu vmaf:gpu").
std::string sort_and_key(std::vector<std::pair<std::string, Device>>& metrics) {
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

std::string structural_selection(const MachineFacts& machine) {
    // Before the first Vulkan call on Apple Silicon, the CPU model and
    // automatic selection are known but there are no platform GPU names.
    return machine.apple_auto ? "apple-auto:" + machine.cpu : speed_machine(machine, Device::gpu);
}

std::string gpu_id(const MachineFacts& machine, const std::string& model) {
    if (machine.cpu.empty() || model.empty()) return {};
    return "gpu:" + machine.cpu + " + " + model;
}

}  // namespace

std::string speed_machine(const MachineFacts& machine, Device on) {
    if (machine.cpu.empty()) {
        return {};
    }
    if (on != Device::gpu) {
        return "cpu:" + machine.cpu;
    }
    return gpu_id(machine, machine.scoring_gpu);
}

std::string SpeedHistory::estimate_id(const MachineFacts& machine, Device on, bool structural) const {
    if (on == Device::gpu && !machine.cpu.empty()) {
        if (structural) {
            const auto found = structural_gpu_.find(structural_selection(machine));
            if (found != structural_gpu_.end()) {
                if (machine.apple_auto && (machine.gpus.size() > 1 ||
                    (!machine.scoring_gpu.empty() && machine.scoring_gpu != found->second))) return {};
                return gpu_id(machine, found->second);
            }
        }
        // Prior versions recorded the chip name on single-GPU Macs. Use
        // that key for lookup only, never to invent an anonymous sample.
        if (machine.apple_auto && machine.scoring_gpu.empty() && machine.gpus.empty())
            return gpu_id(machine, machine.cpu);
    }
    return speed_machine(machine, on);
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

bool SpeedHistory::add_run(const RunFacts& facts, const MachineFacts& machine) {
    const long long pixels = static_cast<long long>(facts.settings.source.width) * facts.settings.source.height;
    if (pixels <= 0) return false;
    bool recorded = false;
    const auto cpu = speed_machine(machine, Device::cpu);
    const auto default_gpu = speed_machine(machine, Device::gpu);
    for (const PassTiming& pass : facts.passes) {
        if (pass.end != "done" || pass.frames <= 0 || !(pass.fps > 0) || pass.metric_keys.empty()) continue;
        // Older passes only identify the device for the entire pass.
        std::vector<std::pair<std::string, Device>> metrics;
        metrics.reserve(pass.metric_keys.size());
        for (const auto& key : pass.metric_keys) {
            const bool on_gpu = pass.gpu_keys.empty() ? pass.on == Device::gpu
                : std::ranges::find(pass.gpu_keys, key) != pass.gpu_keys.end();
            metrics.emplace_back(key, on_gpu ? Device::gpu : Device::cpu);
        }
        const Device on = device_of(metrics);
        auto gpu = default_gpu;
        if (on == Device::gpu && !pass.adapter.model.empty()) {
            // A model name alone cannot distinguish duplicate boards. Nor
            // can a probe-free launch tell which of several Macs' GPUs won.
            if (pass.adapter.duplicate_name || (machine.apple_auto && (!pass.adapter.single || machine.gpus.size() > 1)))
                continue;
            gpu = gpu_id(machine, pass.adapter.model);
            const auto selection = structural_selection(machine);
            if (!gpu.empty() && !selection.empty()) structural_gpu_[selection] = pass.adapter.model;
        }
        const auto& id = on == Device::gpu ? gpu : cpu;
        if (id.empty()) continue;
        recorded = true;
        add_to(passes_, sort_and_key(metrics), {on, pixels, 1.0 / pass.fps, id});

        // Plane scores ride on the parent metric and add no separate cost.
        std::erase_if(metrics, [](const auto& item) { return is_plane_metric(item.first); });
        metrics.erase(std::unique(metrics.begin(), metrics.end()), metrics.end());
        const double seconds = pass.seconds - pass.paused_seconds;
        if (metrics.empty() || !(seconds > 0)) continue;
        const double each = seconds / static_cast<double>(pass.frames) / static_cast<double>(metrics.size());
        for (const auto& [key, place] : metrics)
            add(key, {place, pixels, each, place == Device::gpu ? gpu : cpu, metrics.size() > 1});
    }
    return recorded;
}

std::optional<SpeedEstimate> SpeedHistory::estimate_metric(const std::string& key, Device on, long long pixels,
                                                           const MachineFacts& machine) const {
    if (pixels <= 0) return {};
    for (Device device : {on, on == Device::gpu ? Device::cpu : Device::gpu}) {
        const auto id = estimate_id(machine, device, scorer_of(key) == MetricScorer::structural);
        if (id.empty()) continue;
        const auto found = samples_.find({key, device, id});
        if (found != samples_.end() && !found->second.empty())
            return scaled_to(found->second, pixels, device == on ? SpeedBasis::solo : SpeedBasis::other_device);
    }
    return {};
}

std::optional<SpeedEstimate> SpeedHistory::estimate(const PassState& pass, long long pixels,
                                                    const MachineFacts& machine) const {
    if (empty() || pixels <= 0) return {};
    std::vector<std::pair<std::string, Device>> metrics;
    for (const MetricState& metric : pass.metrics) {
        metrics.emplace_back(metric.key, metric.place);
    }
    const Device on = device_of(metrics);
    const bool structural = std::ranges::any_of(metrics, [](const auto& metric) {
        return metric.second == Device::gpu && scorer_of(metric.first) == MetricScorer::structural;
    });
    const auto found = passes_.find({sort_and_key(metrics), on, estimate_id(machine, on, structural)});
    if (found != passes_.end() && !found->second.empty())
        return scaled_to(found->second, pixels, SpeedBasis::pass);
    if (pass.metrics.size() != 1) return {};
    const auto& only = pass.metrics.front();
    return estimate_metric(only.key, only.place, pixels, machine);
}

nlohmann::json SpeedHistory::to_json() const {
    nlohmann::json data{{"format", speeds_format}, {"samples", json_of(samples_, true)}, {"passes", json_of(passes_)}};
    if (!structural_gpu_.empty()) data["structural_gpu"] = structural_gpu_;
    return data;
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
    if (const auto models = data.find("structural_gpu"); models != data.end() && models->is_object()) {
        for (const auto& [selection, model] : models->items()) {
            if (!selection.empty() && model.is_string() && model != "")
                history.structural_gpu_[selection] = model.get<std::string>();
        }
    }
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
    if (facts.passes.empty()) return false;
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
    if (!history.add_run(facts, machine)) return false;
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

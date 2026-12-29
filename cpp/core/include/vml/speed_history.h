// Historical per-metric and per-pass scoring speeds recorded in speeds.json
// (under app_data_folder()). Used to estimate rescore/gap-fill durations in
// Saved Results reports and ETA/progress weighting during runs (video_progress.h).
// Samples are keyed by metric/pass, device (CPU/GPU), and machine hardware
// (speed_machine()) so estimates reflect the current CPU/GPU only.
#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/device.h"
#include "vml/run_record.h"
#include "vml/video_state.h"

namespace vml {

struct Settings;

// Recorded speed sample for a single metric or pass.
struct SpeedSample {
    Device on = Device::cpu;        // serialized under "gpu" or "cpu"
    long long pixels = 0;           // reference width * height
    double seconds_per_frame = 0;   // active pass seconds (excluding pauses) / frames / metric count
    std::string machine{};          // speed_machine() identifier for `on`
    bool inferred = false;          // shared or legacy cost, excluded from live ETA
};

// Returns the hardware key for `on`: "cpu:<CPU>" or "gpu:<CPU> + <GPU>", or
// empty if the hardware model is unknown (unknown machines are not stored or estimated).
std::string speed_machine(const MachineFacts& machine, Device on);

enum class SpeedBasis { pass, solo, shared, other_device };

struct SpeedEstimate {
    double seconds_per_frame;
    SpeedBasis basis;
};

class SpeedHistory {
public:
    static constexpr std::size_t samples_kept = 50;  // rolling cap per (key, device, machine)

    // Appends a sample for `key`, retaining measured samples ahead of inferred shares beyond `samples_kept`.
    void add(const std::string& key, SpeedSample sample);
    // Records per-metric and whole-pass samples from every completed pass in
    // this run. Returns false when there was no usable timing on a known machine.
    bool add_run(const RunFacts& facts, const MachineFacts& machine);

    // Prefer the exact combination over standalone observations. Never sum
    // solo costs to predict the cost of a shared decode.
    std::optional<SpeedEstimate> estimate(const PassState& pass, long long pixels,
                                          const MachineFacts& machine) const;
    // Offline reports may also use inferred shares or the same machine's other device.
    std::optional<SpeedEstimate> estimate_metric(const std::string& key, Device on, long long pixels,
                                                 const MachineFacts& machine) const;
    bool empty() const { return samples_.empty() && passes_.empty(); }
    // Hardware only matters when there are recorded speeds to match.
    MachineFacts machine_for_estimates() const { return empty() ? MachineFacts{} : this_machine({}, {}); }

    // Serializes/deserializes speeds.json (format 2); unreadable entries are skipped.
    nlohmann::json to_json() const;
    static SpeedHistory from_json(const nlohmann::json& data);

private:
    // Keyed by (metric or pass signature, device, machine), ordered oldest-first.
    using Samples = std::map<std::tuple<std::string, Device, std::string>, std::vector<SpeedSample>>;

    static void add_to(Samples& samples, const std::string& key, SpeedSample sample);
    static nlohmann::json json_of(const Samples& samples, bool metric = false);
    static void read_into(Samples& samples, const nlohmann::json& data, bool metric = false);

    std::string estimate_id(const MachineFacts& machine, Device on, bool structural) const;
    // Map the selector known before scoring to the model actually used by Vulkan.
    std::map<std::string, std::string> structural_gpu_;
    Samples samples_;  // per-metric samples
    Samples passes_;   // whole-pass samples (Device::gpu if any metric ran on GPU)
};

// Returns `<app_data_folder>/speeds.json`.
std::filesystem::path speed_history_file();
// Loads speed history from `file`, returning an empty history if missing or unreadable.
SpeedHistory load_speed_history(const std::filesystem::path& file);
// Appends `facts` to `file` atomically (temp_files.h). Returns true if written;
// skips writing if no samples were added or if `file` is unreadable or a newer format.
bool record_run_speeds(const RunFacts& facts, const MachineFacts& machine, const std::filesystem::path& file);

// Predicts whether `key` will run on GPU or CPU for a new video under `settings`
// (based on planned GPU checks and default routes).
Device metric_device(const Settings& settings, std::string_view key);

}  // namespace vml

// How fast this PC calculated each metric, kept from its runs (the window's
// and the command line's), for Saved Results' reports to estimate how long
// scoring saved results again would take: saved scores record no times. Each
// pass that ended done adds one sample per metric (its seconds a frame, the
// pass's time shared evenly by its metrics, pauses left out), with where it
// ran (GPU or CPU), on what (speed_machine: the CPU model, and for the GPU
// the CPU and GPU models: a PC whose CPU or GPU was changed is another
// machine to time) and the reference's size in pixels. The newest
// `samples_kept` of each metric, device and machine are kept, in speeds.json
// in the app's data folder (app_data_folder). An estimate takes only the
// samples of the machine as it is now: another CPU or GPU is not timed yet.
#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/run_record.h"

namespace vml {

struct Settings;

// One pass's speed of one metric.
struct SpeedSample {
    std::string on;                 // "gpu" or "cpu"
    long long pixels = 0;           // the reference's width x height
    double seconds_per_frame = 0;   // the pass's seconds, pauses left out, over its frames and metrics
    std::string machine{};          // speed_machine's, for `on`
};

// What a speed on `on` ("gpu" or "cpu") is told apart by: "cpu:<CPU model>",
// or "gpu:<CPU model> + <GPU>" (MachineFacts::scoring_gpu: the GPU chosen, or
// the GPUs listed, as the run picks its GPU, known without a GPU check);
// empty where a model is not known (no GPU can be named): a sample of none is
// not kept, and an estimate of none is unknown.
std::string speed_machine(const MachineFacts& machine, const std::string& on);

class SpeedHistory {
public:
    static constexpr std::size_t samples_kept = 50;  // of each metric and device, the newest

    // Adds a sample of `key`, dropping the oldest of its metric, device and machine past samples_kept.
    void add(const std::string& key, SpeedSample sample);
    // Adds a sample for each metric of each pass of `facts` that ended done,
    // with frames and a speed: its seconds without pauses over its frames,
    // shared evenly by its metrics (a YUV metric's planes ride with it), made
    // on `machine` (none kept for a device whose model it doesn't know).
    void add_run(const RunFacts& facts, const MachineFacts& machine);

    // The seconds a frame `key` would take for a reference of `pixels` on
    // `machine` as it is now: the median of its samples made there on `on`
    // ("gpu" or "cpu"; those of the other device there where it has none) at
    // the pixel count nearest `pixels`, scaled by the ratio of the two
    // counts. None where `key` has no sample on this machine.
    std::optional<double> seconds_per_frame(const std::string& key, const std::string& on, long long pixels,
                                            const MachineFacts& machine) const;
    bool empty() const { return samples_.empty(); }

    // {"format": 2, "samples": {"<key>": {"gpu": [[pixels, seconds a frame, machine], ...], "cpu": ...}}}
    nlohmann::json to_json() const;
    // What to_json wrote; anything unreadable in it is left out.
    static SpeedHistory from_json(const nlohmann::json& data);

private:
    // By metric, device and machine, oldest first.
    std::map<std::tuple<std::string, std::string, std::string>, std::vector<SpeedSample>> samples_;
};

// Where the history is kept: speeds.json in app_data_folder().
std::filesystem::path speed_history_file();
// The history in `file`: empty where there is none or it can't be read.
SpeedHistory load_speed_history(const std::filesystem::path& file);
// Adds the run's `facts` on `machine` (SpeedHistory::add_run) to the history
// in `file`, written whole (temp_files.h). Whether it was written; nothing is
// written where the run adds no sample.
bool record_run_speeds(const RunFacts& facts, const MachineFacts& machine, const std::filesystem::path& file);

// Where `settings` have a new video calculate `key`: "gpu" or "cpu", as a
// run plans it (job_runner.h's gpu_checks_for, with the routes
// Settings::take_default_routes gives a new video and the perceptual metrics'
// automatic_perceptual_backends): "gpu" where its plan asks a GPU (VMAF's
// Vulkan or CUDA, the Vulkan engine, Vship), else "cpu". Where a pass really
// ran is its PassTiming's `on`.
std::string metric_device(const Settings& settings, std::string_view key);

}  // namespace vml

// The line that says how far a video's metrics are, for example
//
//     CPU metrics: VMAF v1, PSNR, SSIM, XPSNR 23.3% (9.8 fps, 0:00:22 remaining)
//
// built from snapshots of the video's tasks (task_snapshot.h): which of its
// metrics are being calculated, where (on the CPU or the GPU) and how far
// along they are, or what they do before; with its tooltip and where its
// videos are decoded. Its words are made from the snapshots' typed facts
// alone, so no text of the engine's can stand on it, and every sentence it
// can say is in tests/reference/run_line_catalog.txt. They are English, as
// the command line shows them, or the window's language through a Wording.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "vml/hardware_decoding.h"
#include "vml/task_snapshot.h"

namespace vml {

// A value for a text's {field}: text, a whole number, or a number with a
// fraction; and a text's values, by their fields' names.
using WordingValue = std::variant<std::string, long long, double>;
using WordingValues = std::vector<std::pair<std::string, WordingValue>>;

// How the line is put into words: `text` gives an English text, with its
// {fields} as the Python app's tr() takes it, in the reader's language with
// the fields filled from `values`.
struct Wording {
    std::function<std::string(std::string_view english, const WordingValues& values)> text;
};

// The English, as the command line shows it: each text as it is, its fields
// filled in as Python's str.format fills them ("{name}", "{name:,}",
// "{name:.1f}").
const Wording& english();

// Metric numbers as the line shows them: "3", "1–2" or "1, 3".
std::string numbers_text(std::vector<int> numbers);

// Metrics under way, by their names on the line, and how the videos are
// decoded for them.
struct MetricsDecoding {
    std::vector<std::string> metrics;
    HardwareDecoding plan;
};

// A video's line, its tooltip, and where its videos are decoded.
struct MetricLine {
    // The CPU's metrics under way and then the GPU's, a part for those
    // running and one for each other state: with their figures, as "GPU
    // metrics: VMAF v0.6.1, VMAF NEG 50.0% (55.0 fps, 0:00:10 remaining)",
    // or with what they do, as "GPU metric: VMAF NEG (starting)". Numbered
    // where the line leaves metrics of the place out ("GPU metrics 1–2 of 5:
    // ..."), in the order their turns come: those that ended first.
    // "Canceling..." alone once the run is cancelled.
    std::vector<std::string> parts;
    // Every metric on a line of its own, in the same words.
    std::string tooltip;
    // Each way the videos are decoded now, for decoder_text and
    // decoder_tooltip; empty while nothing decodes.
    std::vector<MetricsDecoding> decoding;
};

// A video's line. `paused` puts "paused" in place of the speed and the time
// left.
MetricLine metric_line(const std::vector<TaskSnapshot>& tasks, bool paused, const Wording& wording = english());

// The line of a video once its run's Cancel is asked for, whatever its tasks
// still say: "Canceling..." alone, until they have ended.
MetricLine canceling_line(const std::vector<TaskSnapshot>& tasks, const Wording& wording = english());

// What a task's part of the line says apart from its figures (how far, how
// fast, the time left): its state, what it does, why it starts over, its
// pass, what it waits for, and its metrics moved to the CPU, done or on the
// GPU.
struct TaskShape {
    TaskStatus state = TaskStatus::starting;
    Activity activity = Activity::none;
    Restart restart = Restart::none;
    std::optional<std::array<long long, 3>> phase;
    std::optional<Device> waiting_for;
    std::vector<std::string> waiting_on;
    bool waiting_on_others = false;
    std::vector<std::string> cpu_keys;
    std::vector<std::string> done_keys;
    std::vector<std::string> gpu_keys;
    bool all_frames = false;  // the last is in
    bool operator==(const TaskShape&) const = default;
};
using LineShape = std::vector<TaskShape>;

// What a video's line says apart from its figures. The window and the
// command line draw a line again at once when this changes, and for new
// figures once a second.
LineShape line_shape(const std::vector<TaskSnapshot>& tasks);

// Where the videos are decoded, as the line shows it: "Decoding on the GPU"
// for both, else "Decoding: reference on the CPU and GPU, test video on the
// GPU"; nothing while nothing decodes. `source_only` for a resolution test,
// which decodes only the reference.
std::string decoder_text(const std::vector<MetricsDecoding>& decoding, bool source_only,
                         const Wording& wording = english());

// Which metrics a video is decoded for on the CPU and which on the GPU, a
// line for each video that is decoded on both: "Reference: CPU for PSNR; GPU
// for SSIMULACRA2".
std::string decoder_tooltip(const std::vector<MetricsDecoding>& decoding, bool source_only,
                            const Wording& wording = english());

}  // namespace vml

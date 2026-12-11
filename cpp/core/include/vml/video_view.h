// What is shown of a running video, worked out from its state (video_state.h) alone, as facts and not yet as words
// (video_words.h): how far it is, what stands beside that, what the CPU and the GPU each do for it, and where it is
// decoded. The window's lines, its progress button and the command line are all made of it, and none of them works
// anything out.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/run_status.h"
#include "vml/video_state.h"

namespace vml {

// What the user has the run do.
enum class Hold { none, paused, canceling };

// What stands where the time left stands.
enum class Happens {
    time_left,         // the time left, where it is known
    waits_first,       // for its turn, before its first frame
    waits_for_gpu,     // in the middle
    waits_for_cpu,
    starts,
    checks_black_bars,
    starts_over,       // VideoView::start_over
    goes_on_longer,    // than its files promise
    finishes,
    counts_frames,
    is_paused,
    is_canceled,
};

// Why metrics start over, until they count frames again, and whether on the CPU.
struct StartOver {
    Restart why = Restart::none;
    bool on_cpu = false;
    bool operator==(const StartOver&) const = default;
};

// Metrics of one place that do the same.
struct MetricGroup {
    enum class Doing {
        waits_for_video,  // for its other metrics: waits_for
        waits_for_gpu,    // which another video uses
        waits_for_cpu,
        starts,
        checks_black_bars,
        starts_over,  // start_over
        plays,
        failed,
    };

    std::vector<std::string> names;
    std::vector<int> numbers;  // each one's, of all the place's metrics
    Doing doing = Doing::starts;
    std::optional<StartOver> start_over{};
    std::vector<std::string> waits_for{};
    // Of passes that play side by side, the least done one's percent, and the speed and the time of the one that takes
    // longest. Not known: none, 0.
    std::optional<double> percent{};
    double fps = 0.0;
    std::optional<double> seconds_left{};
    bool operator==(const MetricGroup&) const = default;
};

// What the CPU or the GPU does for the video.
struct PlaceView {
    Device place = Device::cpu;
    int metrics = 0;                    // it has in all
    bool in_turns = false;              // whether some wait for others of them: not all run side by side
    std::vector<MetricGroup> groups{};  // under way, else those that wait, else those that failed; none: all done
    std::vector<std::string> failed{};  // while others go on
    bool operator==(const PlaceView&) const = default;
};

// Where a pass decodes the two videos, and for which metrics.
struct DecodingView {
    std::vector<std::string> metrics;
    bool reference_on_gpu = false;
    bool test_video_on_gpu = false;
    bool operator==(const DecodingView&) const = default;
};

// The names of `keys` as they are shown, the same in every language: short, without units, each once. A plane is named as
// its metric, unless it is among those `asked` for.
std::vector<std::string> shown_names(const std::vector<std::string>& keys, const std::vector<std::string>& asked = {});

struct VideoView {
    std::optional<double> percent{};         // none: nothing scored yet, or its number of frames is not known
    std::optional<long long> frames_done{};  // in place of the percent where that number is not known
    Happens happens = Happens::time_left;
    std::optional<double> seconds_left{};    // with Happens::time_left
    std::optional<StepProgress> check{};     // with Happens::checks_black_bars
    std::optional<StartOver> start_over{};   // with Happens::starts_over
    double counting_seconds = 0.0;           // with Happens::counts_frames: so far

    std::vector<PlaceView> places{};       // each that the video's metrics use; none once it is canceled
    std::vector<DecodingView> decoding{};  // of the passes under way, else of the one before; none: not known
    bool operator==(const VideoView&) const = default;
};

// `state` under the user's `hold`. `since`: the seconds since it came, without pauses: the times left go on between two
// states.
VideoView view_of(const VideoState& state, Hold hold = Hold::none, double since = 0.0);

// Whether the two say the same but for their figures: what is shown is drawn again at once where not, and once a second
// for new figures.
bool same_but_figures(const VideoView& a, const VideoView& b);

}  // namespace vml

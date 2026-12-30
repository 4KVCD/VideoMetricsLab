// Presentation view-model derived purely from VideoState (video_state.h),
// before localization/formatting (video_words.h). Shared by the GUI and CLI.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/run_status.h"
#include "vml/video_state.h"

namespace vml {

// User-initiated pause/cancel state overlaid onto the view.
enum class Hold { none, paused, canceling };

// Headline status displayed beside the progress percentage.
enum class VideoStatus {
    time_left,         // ETA when known
    waits_first,       // queued before first frame
    waits_for_gpu,     // mid-run wait for GPU
    waits_for_cpu,
    starts,
    checks_black_bars,
    starts_over,       // see VideoView::start_over
    goes_on_longer,    // stream exceeded expected frame count
    finishes,
    counts_frames,
    is_paused,
    is_canceled,
};

// Reason metrics are restarting (shown until frames resume) and whether moving to CPU.
struct RestartInfo {
    Restart why = Restart::none;
    bool on_cpu = false;
    bool operator==(const RestartInfo&) const = default;
};

// Metrics on one device sharing the same current activity.
struct MetricGroup {
    enum class State {
        waits_for_video,  // waiting on this video's other metrics (`waits_for`)
        waits_for_gpu,    // waiting on another video's GPU work
        waits_for_cpu,
        starts,
        checks_black_bars,
        starts_over,  // see `start_over`
        running,
        failed,
    };

    std::vector<std::string> names;
    std::vector<int> numbers;  // 1-based indices within this device's metric list
    State doing = State::starts;
    std::optional<RestartInfo> start_over{};
    std::vector<std::string> waits_for{};
    // For concurrent passes: minimum percent, plus fps and ETA of the slowest pass.
    std::optional<double> percent{};
    double fps = 0.0;
    std::optional<double> seconds_left{};
    bool operator==(const MetricGroup&) const = default;
};

// Per-device (CPU or GPU) summary for a running video.
struct DeviceSummary {
    Device place = Device::cpu;
    int metrics = 0;                    // total metrics assigned to this device
    bool sequential = false;              // true if metrics run sequentially rather than all concurrently
    std::vector<MetricGroup> groups{};  // active, else waiting, else failed; empty when all done
    std::vector<std::string> failed{};  // failed metrics while others continue
    bool operator==(const DeviceSummary&) const = default;
};

// Active decode placement (CPU vs GPU) for a group of metrics.
struct DecodingView {
    std::vector<std::string> metrics;
    bool reference_on_gpu = false;
    bool test_video_on_gpu = false;
    bool operator==(const DecodingView&) const = default;
};

// Returns deduplicated short display names for `keys` (language-independent,
// without units), collapsing unrequested YUV planes onto their parent metric.
std::vector<std::string> shown_names(const std::vector<std::string>& keys, const std::vector<std::string>& asked = {});

struct VideoView {
    std::optional<double> percent{};         // nullopt if nothing scored or length unknown
    std::optional<long long> frames_done{};  // shown instead of percent when length is unknown
    VideoStatus happens = VideoStatus::time_left;
    std::optional<double> seconds_left{};    // valid when happens == time_left
    std::optional<StepProgress> check{};     // valid when happens == checks_black_bars
    std::optional<RestartInfo> start_over{};   // valid when happens == starts_over
    double counting_seconds = 0.0;           // elapsed seconds for happens == counts_frames

    std::vector<DeviceSummary> places{};       // CPU/GPU summaries; empty when canceled
    std::vector<DecodingView> decoding{};  // active (or most recent) decode placement
    bool operator==(const VideoView&) const = default;
};

// Computes the VideoView for `state` under `hold`, advancing ETAs by `since`
// active (non-paused) seconds since `state` was emitted.
VideoView view_of(const VideoState& state, Hold hold = Hold::none, double since = 0.0);

// True if `a` and `b` differ only in numeric figures (used to throttle UI
// redraws to 1 Hz for numeric ticks while redrawing immediately on state changes).
bool same_but_figures(const VideoView& a, const VideoView& b);

}  // namespace vml

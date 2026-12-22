// Live execution state snapshot for a single running video (owned by JobRun /
// state_writer.h and emitted on each transition via RunEvents::video_state).
// Drives all live UI and CLI progress displays (video_view.h, video_words.h).
//
// Each metric belongs to one PassState (a single decode-and-score pass). On
// error, either the same pass increments `attempt` with its remaining metrics,
// or metrics migrate to a newly appended pass (e.g. low-memory split or CPU
// fallback). Completed metrics remain done unless the whole pass restarts.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/hardware_decoding.h"
#include "vml/run_status.h"

namespace vml {

enum class PassPhase {
    queued,      // waiting for a scheduler slot or prerequisite passes (PassState::wait)
    starting,    // starting decoders and scorers
    black_bars,  // detecting black bars
    playing,     // actively scoring frames
    finishing,   // last frame received; aggregating scores
    ended,
};

enum class MetricPhase {
    to_do,  // pending (including metrics from an ended pass awaiting retry)
    running,
    done,
    failed,  // terminal failure
    canceled,
};

struct MetricState {
    std::string key;             // metric or plane key
    Device place = Device::cpu;  // planned device, updated once scorer reports actual placement
    MetricPhase phase = MetricPhase::to_do;
    std::string failure{};  // failure reason when phase == failed
    bool operator==(const MetricState&) const = default;
};

// Blocking dependencies for a queued pass: earlier passes of this video and/or
// work from other videos (`others`). Empty means ready to start immediately.
struct PassWait {
    std::vector<int> passes;
    bool others = false;
    bool operator==(const PassWait&) const = default;
};

struct PassState {
    int id = 0;  // stable across attempts
    int attempt = 1;
    int began = 0;  // 1-based start order among this video's passes; 0 while queued
    Device queue = Device::cpu;  // scheduler queue (GPU if the pass uses both)
    PassPhase phase = PassPhase::queued;
    std::vector<MetricState> metrics{};
    std::optional<PassWait> wait{};  // populated while queued
    std::vector<int> after{};        // pass IDs this pass has waited for (serialized against)
    // Restart reason shown until the first frame of this attempt/pass is counted.
    Restart restart = Restart::none;
    std::vector<std::string> restarting{};
    std::vector<std::string> to_cpu{};
    std::optional<StepProgress> check{};         // black-bar detection progress
    long long frames = 0;                        // frames scored in this attempt
    std::optional<long long> length{};           // expected total frames; nullopt if unknown
    bool past_length = false;                    // true if stream exceeded `length`
    double fps = 0.0;                            // recent speed; the whole attempt's once ended; 0 if unknown
    std::optional<HardwareDecoding> decoding{};  // active decode plan once reported

    bool under_way() const { return phase != PassPhase::queued && phase != PassPhase::ended; }
    // Metrics in this pass that are still to_do or running.
    std::vector<std::string> left() const;
    bool operator==(const PassState&) const = default;
};

// Post-pass finalization step for a video.
enum class VideoStep { none, putting_scores_together, counting_frames, reading_bitrate };

enum class VideoEnd { none, finished, some_failed, failed, canceled };

struct VideoState {
    unsigned long long version = 0;  // monotonically incremented on every update
    std::vector<std::string> asked;  // requested metric keys (used by shown_names())
    std::vector<PassState> passes;   // planned passes followed by dynamically spawned passes
    VideoStep step = VideoStep::none;
    VideoEnd end = VideoEnd::none;
    std::vector<FallbackNote> fallbacks;  // recorded GPU/decoder fallbacks
    // Overall monotonic progress computed by video_progress.h.
    std::optional<double> percent;       // nullopt if nothing scored or length unknown
    std::optional<double> seconds_left;  // nullopt while unknown or after passes end
    bool operator==(const VideoState&) const = default;
};

// Maps `pass`'s metric keys back to the keys in `state.asked` (collapsing
// unrequested YUV planes onto their parent metric).
std::vector<std::string> asked_keys(const VideoState& state, const PassState& pass);

// Validates VideoState invariants for tests/replays; returns the first violation or empty.
std::string broken_rule(const VideoState& state);

}  // namespace vml

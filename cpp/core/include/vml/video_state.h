// What a running video is doing: its passes, what each does and how far it is, and the video's own last steps. One for
// each video, written by its run alone (JobRun, state_writer.h) and sent whole at each change (RunEvents::video_state).
// Everything shown of a running video is made from it.
//
// A pass is what runs at one time with one decoder a video. A metric stands in one pass: the one that has made it, is
// making it or will make it. Where something goes wrong there are two ways on:
// - the same pass again with all the metrics it still has: its next attempt;
// - anything else, as two parts where the memory was too small, or one metric on the CPU: the metrics leave their pass
//   for a new one, which has the reason.
// What a pass has made stays made either way, unless all of it is calculated again.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/hardware_decoding.h"
#include "vml/run_status.h"

namespace vml {

enum class PassPhase {
    queued,      // no lane has taken it, or it waits for its turn to start again (PassState::wait)
    starting,    // its decoders and scorers start
    black_bars,  // the videos' black bars are looked for
    playing,     // it has counted a frame
    finishing,   // the last frame is in
    ended,
};

enum class MetricPhase {
    to_do,  // also of an ended pass that gave no score of it, until its task has ended: it may be tried again
    running,
    done,
    failed,  // nothing tries it again
    canceled,
};

struct MetricState {
    std::string key;             // as it is calculated: a plane has its own (as_asked names it)
    Device place = Device::cpu;  // as planned, then as its scorer says
    MetricPhase phase = MetricPhase::to_do;
    std::string failure;  // of a failed one: why
    bool operator==(const MetricState&) const = default;
};

// What keeps a queued pass: these passes of the video, another video's or run's, or both; neither: it starts in a
// moment.
struct PassWait {
    std::vector<int> passes;
    bool others = false;
    bool operator==(const PassWait&) const = default;
};

struct PassState {
    int id = 0;  // its own through every attempt
    int attempt = 1;
    Device queue = Device::cpu;  // the queue it waits in: the GPU's for one that needs both
    PassPhase phase = PassPhase::queued;
    std::vector<MetricState> metrics;
    std::optional<PassWait> wait;  // of a queued one
    // Why this attempt, or this pass, was made, until its first frame: the metrics that is about, and those of them
    // that go on on the CPU.
    Restart restart = Restart::none;
    std::vector<std::string> restarting;
    std::vector<std::string> to_cpu;
    std::optional<StepProgress> check;         // how far the look for black bars is, where it says
    long long frames = 0;                      // of this attempt
    std::optional<long long> length;           // promised by the videos' files; none: not known
    bool past_length = false;                  // the videos go on past it
    double fps = 0.0;                          // as its scorer says; 0: not known yet
    std::optional<HardwareDecoding> decoding;  // where it decodes each video, once it has said so

    // Those of its metrics that are neither made nor given up.
    std::vector<std::string> left() const;
    bool operator==(const PassState&) const = default;
};

// What the run does for the video once its passes have ended.
enum class VideoStep { none, putting_scores_together, counting_frames, reading_bitrate };

enum class VideoEnd { none, finished, some_failed, failed, canceled };

struct VideoState {
    unsigned long long version = 0;  // one up with each change
    std::vector<PassState> passes;   // in the order they run
    VideoStep step = VideoStep::none;
    VideoEnd end = VideoEnd::none;
    std::vector<FallbackNote> fallbacks;  // what was calculated another way, and why
    bool operator==(const VideoState&) const = default;
};

// The first of a state's rules that `state` breaks, in words, for the tests and replays; empty: none.
std::string broken_rule(const VideoState& state);

}  // namespace vml

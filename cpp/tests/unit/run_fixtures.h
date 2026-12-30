// In-memory scorer inputs and the real scheduler events observed by tests.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "video_word_rules.h"
#include "vml/append.h"
#include "vml/job_runner.h"
#include "vml/results.h"
#include "vml/run_events.h"
#include "vml/task_plan.h"
#include "vml/video_state.h"
#include "vml/video_view.h"
#include "vml/video_words.h"
#include "vml/vmaf_job.h"

namespace vml::test {

// A result with these metrics, each scored on these frames, and this VMAF
// model.
inline ComparisonResult result_with(const std::vector<std::pair<std::string, std::vector<int>>>& metrics,
                                    const std::string& model = "") {
    ComparisonResult result;
    result.model = model;
    for (const auto& [key, frames] : metrics) {
        FrameMetricResult metric{key, frames, {}, {}, {}};
        for (const int frame : frames) {
            metric.time.push_back(frame / 24.0);
            metric.values.push_back(static_cast<float>(frame));
        }
        result.metric_results.add(std::move(metric));
    }
    return result;
}

// A video whose metrics are calculated in these tasks.
inline VmafJob job_of(const std::vector<MetricTask>& tasks, int subsample = 1) {
    VmafJob job;
    job.options.switches.set("vmaf", false);
    for (const MetricTask& task : tasks) {
        for (const std::string& key : task.metric_keys) {
            job.metric_keys.push_back(key);
            job.options.set_metric_enabled(key, true);
        }
    }
    job.options.n_subsample = subsample;
    job.tasks = tasks;
    return job;
}

// A perceptual task's output with these metrics, each scored on these frames.
inline DirectTaskOutput output_with(const std::vector<std::pair<std::string, std::vector<int>>>& metrics,
                                    long long compared = 0) {
    DirectTaskOutput output;
    output.metrics = result_with(metrics).metric_results;
    output.source_crop = CropBox{3840, 1608, 0, 276};
    output.compared_frame_count = compared;
    return output;
}

using StateWatcher = std::function<void(std::size_t video, const VideoState& state)>;

// What a video's lines say but for its percent and its time left, which the clock has a part in, and its decoders:
// "Starting | CPU metrics: PSNR".
inline std::string said_of(const VideoState& state) {
    const VideoView view = view_of(state);
    const VideoProgressText words = format_video_progress(view);
    std::string said = view.happens == VideoStatus::time_left ? "runs" : words.beside;
    for (const std::string& place : words.places) {
        said += " | " + place;
    }
    return said;
}

inline ComparisonResult two_frames(const std::vector<std::string>& keys, const std::string& model = {}) {
    std::vector<std::pair<std::string, std::vector<int>>> scores;
    for (const auto& key : keys) scores.emplace_back(key, std::vector<int>{0, 1});
    return result_with(scores, model);
}

inline void add_direct(VmafJob& job, TaskKind kind, const std::vector<std::string>& keys) {
    append(job.metric_keys, keys);
    job.tasks.push_back({kind, keys});
}

inline VmafJob with_direct(VmafJob job, TaskKind kind, const std::vector<std::string>& keys) {
    add_direct(job, kind, keys);
    return job;
}

inline const TaskRunner no_ffmpeg = [](const auto&...) -> ComparisonResult {
    throw std::logic_error("Unexpected FFmpeg task");
};

// A one-way signal between lanes. A broken scheduler should fail a check instead of hanging the suite.
class Signal {
public:
    void send() { std::call_once(once_, [this] { sent_.set_value(); }); }
    bool wait() const { return ready_.wait_for(std::chrono::seconds(30)) == std::future_status::ready; }

private:
    std::once_flag once_;
    std::promise<void> sent_;
    std::shared_future<void> ready_ = sent_.get_future().share();
};

inline const PassState* pass_of(const VideoState& state, const std::string& key) {
    for (const auto& pass : state.passes) {
        if (std::ranges::find(pass.metrics, key, &MetricState::key) != pass.metrics.end()) return &pass;
    }
    return nullptr;
}

inline PassState pass_with(const VideoState& state, const std::string& key) {
    if (const auto* pass = pass_of(state, key)) return *pass;
    throw std::logic_error("No pass for " + key);
}

// What a run reported, by video.
struct Reported {
    struct Partial {
        ComparisonResult result;
        std::string message;
        std::string stderr_tail;
        MetricFailures failures;
    };
    std::mutex mutex;  // Different videos can finish on different threads.
    std::atomic<int> starts = 0, updates = 0;
    int cancelled = 0;
    std::map<std::size_t, ComparisonResult> finished;
    std::map<std::size_t, std::string> failed;
    std::map<std::size_t, FailureCause> causes;
    std::map<std::size_t, Partial> partial;
    std::vector<std::string> withdrawn;
    std::map<std::size_t, VideoState> states;
    std::map<std::size_t, std::vector<std::string>> published;  // keys of the last provisional or final result
    std::map<std::size_t, RunFacts> facts;
    RunEvents events;

    // The generated sequences attach the seed and scorer actions to a failed invariant.
    std::function<void(std::size_t, const std::string&)> problem = [](std::size_t video, const std::string& reason) {
        ADD_FAILURE() << "Video " << video << ": " << reason;
    };

    explicit Reported(StateWatcher watch = {}) {
        events.video_state = [this, watch = std::move(watch)](std::size_t video, const VideoState& state) {
            const std::lock_guard lock(mutex);
            auto& last = states[video];
            if (last.percent && state.percent.value_or(-1.0) < *last.percent) problem(video, "Progress fell");
            if (state.end == VideoEnd::none && state.percent.value_or(0.0) > 99.9) problem(video, "Premature 100%");
            if (auto error = broken_rule(state); !error.empty()) problem(video, error);
            if (auto error = broken_rule_of(format_video_progress(view_of(state))); !error.empty()) problem(video, error);
            last = state;
            if (watch) watch(video, state);
        };
        events.scores_withdrawn = [this](std::size_t, const MetricResultSet& scores) {
            const std::lock_guard lock(mutex);
            append(withdrawn, scores.keys());
        };
        events.job_started = [this](std::size_t) { ++starts; };
        events.job_finished = [this](std::size_t index, const ComparisonResult& result) {
            const std::lock_guard lock(mutex);
            published[index] = result.metric_results.keys();
            EXPECT_TRUE(finished.emplace(index, result).second);
        };
        events.job_failed = [this](std::size_t index, const auto& message, const auto&, FailureCause cause) {
            const std::lock_guard lock(mutex);
            EXPECT_TRUE(failed.emplace(index, message).second);
            causes.emplace(index, cause);
        };
        events.job_partially_failed = [this](std::size_t index, const auto& result, const auto& message,
                                             const auto& tail, const auto& failures) {
            const std::lock_guard lock(mutex);
            published[index] = result.metric_results.keys();
            EXPECT_TRUE(partial.emplace(index, Partial{result, message, tail, failures}).second);
        };
        events.result_updated = [this](std::size_t index, const ComparisonResult& result) {
            const std::lock_guard lock(mutex);
            published[index] = result.metric_results.keys();
            ++updates;
        };
        events.cancelled = [this] { ++cancelled; };
        events.job_facts = [this](std::size_t i, const RunFacts& sent) {
            const std::lock_guard lock(mutex);
            EXPECT_TRUE(facts.emplace(i, sent).second);
        };
    }

    // Scorers run outside the job lock. Inspect a snapshot while another lane can still report.
    VideoState latest(std::size_t video = 0) {
        const std::lock_guard lock(mutex);
        return states.at(video);
    }

    bool has_scores(std::initializer_list<std::string> keys, std::size_t video = 0) {
        const std::lock_guard lock(mutex);
        const auto found = published.find(video);
        return found != published.end() && std::ranges::all_of(keys, [&](const auto& key) {
            return std::ranges::find(found->second, key) != found->second.end();
        });
    }

    void run(const std::vector<VmafJob>& jobs, const TaskRunner& score, const CancelToken& cancel = {}) {
        run_jobs(jobs, events, score, cancel);
    }

    void run(const std::vector<VmafJob>& jobs, const TaskRunner& score, const DirectTaskRunner& direct,
             bool together = false, const CancelToken& cancel = {}, int capacity = gpu_pass_capacity) {
        run_jobs(jobs, events, score, direct, together, capacity, cancel);
    }
};

}  // namespace vml::test

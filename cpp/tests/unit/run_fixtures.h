// A run's videos and its scorers' results, for the tests of the runs (job_runner_test.cpp, run_states_test.cpp).
#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "video_word_rules.h"
#include "vml/perceptual.h"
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
inline PerceptualTaskOutput output_with(const std::vector<std::pair<std::string, std::vector<int>>>& metrics,
                                 long long compared = 0) {
    PerceptualTaskOutput output;
    output.metrics = result_with(metrics).metric_results;
    output.source_crop = CropBox{3840, 1608, 0, 276};
    output.compared_frame_count = compared;
    return output;
}

using StateWatcher = std::function<void(std::size_t video, const VideoState& state)>;

// Each state a run sends holds to its rules (broken_rule), and the words made of it to theirs (broken_rule_of): so every
// test of a run is one of what is said of its videos. `then` is told the states besides.
inline void hold_to_the_rules(RunEvents& events, StateWatcher then = nullptr) {
    events.video_state = [then = std::move(then)](std::size_t video, const VideoState& state) {
        EXPECT_EQ(broken_rule(state), "");
        EXPECT_EQ(broken_rule_of(video_words(view_of(state))), "");
        if (then) {
            then(video, state);
        }
    };
}

// What a video's lines say but for its percent and its time left, which the clock has a part in, and its decoders:
// "Starting | CPU metrics: PSNR".
inline std::string said_of(const VideoState& state) {
    const VideoView view = view_of(state);
    const VideoWords words = video_words(view);
    std::string said = view.happens == Happens::time_left ? "runs" : words.beside;
    for (const std::string& place : words.places) {
        said += " | " + place;
    }
    return said;
}

}  // namespace vml::test

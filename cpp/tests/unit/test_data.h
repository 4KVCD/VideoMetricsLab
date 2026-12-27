// Videos, scores and comparisons made up for a test: what a file or a run
// would have given, without either. The test sets what else it is about.
#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml::test {

// A video of that size. A function, not VideoInfo{.width = ...}: clang refuses
// one that leaves out a field with no default.
inline VideoInfo video(int width, int height, const std::filesystem::path& path = {}) {
    VideoInfo info;
    info.path = path;
    info.width = width;
    info.height = height;
    return info;
}

inline VideoInfo vvc_video(const std::filesystem::path& path, int width, int height) {
    auto info = video(width, height, path);
    info.codec_name = "vvc";
    info.pix_fmt = "yuv420p10le";
    return info;
}

// The frames a second of the scores and comparisons made here.
inline constexpr double frames_per_second = 30.0;

// `key`'s scores, one a frame from frame 0, as FFmpeg gives them.
inline FrameMetricResult scores(const std::string& key, std::vector<float> values) {
    FrameMetricResult metric{key, {}, {}, std::move(values), current_ffmpeg_provenance(key, "9.0.1")};
    for (int frame = 0; frame < static_cast<int>(metric.values.size()); ++frame) {
        metric.frame.push_back(frame);
        metric.time.push_back(frame / frames_per_second);
    }
    return metric;
}

// `test` compared with `source`.
inline ComparisonResult comparison(const std::filesystem::path& source, const std::filesystem::path& test,
                                   const std::vector<FrameMetricResult>& metrics) {
    ComparisonResult result;
    result.source = source;
    result.distorted = test;
    result.fps = frames_per_second;
    for (const FrameMetricResult& metric : metrics) {
        result.metric_results.add(metric);
    }
    return result;
}

}  // namespace vml::test

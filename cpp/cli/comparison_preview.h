// Preview the scheduler's initial pass placement without starting scoring workers.
#pragma once
#include <sstream>
#include "compare_parts.h"
#include "vml/metrics.h"
#include "vml/platform/console.h"
#include "vml/platform/paths.h"

namespace vml::cli {

inline std::string crop_summary(const VmafOptions& options) {
    const auto edges = [](CropEdges cut) {
        return std::to_string(cut.top) + "/" + std::to_string(cut.bottom) + "/" +
               std::to_string(cut.left) + "/" + std::to_string(cut.right);
    };
    switch (options.crop_mode) {
    case CropMode::manual:
        return "top/bottom/left/right  reference " + edges(options.manual_source_crop) +
               "  test " + edges(options.manual_test_crop);
    case CropMode::none: return "none";
    case CropMode::source_only: return "automatic from reference at run time";
    case CropMode::automatic: return "automatic at run time";
    }
    return {};
}

inline int print_preview(const Comparisons& comparisons) {
    std::ostringstream text;
    text << "Comparison plan (estimated before runtime fallbacks)\n";
    const auto describe = [&text](const VideoInfo& info) {
        text << "  " << info.codec_name << " " << info.width << 'x' << info.height << " " << info.pix_fmt;
        if (info.fps > 0) text << " " << info.fps << " fps";
        text << '\n';
    };
    bool failed = false;
    for (const auto& group : comparisons) {
        text << "Reference  " << platform::path_text(group->reference);
        if (!group->planner) {
            text << "  " << group->error << '\n';
            failed = true;
            continue;
        }
        describe(group->source);
        auto& planner = *group->planner;
        const auto preview = [&](const TestVideo& video, const VmafJob* job) {
            text << "Test  " << platform::path_text(video.path) << video.variant;
            if (!video.display.empty()) text << "  " << video.display;
            if (video.info) describe(*video.info);
            else text << '\n';
            if (!video.error.empty()) {
                text << "  Cannot compare  " << video.error << '\n';
                failed = true;
                return;
            }
            const auto& options = job ? job->options : video.options;
            text << "  Crop  " << crop_summary(options) << "\n  Scale  ";
            if (options.resample_test) {
                text << "down to width " << options.resample_test->width << " and back with "
                     << options.resample_test->scaler;
            } else {
                text << (options.scale_direction == ScaleDirection::source_to_distorted
                             ? "reference to test" : "test to reference")
                     << " if needed with " << options.scale_algorithm;
            }
            text << '\n';
            if (video.from_cache) text << "  Cached  " << metric_labels(video.metrics) << '\n';
            if (!job) return;
            if (!job->cached_metrics.empty()) text << "  Cached  " << metric_labels(job->cached_metrics.keys()) << '\n';
            int number = 0;
            for (const auto& pass : planner.passes(*job)) {
                text << "  Pass " << ++number;
                for (const auto& [key, device] : pass) {
                    text << "  " << key << (device == Device::gpu ? " (GPU)" : " (CPU)");
                }
                text << '\n';
            }
        };
        for (std::size_t i = 0; i < planner.jobs.size(); ++i) preview(planner.job_target(i), &planner.jobs[i]);
        for (const auto& video : planner.videos) {
            if (video.from_cache || !video.error.empty()) preview(video, nullptr);
            for (const auto& extra : video.other_displays) {
                if (extra.from_cache || !extra.error.empty()) preview(extra, nullptr);
            }
        }
    }
    if (!platform::write_text(platform::Stream::output, text.str())) return exit_failed;
    return failed ? exit_input : exit_ok;
}

}  // namespace vml::cli

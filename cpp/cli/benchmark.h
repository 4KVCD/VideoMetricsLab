// Process counters exclude child processes, including isolated GPU workers.
#pragma once
#include <iomanip>
#include <sstream>
#include "compare_parts.h"
#include "progress.h"
#include "vml/metrics.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace vml::cli {

inline std::string benchmark_resources() {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "CLI process through scoring (excludes child processes)";
#ifdef _WIN32
    FILETIME created{}, ended{}, kernel{}, user{};
    if (GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user)) {
        const auto seconds = [](FILETIME time) {
            return (static_cast<double>(time.dwHighDateTime) * 4294967296.0 + time.dwLowDateTime) / 1e7;
        };
        out << "  CPU " << seconds(kernel) + seconds(user) << " s";
    } else out << "  CPU unavailable";
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        out << "  peak " << static_cast<double>(counters.PeakWorkingSetSize) / 1048576.0 << " MB";
    } else out << "  peak unavailable";
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        const auto seconds = [](timeval time) {
            return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_usec) / 1e6;
        };
#ifdef __APPLE__
        constexpr double units_per_mb = 1048576.0;
#else
        constexpr double units_per_mb = 1024.0;
#endif
        out << "  CPU " << seconds(usage.ru_utime) + seconds(usage.ru_stime) << " s"
            << "  peak " << static_cast<double>(usage.ru_maxrss) / units_per_mb << " MB";
    } else out << "  CPU and peak unavailable";
#endif
    return out.str();
}

// Count shared frames once. PassClock already excludes pauses and startup
// unless the pass was too short to measure steady throughput.
inline std::string pass_measurement(const PassTiming& pass, const VmafOptions& options) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "  " << metric_labels(pass.metric_keys);
    if (pass.metric_keys.size() > 1) out << " (shared)";
    out << "  " << pass.end << "  " << pass.frames << " pairs  startup ";
    if (pass.setup_seconds && pass.frames > 0 && pass.paused_seconds == 0) out << *pass.setup_seconds << " s";
    else out << "unavailable";
    out << "  decoded pairs ";
    if (pass.delivery_fps && pass.decode && pass.end == "done" && options.range_start == 0 &&
        !options.leads.any() && options.n_subsample == 1 && options.ssim_step == 1 && !options.resample_test) {
        out << std::setprecision(2) << *pass.delivery_fps << " fps";
    } else out << "unavailable";
    out << "  steady scoring ";
    if (pass.whole_pass_fps || pass.fps <= 0 || !pass.setup_seconds) out << "unavailable";
    else out << std::setprecision(2) << pass.fps << " fps";
    out << "  decode " << (pass.decode ? pass.decode->describe() : "unknown");
    out << "  score " << (pass.gpu_keys.empty() ? "CPU" :
                          pass.gpu_keys.size() == pass.metric_keys.size() ? "GPU" : "CPU+GPU");
    return out.str();
}

inline void print_benchmark(const Comparisons& comparisons, Progress& progress) {
    const auto emit = [&](const std::string& text) {
        if (progress.jsonl()) progress.event({{"event", "benchmark"}, {"text", text}});
        else platform::write_text(platform::Stream::output, text + "\n");
    };
    emit(benchmark_resources());
    emit("Decoded pairs measure pipeline delivery between reports. Scoring includes final drain.");
    const auto report = [&](const TestVideo& video) {
        if (video.from_cache) emit(video.label() + "  cached (no timing)");
        else if (!video.facts || video.facts->passes.empty()) emit(video.label() + "  timing unavailable");
        else {
            emit(video.label());
            for (const auto& pass : video.facts->passes) emit(pass_measurement(pass, video.facts->settings.options));
        }
    };
    for (const auto& group : comparisons) {
        if (!group->planner) continue;
        for (const auto& video : group->planner->videos) {
            report(video);
            for (const auto& extra : video.other_displays) report(extra);
        }
    }
}

}  // namespace vml::cli

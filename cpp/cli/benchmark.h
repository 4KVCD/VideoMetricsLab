// Report parent and worker resources separately. Their peaks need not coincide.
#pragma once
#include <iomanip>
#include <sstream>
#include "compare_parts.h"
#include "progress.h"
#include "vml/decode_timing.h"
#include "vml/metrics.h"
#include "vml/platform/process.h"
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

class BenchmarkScope {
public:
    explicit BenchmarkScope(bool enabled) : active_(enabled) {
        if (active_) measure(true);
    }
    ~BenchmarkScope() {
        if (active_) measure(false);
    }

private:
    static void measure(bool enabled) {
        decode_timing::enabled = enabled;
#ifdef _WIN32
        platform::measure_child_jobs(enabled);
#endif
    }
    bool active_;
};

inline std::string benchmark_resources() {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "Through scoring | CLI";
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
        out << "  peak working set " << static_cast<double>(counters.PeakWorkingSetSize) / 1048576.0 << " MB";
    } else out << "  peak unavailable";
    const auto children = platform::child_usage();
    out << " | Worker and helper jobs";
    if (children.cpu_available) out << "  CPU " << children.cpu_seconds << " s";
    else out << "  CPU unavailable";
    if (children.peak_available && children.largest_peak_bytes > 0) {
        out << "  largest job peak commit " << static_cast<double>(children.largest_peak_bytes) / 1048576.0 << " MB";
    } else out << "  peak unavailable";
#else
    const auto report = [&](int who) {
        rusage usage{};
        if (getrusage(who, &usage) != 0) {
            out << "  CPU and peak unavailable";
            return;
        }
        const auto seconds = [](timeval time) {
            return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_usec) / 1e6;
        };
#ifdef __APPLE__
        constexpr double units_per_mb = 1048576.0;
#else
        constexpr double units_per_mb = 1024.0;
#endif
        out << "  CPU " << seconds(usage.ru_utime) + seconds(usage.ru_stime) << " s";
        if (usage.ru_maxrss > 0) {
            out << "  peak RSS " << static_cast<double>(usage.ru_maxrss) / units_per_mb << " MB";
        } else out << "  peak unavailable";
    };
    report(RUSAGE_SELF);
    out << " | Reaped workers and helpers";
    report(RUSAGE_CHILDREN);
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
    const bool complete = pass.end == "done" && pass.frames > 0 && !pass.restarted && pass.paused_seconds == 0;
    if (complete && pass.setup_seconds) out << *pass.setup_seconds << " s";
    else out << "unavailable";
    out << "  decoder output ";
    if (complete && pass.decoder_fps && options.range_start == 0 &&
        !options.leads.any() && options.n_subsample == 1 && options.ssim_step == 1 && !options.resample_test) {
        out << std::setprecision(2) << *pass.decoder_fps << " fps";
    } else out << "unavailable";
    out << "  steady scoring ";
    if (!complete || pass.whole_pass_fps || pass.fps <= 0 || !pass.setup_seconds) out << "unavailable";
    else out << std::setprecision(2) << pass.fps << " fps";
    out << "  decode " << (pass.decode ? pass.decode->describe() : "unknown");
    out << "  score " << (pass.gpu_keys.empty() ? "CPU" :
                          pass.gpu_keys.size() == pass.metric_keys.size() ? "GPU" : "CPU+GPU");
    if (!pass.adapter.model.empty()) {
        out << "  adapter " << pass.adapter.model;
        if (!pass.adapter.uuid.empty()) out << " (UUID " << pass.adapter.uuid << ")";
        else if (pass.adapter.duplicate_name) out << " (ambiguous adapter)";
    }
    return out.str();
}

inline void print_benchmark(const Comparisons& comparisons, Progress& progress) {
    const auto emit = [&](const std::string& text) {
        if (progress.jsonl()) progress.event({{"event", "benchmark"}, {"text", text}});
        else platform::write_text(platform::Stream::output, text + "\n");
    };
    emit(benchmark_resources());
    emit("Decoder output measures pairs as the pipeline consumes them. Startup ends at first progress. "
         "Scoring includes final drain.");
    const auto report = [&](const TestVideo& video) {
        if (video.from_cache) emit(video.label() + "  cached (no timing)");
        else if (!video.facts) emit(video.label() + "  timing unavailable");
        else {
            emit(video.label());
            std::vector<std::string> cached;
            for (const auto& [key, metric] : video.facts->metrics) {
                if (metric.status == metric_saved) cached.push_back(key);
            }
            if (!cached.empty()) emit("  " + metric_labels(cached) + "  cached (no timing)");
            if (video.facts->passes.empty() && cached.empty()) emit("  timing unavailable");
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

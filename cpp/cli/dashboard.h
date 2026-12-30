// Live comparison display. Store snapshots here and format only on terminal ticks.
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "vml/number_format.h"
#include "vml/platform/console.h"
#include "vml/time_format.h"
#include "vml/video_state.h"
#include "vml/video_view.h"
#include "vml/video_words.h"

namespace vml::cli {

struct Dashboard {
    struct Job {
        std::string name;
        VideoState state;
        bool source_only = false;
        double updated = 0.0;
    };
    std::map<std::size_t, Job> active;
    std::size_t total = 0;
    std::size_t completed = 0;
    std::size_t failed = 0;

    void finish(std::size_t index, std::string_view status) {
        active.erase(index);
        if (status == "done") ++completed;
        else ++failed;
    }

    // One spare column prevents autowrap. Count non-ASCII code points conservatively
    // as two cells, since filenames may contain full-width characters.
    static std::string fit(std::string line, int width) {
        int left = width;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const auto byte = static_cast<unsigned char>(line[i]);
            if ((byte & 0xc0) == 0x80) continue;
            if (byte < 32 || byte == 127) line[i] = ' ';
            left -= byte >= 128 ? 2 : 1;
            if (left < 0) {
                line.resize(i);
                break;
            }
        }
        return line;
    }

    static std::string bar(double percent, int width) {
        const int cells = std::clamp(width / 8, 5, 24);
        const int filled = static_cast<int>(std::clamp(percent, 0.0, 100.0) * cells / 100.0);
        return "[" + std::string(filled, '=') + std::string(cells - filled, ' ') + "] ";
    }

    static std::string route(const PassState& pass, bool source_only) {
        std::string text = "decode ";
        if (!pass.decoding) {
            text += "pending";
        } else {
            const auto& pair = *pass.decoding;
            text += pair.source.value_or("CPU");
            if (!source_only && pair.source != pair.distorted) text += "/" + pair.distorted.value_or("CPU");
        }
        bool cpu = false;
        bool gpu = false;
        for (const MetricState& metric : pass.metrics) {
            if (metric.phase != MetricPhase::running) continue;
            if (metric.place == Device::gpu) gpu = true;
            else cpu = true;
        }
        if (cpu || gpu) text += std::string("  score ") + (cpu && gpu ? "CPU+GPU" : gpu ? "GPU" : "CPU");
        return text;
    }

    static std::string pass_line(const PassState& pass, bool shared, int width, double since) {
        std::string text = "  #" + std::to_string(pass.began) + " ";
        if (pass.phase == PassPhase::black_bars) text += "Checking black bars";
        else if (pass.phase == PassPhase::starting) text += "Starting";
        else if (pass.phase == PassPhase::finishing) text += "Finishing";
        else {
            const bool known = pass.length && *pass.length > 0 && !pass.past_length && *pass.length >= pass.frames;
            if (known) {
                const double percent = 100.0 * static_cast<double>(pass.frames) / static_cast<double>(*pass.length);
                if (width >= 64) text += bar(percent, width);
                text += format_fixed(percent, 1) + "%";
            } else {
                text += with_thousands(pass.frames) + " frames";
            }
            if (pass.fps > 0) {
                text += "  " + format_fixed(pass.fps, 1) + (shared ? " shared fps" : " fps");
                if (known) {
                    const double left = static_cast<double>(*pass.length - pass.frames) / pass.fps;
                    text += "  ETA " + format_hms(std::max(0.0, left - since));
                }
            }
        }
        return text;
    }

    std::vector<std::string> lines(platform::TerminalSize size, double now, bool controls, bool paused) const {
        const int width = std::max(1, size.columns - 1);
        const auto height = static_cast<std::size_t>(std::max(1, size.rows - 1));
        std::vector<std::string> result;
        const auto add = [&](const std::string& text) { result.push_back(fit(text, width)); };
        const std::size_t used = active.size() + completed + failed;
        const auto queued = total > used ? total - used : 0;
        std::string header = paused ? "Paused  " : "";
        header += std::to_string(completed) + " done  " + std::to_string(active.size()) + " active  " +
                  std::to_string(queued) + " queued  " + std::to_string(failed) + " failed";
        if (controls) header += paused ? "  P/Space: resume" : "  P/Space: pause";
        add(header);
        std::size_t remaining = active.size();
        std::size_t passes = 0;
        for (const auto& entry : active) {
            for (const auto& pass : entry.second.state.passes) {
                if (pass.under_way()) ++passes;
            }
        }
        for (const auto& [index, job] : active) {
            if (result.size() >= height) break;
            if (result.size() + 1 == height && remaining > 1) {
                add("+ " + std::to_string(remaining) + " more active");
                break;
            }
            --remaining;
            // JobStarted can precede the first snapshot by a full tick. The regular
            // empty-pass view describes finalization, not this startup interval.
            if (job.state.passes.empty() && job.state.step == VideoStep::none && job.state.end == VideoEnd::none) {
                add(std::to_string(index + 1) + (paused ? ". Paused  " : ". Starting  ") + job.name);
                continue;
            }
            const double since = std::max(0.0, now - job.updated);
            const auto view = view_of(job.state, paused ? Hold::paused : Hold::none, since);
            const auto words = format_video_progress(view, job.source_only);
            std::string title = std::to_string(index + 1) + ". ";
            // A single pass already shows progress in frames. The job estimate
            // includes setup and can otherwise disagree with the bar below it.
            if (job.state.passes.size() == 1 && job.state.passes.front().under_way()) {
                add(title + job.name);
            } else {
                if (view.percent && width >= 46) title += bar(*view.percent, width);
                add(title + words.percent + " " + words.beside + "  " + job.name);
            }
            for (const auto& pass : job.state.passes) {
                if (!pass.under_way()) continue;
                if (result.size() + remaining >= height) break;
                --passes;
                const auto names = shown_names(asked_keys(job.state, pass), job.state.asked);
                const std::string stats = pass_line(pass, names.size() > 1, width, since);
                std::string details = route(pass, job.source_only);
                for (const auto& name : names) details += " " + name;
                const std::string combined = stats + "  " + details;
                if (result.size() + remaining + passes + 2 <= height && fit(combined, width) != combined) {
                    add(stats);
                    add("     " + details);
                } else {
                    add(combined);
                }
            }
        }
        return result;
    }
};

}  // namespace vml::cli

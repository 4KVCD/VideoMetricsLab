// Parallel video probing helper for `compare` (private to compare implementation).
#pragma once

#include <cstddef>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "arguments.h"
#include "common.h"
#include "compare_options.h"
#include "compare_parts.h"
#include "path_arguments.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/video_reader.h"

namespace vml::cli {

// Probes all reference and test videos in parallel via Session::videos so
// ffprobe/FFmpeg latencies overlap, while exposing results in CLI order so
// errors, messages, and exit codes remain deterministic.
class ComparisonReads {
public:
    ComparisonReads(VideoReader& reader, const Comparisons& comparisons, const CompareArguments& arguments,
                    const Settings& settings, const ToolPaths& tools)
        // With --list, each entry carries its own film-grain setting.
        : grain_(arguments.list ? std::nullopt : film_grain_choice(arguments, settings)) {
        std::vector<std::filesystem::path> paths;
        const auto add = [this, &paths](const std::filesystem::path& path) {
            videos_.push_back(paths.size());
            paths.push_back(path);
        };
        for (const std::unique_ptr<Comparison>& comparison : comparisons) {
            firsts_.push_back(videos_.size());
            add(comparison->reference);
            for (const std::filesystem::path& test : comparison->tests) {
                if (found_nothing(test)) {  // Unmatched glob; reported by ComparisonPlanner::plan().
                    videos_.push_back(std::nullopt);
                } else {
                    add(test);
                }
            }
        }
        ReadRules rules;
        rules.ffprobe = tools.ffprobe;
        rules.ffmpeg = tools.ffmpeg;
        // Sample bitrates in the same ffprobe wave since CLI waits for all probes before running.
        rules.rate_sample_now = true;
        rules.fps = arguments.fps;
        rules.size = arguments.size;
        rules.pix_fmt = arguments.pix_fmt;
        rules.timestamps_repeat = true;  // Re-checked when each video starts scoring.
        reads_ = reader.read(std::move(paths), std::move(rules));
    }
    // Cancel and join any in-flight probes if `compare` exits early.
    ~ComparisonReads() {
        if (!ready_) {
            reads_->cancel();
            reads_->wait();
        }
    }
    ComparisonReads(const ComparisonReads&) = delete;
    ComparisonReads& operator=(const ComparisonReads&) = delete;

    // Join the whole batch before planning any of its comparisons.
    void wait() {
        reads_->wait();
        ready_ = true;
    }

    CommandRead reference(std::size_t comparison) const { return take(comparison, 0); }
    CommandRead test(std::size_t comparison, std::size_t test) const { return take(comparison, test + 1); }

private:
    CommandRead take(std::size_t comparison, std::size_t offset) const {
        const auto index = videos_[firsts_[comparison] + offset];
        if (!index) return {};
        const VideoRead& read = reads_->result(*index);
        const auto which = [&] {
            const std::string name = platform::path_text(read.path.filename());
            return offset == 0 ? "The reference, " + name + "," : name;
        };
        if (read.failure) {
            try {
                std::rethrow_exception(read.failure);
            } catch (const RawYuvDetailsMissing&) {
                return {std::nullopt, which() +
                    " is a raw YUV file, which records no picture size, pixel format or frame rate: give "
                    "them with --size, --pix-fmt and --fps, such as --size 1920x1080 --pix-fmt yuv420p10le "
                    "--fps 24000/1001."};
            }  // Propagate all other exceptions (e.g. ProbeError).
        }
        if (read.info->frame_rate_unknown()) {
            return {std::nullopt, raw_stream_needs_fps(which(), *read.info)};
        }
        CommandRead taken{read.info, {}};
        if (!is_raw_yuv(read.path)) {  // Raw YUV has no film grain metadata.
            taken.info->with_film_grain = grain_;
        }
        return taken;
    }

    std::optional<bool> grain_;
    // Each reference followed by its tests. Unmatched globs have no probe.
    std::vector<std::optional<std::size_t>> videos_;
    std::vector<std::size_t> firsts_;  // Start index of each comparison in `videos_`.
    std::shared_ptr<VideoReads> reads_;
    bool ready_ = false;
};

}  // namespace vml::cli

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
#include "vml/compared_range.h"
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
        const auto add = [this, &paths](const std::filesystem::path& path, std::string which) {
            videos_.push_back({paths.size(), path, std::move(which)});
            paths.push_back(path);
        };
        for (const std::unique_ptr<Comparison>& comparison : comparisons) {
            firsts_.push_back(videos_.size());
            add(comparison->reference, "The reference, " + platform::path_text(comparison->reference.filename()) + ",");
            for (const std::filesystem::path& test : comparison->tests) {
                if (found_nothing(test)) {  // Unmatched glob; reported by ComparisonPlanner::plan().
                    videos_.push_back({std::nullopt, test, {}});
                } else {
                    add(test, platform::path_text(test.filename()));
                }
            }
        }
        ReadRules rules;
        rules.ffprobe = tools.ffprobe;
        rules.ffmpeg = tools.ffmpeg;
        // Sample bitrates in the same ffprobe wave since CLI waits for all probes before running.
        rules.rate_sample_now = true;
        rules.fps = arguments.fps;
        if (!arguments.list && !arguments.source_lead && !arguments.test_lead &&
            !arguments.source_lead_near && !arguments.test_lead_near && !arguments.align.value_or(false)) {
            const auto end = arguments.range_ms ? arguments.range_ms->second : arguments.duration_ms.value_or(0);
            if (arguments.frames) {
                rules.raw_end = arguments.frames->second;
            } else if (rules.fps && *rules.fps > 0 && *rules.fps <= 1000 && end > 0 && end <= 86400000) {
                // Only bound the packet scan when the scoring rate is known before opening.
                // Keep exact counts for unusual rates and durations outside the normal timecode range.
                rules.raw_end = compared_frames(time_range_of(0, end), *rules.fps).second.value_or(0);
            }
        }
        rules.size = arguments.size;
        rules.pix_fmt = arguments.pix_fmt;
        rules.timestamps_repeat = true;  // Re-checked when each video starts scoring.
        reads_ = reader.read(std::move(paths), std::move(rules));
    }
    // Cancel and join any in-flight probes if `compare` exits early.
    ~ComparisonReads() {
        reads_->cancel();
        reads_->wait();
    }
    ComparisonReads(const ComparisonReads&) = delete;
    ComparisonReads& operator=(const ComparisonReads&) = delete;

    // Returns probed reference or test video info (rethrows ProbeError on read failure).
    CommandRead reference(std::size_t comparison) { return take(firsts_[comparison]); }
    CommandRead test(std::size_t comparison, std::size_t test) { return take(firsts_[comparison] + 1 + test); }

private:
    struct Video {
        std::optional<std::size_t> read;  // Index into `reads_`, or std::nullopt for unmatched globs.
        std::filesystem::path path;
        std::string which;  // Label used in error messages.
    };

    CommandRead take(std::size_t index) {
        reads_->wait();
        const Video& video = videos_[index];
        CommandRead taken;
        if (!video.read) {
            return taken;
        }
        const VideoRead& read = reads_->result(*video.read);
        if (read.failure) {
            try {
                std::rethrow_exception(read.failure);
            } catch (const RawYuvDetailsMissing&) {
                taken.wrong = video.which +
                              " is a raw YUV file, which records no picture size, pixel format or frame rate: give "
                              "them with --size, --pix-fmt and --fps, such as --size 1920x1080 --pix-fmt yuv420p10le "
                              "--fps 24000/1001.";
                return taken;
            }  // Propagate all other exceptions (e.g. ProbeError).
        }
        if (read.info->frame_rate_unknown()) {
            taken.wrong = raw_stream_needs_fps(video.which, *read.info);
            return taken;
        }
        taken.info = read.info;
        if (!is_raw_yuv(video.path)) {  // Raw YUV has no film grain metadata.
            taken.info->with_film_grain = grain_;
        }
        return taken;
    }

    std::optional<bool> grain_;
    std::vector<Video> videos_;        // Flattened list: each comparison's reference followed by its tests.
    std::vector<std::size_t> firsts_;  // Start index of each comparison in `videos_`.
    std::shared_ptr<VideoReads> reads_;
};

}  // namespace vml::cli

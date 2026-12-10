// The videos the compare command reads before it plans its comparisons.
// Private to the compare command's files.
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

// Every comparison's reference and test videos, read ahead on the process's
// reader (Session::videos), by the window's rules, rather than one after
// another as each is reached: a read mostly waits for ffprobe and FFmpeg
// runs, 0.05 to 0.5 s each. They are taken in the command's order
// (plan_comparison, ComparisonPlanner::plan), so its messages, errors and
// exit codes are those of reading each as it is reached, once every read and
// rate sample has ended: planning copies the videos' details.
class ComparisonReads {
public:
    ComparisonReads(VideoReader& reader, const Comparisons& comparisons, const CompareArguments& arguments,
                    const Settings& settings, const ToolPaths& tools)
        // --list: each entry holds its own choice (and the list the reference's)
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
                if (found_nothing(test)) {  // (ComparisonPlanner::plan says what was found)
                    videos_.push_back({std::nullopt, test, {}});
                } else {
                    add(test, platform::path_text(test.filename()));
                }
            }
        }
        ReadRules rules;
        rules.ffprobe = tools.ffprobe;
        rules.ffmpeg = tools.ffmpeg;
        // The command waits for every video's facts before its run: a rate's sample read with the rest is one wave
        // of ffprobes, not two.
        rules.rate_sample_now = true;
        rules.fps = arguments.fps;
        rules.size = arguments.size;
        rules.pix_fmt = arguments.pix_fmt;
        rules.timestamps_repeat = true;  // asked again as each video's run starts: answered by then
        reads_ = reader.read(std::move(paths), std::move(rules));
    }
    // A command that ends early waits only for the reads under way, ended.
    ~ComparisonReads() {
        reads_->cancel();
        reads_->wait();
    }
    ComparisonReads(const ComparisonReads&) = delete;
    ComparisonReads& operator=(const ComparisonReads&) = delete;

    // Comparison `comparison`'s reference, and its test video `test`, as
    // the command reads them; ProbeError thrown where they could not be read.
    CommandRead reference(std::size_t comparison) { return take(firsts_[comparison]); }
    CommandRead test(std::size_t comparison, std::size_t test) { return take(firsts_[comparison] + 1 + test); }

private:
    struct Video {
        std::optional<std::size_t> read;  // its place among the reads; none for a test that finds nothing
        std::filesystem::path path;
        std::string which;  // how its errors name it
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
            }  // anything else is thrown on, as it was thrown
        }
        if (read.info->frame_rate_unknown()) {
            taken.wrong = raw_stream_needs_fps(video.which, *read.info);
            return taken;
        }
        taken.info = read.info;
        if (!is_raw_yuv(video.path)) {  // raw pictures have no film grain to score with or without
            taken.info->with_film_grain = grain_;  // as film_grain_choice says
        }
        return taken;
    }

    std::optional<bool> grain_;
    std::vector<Video> videos_;         // each comparison's reference, then its test videos
    std::vector<std::size_t> firsts_;   // where each comparison's videos start in videos_
    std::shared_ptr<VideoReads> reads_;
};

}  // namespace vml::cli

#include "vml/size_changes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <regex>
#include <string>

#include "vml/app_log.h"
#include "vml/ffmpeg_log.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.size_changes");

// Mid-stream format or resolution change recorded for a video.
struct Change {
    bool tested_at_its_own_size;  // When used as test video: scale to own size instead of size_change_target
    bool keeps_its_size;          // VideoInfo::keeps_its_size
};

// Videos known to change mid-stream, keyed by platform::file_key.
struct Noted {
    std::mutex mutex;
    std::map<std::string, Change, std::less<>> changes;
};

Noted& noted() {
    static Noted videos;
    return videos;
}

// Records how `video` changes mid-stream for this process, keyed by file_key so
// a re-encoded file at the same path isn't misidentified. The first observation
// wins because subsequent runs already have the workaround applied.
void note_change(const std::filesystem::path& video, Change change) {
    std::string key = platform::file_key(video);
    Noted& videos = noted();
    const std::lock_guard lock(videos.mutex);
    videos.changes.try_emplace(std::move(key), change);
}

// Returns the recorded mid-stream change for `video`, if any.
std::optional<Change> noted_change(const std::filesystem::path& video) {
    const std::string key = platform::file_key(video);
    Noted& videos = noted();
    const std::lock_guard lock(videos.mutex);
    const auto found = videos.changes.find(key);
    return found != videos.changes.end() ? std::optional(found->second) : std::nullopt;
}

constexpr std::string_view rebuild_words = "Reconfiguring filter graph";

}  // namespace

bool filters_rebuilt(std::string_view ffmpeg_line) {
    return ffmpeg_line.find(rebuild_words) != std::string_view::npos;
}

std::optional<std::pair<int, int>> rebuilt_size(std::string_view ffmpeg_output) {
    // Example: "... changed to yuv420p(tv, smpte170m), 640x360, unspecified alpha"
    const std::size_t at = ffmpeg_output.find(rebuild_words);
    if (at == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string line(ffmpeg_output.substr(at, ffmpeg_output.find('\n', at) - at));
    static const std::regex size_words(R"(, (\d{1,6})x(\d{1,6})(,|\s|$))");
    std::smatch found;
    if (!std::regex_search(line, found, size_words)) {
        return line.find("because hwaccel changed") != std::string::npos ? std::optional(same_size) : std::nullopt;
    }
    return std::pair(std::stoi(found[1].str()), std::stoi(found[2].str()));
}

void FilterRebuild::note(std::string_view ffmpeg_line) {
    if (rebuilt_ || !filters_rebuilt(ffmpeg_line)) {
        return;
    }
    if (const auto size = rebuilt_size(ffmpeg_line)) {
        width_ = size->first;
        height_ = size->second;
        size_known_ = true;
    }
    rebuilt_ = true;  // Publish last so readers observing rebuilt_ also see the size.
}

std::optional<std::pair<int, int>> FilterRebuild::size() const {
    return rebuilt_ && size_known_ ? std::optional(std::pair<int, int>(width_, height_)) : std::nullopt;
}

std::function<void(std::string_view)> rebuild_watcher(std::shared_ptr<FilterRebuild> rebuild) {
    return [rebuild = std::move(rebuild)](std::string_view line) { rebuild->note(line); };
}

std::string error_lines_of(std::string_view error_output) {
    // FFmpeg log levels, appearing after the context prefix ("[in#0 @ 0x...] [error] ...").
    // The earliest level tag on a line determines its severity.
    static constexpr std::array<std::string_view, 9> levels{"[quiet] ", "[panic] ",   "[fatal] ",
                                                            "[error] ", "[warning] ", "[info] ",
                                                            "[verbose] ", "[debug] ", "[trace] "};
    static constexpr std::size_t shown = 4;  // Matches "-loglevel error" (quiet through error).
    std::string kept;
    // Lines without a level tag inherit the previous line's severity (e.g., multiline
    // metadata dumps), or are kept if they appear before any tagged line.
    bool keeping = true;
    while (!error_output.empty()) {
        const std::size_t end = error_output.find('\n');
        const std::string_view line = error_output.substr(0, end == std::string_view::npos ? end : end + 1);
        error_output.remove_prefix(line.size());
        std::size_t at = std::string_view::npos;
        std::size_t level = 0;
        for (std::size_t index = 0; index < levels.size(); ++index) {
            if (const std::size_t found = line.find(levels[index]); found < at) {
                at = found;
                level = index;
            }
        }
        if (at == std::string_view::npos) {
            if (keeping) {
                kept += line;
            }
            continue;
        }
        keeping = level < shown;
        if (keeping) {
            kept.append(line.substr(0, at)).append(line.substr(at + levels[level].size()));
        }
    }
    // Strip run-varying details (pointers, paths) to match failure output.
    return repeatable_ffmpeg_text(kept);
}

std::pair<int, int> size_change_target(const VideoInfo& test, const VideoInfo& source) {
    const int width = source.frame_size().first;
    if (test.width <= 0 || test.height <= 0) {
        return {width, source.frame_size().second};
    }
    const double height = static_cast<double>(width) * test.height / test.width;
    return {width, std::max(2, 2 * static_cast<int>(std::lround(height / 2)))};
}

void mark_size_changes(VideoInfo& source, VideoInfo& test) {
    if (!source.scaled_to) {
        const std::optional<Change> noted = noted_change(source.path);
        if (source.coded_at_another_size || noted) {
            source.scaled_to = std::pair(source.width, source.height);
            source.keeps_its_size = noted && noted->keeps_its_size;
        }
    }
    if (!test.scaled_to && test.coded_at_another_size) {
        test.scaled_to = size_change_target(test, source);
    }
    if (!test.scaled_to) {
        if (const std::optional<Change> noted = noted_change(test.path)) {
            test.scaled_to =
                noted->tested_at_its_own_size ? std::pair(test.width, test.height) : size_change_target(test, source);
            test.keeps_its_size = noted->keeps_its_size;
        }
    }
}

std::string what_changes(const VideoInfo& scaled) {
    if (scaled.keeps_its_size) {
        return "its format changes partway through, such as its bit depth or color tags";
    }
    return scaled.coded_at_another_size ? "its pictures are not of the size its header says"
                                        : "its picture size changes partway through";
}

SizeChangeMarks::SizeChangeMarks(VideoInfo& source, VideoInfo& test) : source_(source), test_(test) {
    mark_size_changes(source_, test_);
}

std::optional<std::string> SizeChangeMarks::after(const VideoSizeChanged& changed, const std::string& scale_algorithm) {
    if (const std::optional<std::filesystem::path>& video = changed.video()) {
        // When comparing a video against itself, both FFmpeg processes share the same path;
        // attribute the rebuild to whichever side has not been marked yet.
        const bool the_test = *video == test_.path && (!test_.scaled_to || *video != source_.path);
        VideoInfo* rebuilt = the_test ? &test_ : *video == source_.path ? &source_ : nullptr;
        if (rebuilt != nullptr) {
            if (rebuilt->scaled_to) {
                return std::nullopt;  // Already marked, yet FFmpeg still rebuilt the filter graph.
            }
            if (rebuilt == &test_) {
                test_guessed_ = false;
            }
            return mark(*rebuilt, changed.new_size(), scale_algorithm);
        }
    }
    if (!test_.scaled_to) {
        test_guessed_ = !source_.scaled_to;  // If source is already marked, only test can have rebuilt.
        return mark(test_, changed.new_size(), scale_algorithm);
    }
    if (!source_.scaled_to) {
        // Test is already marked, so the source must be the one that changed.
        std::string found = mark(source_, changed.new_size(), scale_algorithm);
        if (test_guessed_) {
            test_.scaled_to.reset();  // Clear the earlier guess; test will be marked if it still rebuilds.
            test_.keeps_its_size = false;
            test_guessed_ = false;
            logger.info(platform::path_text(test_.path.filename()) + ": scored at its own size again; it is " +
                        platform::path_text(source_.path.filename()) + " that changes");
        }
        return found;
    }
    return std::nullopt;
}

void SizeChangeMarks::finished() const {
    if (source_.scaled_to) {
        // If this source is later used as a test video, scale it to its reference.
        note_change(source_.path, {.tested_at_its_own_size = false, .keeps_its_size = source_.keeps_its_size});
    }
    if (test_.scaled_to) {
        note_change(test_.path,
                    {.tested_at_its_own_size = test_.keeps_its_size, .keeps_its_size = test_.keeps_its_size});
    }
}

std::string SizeChangeMarks::mark(VideoInfo& video, std::optional<std::pair<int, int>> new_size,
                                  const std::string& scale_algorithm) {
    const std::pair own_size(video.width, video.height);
    video.keeps_its_size = new_size == own_size || new_size == same_size;
    video.scaled_to = &video == &test_ && !video.keeps_its_size ? size_change_target(test_, source_) : own_size;
    const std::string scored_at = "every frame is scored at " + std::to_string(video.scaled_to->first) + "x" +
                                  std::to_string(video.scaled_to->second);
    const std::string found =
        video.keeps_its_size
            ? "its format changes partway through, not its picture size; " + scored_at
            : "its picture size changes partway through; " + scored_at + ", scaled with " + scale_algorithm;
    logger.info(platform::path_text(video.path.filename()) + ": " + found);
    return video.keeps_its_size ? "a video's format changes partway"
                                : "a video's picture size changes partway";
}

}  // namespace vml

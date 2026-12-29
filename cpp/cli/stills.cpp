#include "stills.h"

#include <exception>
#include <set>
#include <stdexcept>
#include <system_error>

#include "vml/platform/system.h"
#include "vml/stills.h"

namespace vml::cli {

const std::string& StillsFfmpeg::path() {
    if (!tool_) {
        tool_ = check_tool("ffmpeg", *settings_);
    }
    if (!tool_->runnable) {
        throw std::runtime_error("FFmpeg is needed for the stills: " + tool_->error);
    }
    return tool_->path;
}

bool write_stills(std::vector<TestVideo>& videos, StillsFfmpeg& stills_ffmpeg, const std::string& from,
                  std::size_t count, const SegmentRules& rules, const std::filesystem::path& folder,
                  const Reporter& reporter) {
    bool all = true;
    auto reserved = reporter.reserved_for(folder);
    std::error_code no_folder;  // If folder creation fails, the first still write reports the error.
    std::filesystem::create_directories(folder, no_folder);
    for (TestVideo& video : videos) {
        if (!video.result) {
            continue;
        }
        video.stills.clear();
        const auto frames = still_frames(*video.result, from, count, rules, video.evaluated_segments());
        if (frames.empty()) {
            continue;
        }
        try {
            write_video_stills(*video.result, video.file_stem(), stills_ffmpeg.path(), frames, folder, reserved,
                               video.stills);
            const std::size_t made = video.stills.size();
            reporter.message("Wrote " + std::to_string(made) + (made == 1 ? " still of " : " stills of ") +
                             video.name() + " to " + platform::path_text(folder));
        } catch (const std::exception& error) {
            reporter.failed(video.name() + ": its stills could not all be made: " + error.what());
            all = false;
        }
    }
    return all;
}

}  // namespace vml::cli

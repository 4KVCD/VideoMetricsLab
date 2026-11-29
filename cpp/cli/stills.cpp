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
                  const std::function<void(const std::string&)>& message,
                  const std::function<void(const std::string&)>& failed) {
    bool all = true;
    std::set<std::filesystem::path> reserved;
    std::error_code no_folder;  // a folder that cannot be made fails at the first write
    std::filesystem::create_directories(folder, no_folder);
    for (TestVideo& video : videos) {
        if (!video.result) {
            continue;
        }
        video.stills.clear();
        const std::vector<StillFrame> frames = still_frames(*video.result, from, count, rules);
        if (frames.empty()) {
            continue;
        }
        try {
            write_video_stills(*video.result, video.file_stem(), stills_ffmpeg.path(), frames, folder, reserved,
                               video.stills);
            const std::size_t made = video.stills.size();
            message("Wrote " + std::to_string(made) + (made == 1 ? " still of " : " stills of ") + video.name() +
                    " to " + platform::path_text(folder));
        } catch (const std::exception& error) {
            failed(video.name() + ": its stills could not all be made: " + error.what());
            all = false;
        }
    }
    return all;
}

}  // namespace vml::cli

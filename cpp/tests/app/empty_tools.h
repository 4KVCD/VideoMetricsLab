// FFmpeg programs that cannot run, for the tests of what the app does about them.
#pragma once

#include <filesystem>
#include <fstream>
#include <system_error>

#include "vml/ffmpeg_tools.h"
#include "vml/platform/system.h"
#include "vml/settings.h"

namespace vml::app {

// A folder holding FFmpeg's two programs as empty files, in the tests' own
// home: found there (any file is taken), they fail to start at once, so a
// check of them takes milliseconds and starts no FFmpeg.
inline std::filesystem::path empty_tools(const char* name) {
    const std::filesystem::path folder = app_data_folder() / "empty_tools" / name;
    std::filesystem::create_directories(folder);
    for (const char* tool : {"ffmpeg", "ffprobe"}) {
        std::ofstream(folder / platform::path_from_text(platform::executable_name(tool))).close();
    }
    return folder;
}

// Whether the tools in use are those in `folder`.
inline bool uses_tools_in(const ToolsStatus& tools, const std::filesystem::path& folder) {
    std::error_code error;
    return std::filesystem::equivalent(platform::path_from_text(tools.ffmpeg.path).parent_path(), folder, error);
}

}  // namespace vml::app

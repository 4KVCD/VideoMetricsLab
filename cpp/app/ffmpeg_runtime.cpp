#include "ffmpeg_runtime.h"

#include <exception>
#include <filesystem>
#include <vector>

#include "ffmpeg_api.h"
#include "vml/decoder_files.h"
#include "vml/resources.h"

#ifdef _WIN32
#include "vml/platform/library.h"
#endif

namespace vml::app {
namespace {

std::optional<std::string> load_bundled_ffmpeg([[maybe_unused]] const std::filesystem::path& folder) {
#ifdef _WIN32
    static std::vector<platform::DynamicLibrary> loaded;
    // Load in dependency order so each DLL resolves its imports from already-loaded DLLs.
    try {
        for (const char* name : decoder_files::playback) {
            loaded.emplace_back(folder / name);
        }
    } catch (const std::exception& error) {
        loaded.clear();
        return std::string("FFmpeg's libraries are not bundled (") + error.what() + ")";
    }
#elif defined(__APPLE__)
    // Weakly linked via @rpath (cpp/app/CMakeLists.txt); symbols are null if missing.
    for (const char* name : decoder_files::playback) {
        std::error_code ignored;
        if (!std::filesystem::is_regular_file(folder / name, ignored)) {
            return std::string("FFmpeg's libraries are not bundled (") + name + " is missing)";
        }
    }
    if (&avutil_version == nullptr || &avcodec_version == nullptr || &avformat_version == nullptr ||
        &swscale_version == nullptr || &swresample_version == nullptr || &swr_alloc == nullptr) {
        return "FFmpeg's libraries did not load as the app started";
    }
#endif
    return std::nullopt;
}

std::optional<std::string> load_checked_ffmpeg() {
    if (std::optional<std::string> problem = load_bundled_ffmpeg(ffmpeg_library_folder())) {
        return problem;
    }
    if (avutil_version() >> 16 != LIBAVUTIL_VERSION_MAJOR || avcodec_version() >> 16 != LIBAVCODEC_VERSION_MAJOR ||
        avformat_version() >> 16 != LIBAVFORMAT_VERSION_MAJOR || swscale_version() >> 16 != LIBSWSCALE_VERSION_MAJOR ||
        swresample_version() >> 16 != LIBSWRESAMPLE_VERSION_MAJOR) {
        return "FFmpeg's libraries are not the version this app was built for";
    }
    // Silence FFmpeg console logs; decoder fallbacks are reported in the UI status line.
    av_log_set_level(AV_LOG_QUIET);
    return std::nullopt;
}

}  // namespace

std::optional<std::string> load_ffmpeg_libraries() {
    static const std::optional<std::string> problem = load_checked_ffmpeg();  // tried once, whichever thread is first
    return problem;
}

}  // namespace vml::app

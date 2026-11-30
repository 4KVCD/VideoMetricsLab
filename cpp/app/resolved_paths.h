#pragma once

// A video's path resolved for its key (Metric Graphs' and Bitrate Viewer's
// video colours, Bitrate Viewer's list): made full, its links followed, as
// std::filesystem::weakly_canonical does. That asks the disk about each
// part of the path, and a network share that a run is reading can take
// 100-300 ms to answer: the keys are asked for on the window's thread, as
// each metric's scores arrive and for every row a colour or a bitrate
// reaches, so each is resolved once and then given from what was found.

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>

namespace vml::app {

class ResolvedPaths {
public:
    using Resolve = std::function<std::filesystem::path(const std::filesystem::path&)>;

    // How many paths are kept; past it, the ones kept are forgotten.
    static constexpr std::size_t most_kept = 1024;

    explicit ResolvedPaths(Resolve resolve = resolve_on_disk);

    // `path` resolved: on the disk the first time, then as found then. Any
    // thread.
    std::filesystem::path resolved(const std::filesystem::path& path);

    // weakly_canonical of the full path; the full path where that fails.
    static std::filesystem::path resolve_on_disk(const std::filesystem::path& path);

private:
    Resolve resolve_;
    std::mutex mutex_;
    std::map<std::filesystem::path, std::filesystem::path> kept_;
};

// The app's: `path` resolved, once per path for the app's run.
std::filesystem::path resolved_path(const std::filesystem::path& path);

}  // namespace vml::app

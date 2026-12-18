#pragma once

// Thread-safe cache of canonicalized video paths used as lookup keys (for video colors
// and Bitrate Viewer entries). Canonicalization hits the filesystem for each path component
// and can stall 100-300 ms on active network shares, so each path is resolved once.

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>

namespace vml::app {

class ResolvedPaths {
public:
    using Resolve = std::function<std::filesystem::path(const std::filesystem::path&)>;

    // Maximum cached entries before the map is cleared.
    static constexpr std::size_t most_kept = 1024;

    explicit ResolvedPaths(Resolve resolve = resolve_on_disk);

    // Returns the canonicalized path, caching the result on first lookup. Thread-safe.
    std::filesystem::path resolved(const std::filesystem::path& path);

    // Returns weakly_canonical(absolute(path)), falling back to absolute(path) or `path` on error.
    static std::filesystem::path resolve_on_disk(const std::filesystem::path& path);

private:
    Resolve resolve_;
    std::mutex mutex_;
    std::map<std::filesystem::path, std::filesystem::path> kept_;
};

// Process-wide cached path canonicalization.
std::filesystem::path resolved_path(const std::filesystem::path& path);

}  // namespace vml::app

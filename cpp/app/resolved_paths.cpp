#include "resolved_paths.h"

#include <system_error>
#include <utility>

namespace vml::app {

ResolvedPaths::ResolvedPaths(Resolve resolve) : resolve_(std::move(resolve)) {}

std::filesystem::path ResolvedPaths::resolved(const std::filesystem::path& path) {
    {
        const std::lock_guard lock(mutex_);
        if (const auto kept = kept_.find(path); kept != kept_.end()) {
            return kept->second;
        }
    }
    // Resolved unlocked: another thread's path is not held up by this one's
    // disk. Two threads may resolve the same path at once; both find the same.
    std::filesystem::path found = resolve_(path);
    const std::lock_guard lock(mutex_);
    if (kept_.size() >= most_kept) {
        kept_.clear();
    }
    kept_.emplace(path, found);
    return found;
}

std::filesystem::path ResolvedPaths::resolve_on_disk(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path full = std::filesystem::absolute(path, error);
    if (error) {
        return path;
    }
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(full, error);
    return error ? full : resolved;
}

std::filesystem::path resolved_path(const std::filesystem::path& path) {
    static ResolvedPaths paths;
    return paths.resolved(path);
}

}  // namespace vml::app

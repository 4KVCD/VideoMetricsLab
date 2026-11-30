#include "file_checks.h"

#include <system_error>
#include <utility>

#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Files remembered at most (more are forgotten all at once).
constexpr std::size_t most_known = 256;

}  // namespace

FileChecks::FileChecks(Reread reread, Read read, Clock clock)
    : reread_(std::move(reread)), read_(std::move(read)), clock_(clock ? std::move(clock) : Clock(seconds_now)) {}

FileChecks::Facts FileChecks::facts(const std::filesystem::path& path) {
    if (const auto found = known_.find(path); found != known_.end()) {
        Known& known = found->second;
        if (!known.rereading && clock_() - known.read_at >= refresh_seconds) {
            known.rereading = true;
            reread_(path);
        }
        return known.facts;
    }
    Facts facts = read_(path);
    remember(path, facts);
    return facts;
}

void FileChecks::look_again(const std::filesystem::path& path) {
    if (known_.contains(path) || !looking_.insert(path).second) {
        return;
    }
    reread_(path);
}

void FileChecks::read_done(const std::filesystem::path& path, const std::optional<Facts>& facts) {
    looking_.erase(path);
    if (!facts) {
        if (const auto found = known_.find(path); found != known_.end()) {
            found->second.rereading = false;  // read again at the next ask
        }
        return;
    }
    remember(path, *facts);
}

void FileChecks::remember(const std::filesystem::path& path, const Facts& facts) {
    if (!facts.found) {
        known_.erase(path);
        return;
    }
    if (known_.size() >= most_known && !known_.contains(path)) {
        known_.clear();
    }
    known_[path] = Known{facts, clock_(), false};
}

FileChecks::Facts FileChecks::read_from_disk(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return {false, platform::path_text(path)};
    }
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, error);
    const std::uintmax_t size = std::filesystem::file_size(resolved, error);
    const std::optional<long long> modified = platform::modified_ns(resolved);
    if (error || !modified) {
        return {true, platform::path_text(path)};
    }
    return {true, platform::path_text(resolved) + "|" + std::to_string(size) + "|" + std::to_string(*modified)};
}

}  // namespace vml::app

#pragma once

// Cached file-existence and identity lookup for Video Compare. Avoids blocking the GUI thread on
// slow network shares during playback: serves cached facts and refreshes entries older than
// `refresh_seconds` asynchronously via `reread`.

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>

namespace vml::app {

class FileChecks {
public:
    struct Facts {
        bool found = false;
        // Canonical path + size + mtime (platform::file_key), or raw path if missing.
        // Used as the cache key for black-bar detection so overwritten files are re-detected.
        std::string identity;
        bool operator==(const Facts&) const = default;
    };

    static constexpr double refresh_seconds = 2.0;

    using Read = std::function<Facts(const std::filesystem::path&)>;
    // Schedules an off-thread read and delivers the result (or std::nullopt if cancelled) to read_done().
    using Reread = std::function<void(const std::filesystem::path&)>;
    using Clock = std::function<double()>;

    explicit FileChecks(Reread reread, Read read = read_from_disk, Clock clock = {});

    // Returns cached facts (triggering async refresh if stale) or reads synchronously on first miss.
    // GUI-thread only.
    Facts facts(const std::filesystem::path& path);

    // Completes an async reread (GUI-thread only). Missing files are evicted from the cache.
    void read_done(const std::filesystem::path& path, const std::optional<Facts>& facts);

    bool known_found(const std::filesystem::path& path) const { return known_.contains(path); }
    // Triggers an async check for an unknown/missing file so restored files are discovered off-thread.
    void look_again(const std::filesystem::path& path);

    static Facts read_from_disk(const std::filesystem::path& path);

private:
    struct Known {
        Facts facts;
        double read_at = 0;
        bool rereading = false;
    };
    void remember(const std::filesystem::path& path, const Facts& facts);

    Reread reread_;
    Read read_;
    Clock clock_;
    std::map<std::filesystem::path, Known> known_;
    std::set<std::filesystem::path> looking_;  // look_again's, until read_done
};

}  // namespace vml::app

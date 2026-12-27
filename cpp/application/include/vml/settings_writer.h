// Asynchronous settings persistence off the UI thread. Merges only changed keys
// into `settings.json` (Settings::save_changes) and coalesces overlapping saves
// into a single write of the latest snapshot (disk contention can block up to 4 s).
#pragma once

#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "vml/settings.h"
#include "vml/write_queue.h"

namespace vml {

class SettingsWriter {
public:
    // Human-readable error message on save failure, or std::nullopt on success.
    using Failure = std::optional<std::string>;
    using Keys = std::set<std::string>;
    // Callback persisting diffs from `before` to `now` plus any `imported` keys.
    using Write = std::function<Failure(const Settings& before, const Settings& now, const Keys& imported)>;

    // `read`: initial settings loaded from disk. `write`: persistence callback
    // (defaults to save_to_profile; overridable in tests).
    explicit SettingsWriter(Settings read, Write write = save_to_profile, WriteQueue::Launch launch = nullptr);

    // Queues a save of changes since the last successful write plus `imported`
    // keys. Thread-safe. Failed writes are logged and retried on the next save
    // (excluding `imported` overrides).
    void save(Settings now, const Keys& imported = {});

    // Invokes `then` with the latest Failure once all pending writes finish
    // (runs immediately on the caller's thread if idle, otherwise on the writer thread).
    void when_saved(std::function<void(const Failure&)> then);

    // Blocks up to `limit` until all pending writes and callbacks complete.
    bool wait_until_saved(std::chrono::milliseconds limit) { return writes_.wait_until_idle(limit); }

    // Returns the last save error (call wait_until_saved() first).
    Failure failure();
    // Returns keys that failed to persist on the last write (empty if saved).
    Keys unsaved();

private:
    static Failure save_to_profile(const Settings& before, const Settings& now, const Keys& imported);
    void write_latest();

    const Write write_;
    Settings written_;  // Last persisted snapshot (updated only on the writer thread under mutex_).
    std::mutex mutex_;  // Guards the fields below.
    std::optional<Settings> latest_;  // Coalesced pending snapshot.
    Keys imported_;                   // Keys explicitly imported with `latest_`.
    bool writing_ = false;  // A worker is queued or draining the latest snapshots.
    Failure failure_;
    std::optional<Settings> failed_;  // Snapshot from the most recent failed write.
    std::vector<std::function<void(const Failure&)>> waiting_;
    WriteQueue writes_;  // Declared last so it drains before member destruction.
};

}  // namespace vml

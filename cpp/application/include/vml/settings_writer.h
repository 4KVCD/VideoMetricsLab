// The window's saves of its settings, written off its thread: a save reads
// settings.json, puts in what changed (Settings::save_changes) and waits for
// the disk, a few milliseconds, and up to 4 s where another program holds the
// file. Saves asked for while one is written become one, of the settings as
// they were last given.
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
    // Why the settings could not be saved, for the user; none: saved.
    using Failure = std::optional<std::string>;
    using Keys = std::set<std::string>;
    // Writes `now`'s changes since `before`, and the settings `imported`.
    using Write = std::function<Failure(const Settings& before, const Settings& now, const Keys& imported)>;

    // `read`: the settings as they were read from the file. `write`:
    // save_changes to Settings::file(); the tests give their own.
    explicit SettingsWriter(Settings read, Write write = save_to_profile);

    // Has `now` saved: what changed since the last save that was written, and
    // the settings `imported`, changed or not (Settings::save_changes). One
    // that fails is made up for by the next, but for what it imported, and
    // is in the log. Any thread.
    void save(Settings now, const Keys& imported = {});

    // Calls `then` once nothing is left to write, with the last save's
    // failure: on the writer's thread, or at once on this one where nothing
    // is being written.
    void when_saved(std::function<void(const Failure&)> then);

    // Waits until nothing is left to write and every `then` has been called,
    // for at most `limit`; whether so.
    bool wait_until_saved(std::chrono::milliseconds limit) { return writes_.wait_until_idle(limit); }

    // The last save's failure (wait_until_saved first).
    Failure failure();
    // The settings the file does not have as the last save failed: none where it was written.
    Keys unsaved();

private:
    static Failure save_to_profile(const Settings& before, const Settings& now, const Keys& imported);
    void write_latest();

    const Write write_;
    Settings written_;  // the last save that was written: changed on the writer's thread alone, under mutex_
    std::mutex mutex_;  // of what follows
    std::optional<Settings> latest_;  // given, its write not yet begun
    Keys imported_;                   // with it
    bool writing_ = false;
    Failure failure_;
    std::optional<Settings> failed_;  // what the last save failed to write
    std::vector<std::function<void(const Failure&)>> waiting_;
    WriteQueue writes_;  // last: its writes use the rest
};

}  // namespace vml

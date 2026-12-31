#include "vml/settings_writer.h"

#include <exception>
#include <utility>

#include "vml/app_log.h"
#include "vml/settings_keys.h"

namespace vml {

SettingsWriter::SettingsWriter(Settings read, Write write, WriteQueue::Launch launch)
    : write_(std::move(write)), written_(std::move(read)), writes_(launch) {}

SettingsWriter::Failure SettingsWriter::save_to_profile(const Settings& before, const Settings& now,
                                                        const Keys& imported) {
    return now.save_changes(before, Settings::file(), imported);
}

// Starting the writer and saving the file must report failures through the same
// channel, including to callers that wait for an import before restarting.
static SettingsWriter::Failure try_save(auto action) {
    try {
        return action();
    } catch (const std::exception& error) {
        return std::string("Could not save settings: ") + error.what();
    } catch (...) {
        return "Could not save settings: an unknown error";
    }
}

void SettingsWriter::save(Settings now, const Keys& imported) {
    std::unique_lock lock(mutex_);
    Keys pending = imported;
    pending.insert(imported_.begin(), imported_.end());
    latest_ = std::move(now);
    imported_.swap(pending);
    if (writing_) return;  // The active worker takes the newest snapshot before going idle.

    // The worker takes the same lock, so it observes the queued state when we unlock.
    const auto failure = try_save([this]() -> Failure {
        writes_.submit([this] { write_latest(); });
        return {};
    });
    if (!failure) {
        writing_ = true;
        return;
    }
    failure_ = failure;
    failed_ = std::exchange(latest_, {});
    imported_.clear();
    lock.unlock();
    app_log::write(app_log::Level::warning, "vml.settings", *failure);
}

void SettingsWriter::when_saved(std::function<void(const Failure&)> then) {
    Failure failure;
    {
        const std::lock_guard lock(mutex_);
        if (writing_) {
            waiting_.push_back(std::move(then));
            return;
        }
        failure = failure_;
    }
    then(failure);
}

SettingsWriter::Failure SettingsWriter::failure() {
    const std::lock_guard lock(mutex_);
    return failure_;
}

SettingsWriter::Keys SettingsWriter::unsaved() {
    const std::lock_guard lock(mutex_);
    return failed_ ? changed_settings(written_, *failed_) : Keys();
}

void SettingsWriter::write_latest() {
    std::unique_lock lock(mutex_);
    Failure failure;
    while (latest_) {
        Settings now = std::move(*latest_);
        latest_.reset();
        Keys imported = std::exchange(imported_, {});
        lock.unlock();

        failure = try_save([&] { return write_(written_, now, imported); });
        if (failure) app_log::write(app_log::Level::warning, "vml.settings", *failure);

        lock.lock();
        failure_ = failure;
        if (failure) {
            failed_ = std::move(now);
        } else {
            written_ = std::move(now);
            failed_.reset();
        }
    }
    writing_ = false;
    auto told = std::exchange(waiting_, {});
    lock.unlock();
    for (const auto& then : told) then(failure);
}

}  // namespace vml

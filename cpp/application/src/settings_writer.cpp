#include "vml/settings_writer.h"

#include <exception>
#include <utility>

#include "vml/app_log.h"

namespace vml {

SettingsWriter::SettingsWriter(Settings read, Write write, WriteQueue::Launch launch)
    : write_(std::move(write)), written_(std::move(read)), writes_(launch) {}

SettingsWriter::Failure SettingsWriter::save_to_profile(const Settings& before, const Settings& now,
                                                        const Keys& imported) {
    return now.save_changes(before, Settings::file(), imported);
}

void SettingsWriter::save(Settings now, const Keys& imported) {
    const std::lock_guard lock(mutex_);
    const bool queued = latest_.has_value();
    if (!queued) {
        // The worker must take mutex_ before consuming the new snapshot.
        // Prepare the potentially throwing copies before publishing any work.
        Keys pending = imported;
        latest_ = std::move(now);
        try {
            writes_.submit([this] { write_latest(); });
        } catch (...) {
            latest_.reset();
            throw;
        }
        imported_.swap(pending);
    } else {
        Keys pending = imported_;
        pending.insert(imported.begin(), imported.end());
        latest_ = std::move(now);
        imported_.swap(pending);
    }
}

void SettingsWriter::when_saved(std::function<void(const Failure&)> then) {
    Failure failure;
    {
        const std::lock_guard lock(mutex_);
        if (latest_ || writing_) {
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
    Settings now;
    Keys imported;
    {
        const std::lock_guard lock(mutex_);
        now = std::move(*latest_);
        latest_.reset();
        imported = std::exchange(imported_, {});
        writing_ = true;
    }
    Failure failure;
    try {
        failure = write_(written_, now, imported);
    } catch (const std::exception& error) {
        failure = std::string("Could not save settings: ") + error.what();
    } catch (...) {
        // WriteQueue cannot update this writer's state or release its waiters.
        failure = "Could not save settings: an unknown error";
    }
    if (failure) {
        app_log::write(app_log::Level::warning, "vml.settings", *failure);
    }
    std::vector<std::function<void(const Failure&)>> told;
    {
        const std::lock_guard lock(mutex_);
        writing_ = false;
        failure_ = failure;
        if (failure) {
            failed_ = std::move(now);
        } else {
            written_ = std::move(now);
            failed_.reset();
        }
        if (!latest_) {  // Keep waiters queued if a newer save arrived while writing.
            told.swap(waiting_);
        }
    }
    for (const auto& then : told) {
        then(failure);
    }
}

}  // namespace vml

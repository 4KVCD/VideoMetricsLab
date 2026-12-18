#include "remembered_videos.h"

#include <QFileInfo>

#include <algorithm>
#include <thread>
#include <utility>

#include "i18n.h"
#include "rows_model.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

// Use app::tr (from i18n.h) rather than bare QObject::tr(), which falls back to English.
namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");

}  // namespace

RememberedVideos::RememberedVideos(Window window) : window_(std::move(window)) {
    save_timer_.setSingleShot(true);
    save_timer_.setInterval(0);
    connect(&save_timer_, &QTimer::timeout, this, [this] { save(); });
}

void RememberedVideos::store() {
    // Record real test video files in table order. Skip synthetic companion rows
    // (resolution tests, film-grain twins, extra CVVDP displays, or opposite-direction
    // scale companions), which have virtual paths rather than standalone files.
    Settings& settings = window_.settings;
    if (!settings.remember_videos) {
        return;
    }
    // Keep the chosen reference path even if it is still being probed.
    settings.remembered_reference = window_.reference_text();
    settings.remembered_tests.clear();
    for (const std::shared_ptr<RowData>& row : window_.rows) {
        const std::string path = platform::path_text(row->path);
        if (!row->media_path && !row->scale_direction_pinned &&
            std::find(settings.remembered_tests.begin(), settings.remembered_tests.end(), path) ==
                settings.remembered_tests.end()) {
            settings.remembered_tests.push_back(path);
        }
    }
}

void RememberedVideos::changed() { save_timer_.start(); }

void RememberedVideos::save() {
    // Persist changes immediately (not just on close) so videos are restored after
    // a crash, task-manager kill, or system shutdown. Skip while restoring previous
    // videos or while a reference probe is in flight (probe completion triggers save).
    const Settings& settings = window_.settings;
    if (!settings.remember_videos || restoring_ || window_.reference_reading() || window_.closing()) {
        return;
    }
    const std::string reference = settings.remembered_reference;
    const std::vector<std::string> tests = settings.remembered_tests;
    store();
    if (settings.remembered_reference != reference || settings.remembered_tests != tests) {
        window_.settings_changed();
    }
}

void RememberedVideos::restore() {
    // Probe existence on a detached thread so an unreachable network share does not
    // stall the UI or block app exit (unlike QThreadPool, which waits on shutdown).
    const Settings& settings = window_.settings;
    if (!settings.remember_videos) {
        return;
    }
    const QString reference = QString::fromStdString(settings.remembered_reference);
    QStringList tests;
    for (const std::string& path : settings.remembered_tests) {
        tests.append(QString::fromStdString(path));
    }
    if (reference.isEmpty() && tests.isEmpty()) {
        return;
    }
    lookup_ = std::make_shared<Lookup>();
    lookup_->videos = this;
    restoring_ = true;
    std::thread([lookup = lookup_, reference, tests] {
        const QString present_reference = !reference.isEmpty() && QFileInfo(reference).isFile() ? reference : QString();
        QStringList present;
        for (const QString& path : tests) {
            if (QFileInfo(path).isFile()) {
                present.append(path);
            }
        }
        // Hold the lock while posting so forget_window() cannot destroy `videos` mid-post.
        const std::lock_guard lock(lookup->mutex);
        if (RememberedVideos* videos = lookup->videos) {
            QMetaObject::invokeMethod(
                videos, [videos, present_reference, present] { videos->reopen(present_reference, present); },
                Qt::QueuedConnection);
        }
    }).detach();
}

bool RememberedVideos::still_reopening() const {
    return restoring_ && window_.rows.empty() && !window_.rows.reference() && !window_.reference_reading();
}

void RememberedVideos::forget_window() {
    if (lookup_) {
        const std::lock_guard lock(lookup_->mutex);
        lookup_->videos = nullptr;  // Window is gone; discard any pending restore callback
    }
}

void RememberedVideos::reopen(const QString& reference, const QStringList& tests) {
    // Ignore if closing: loading files now would delay shutdown, and leaving restoring_
    // true ensures closeEvent retries preserve the remembered list rather than clearing it.
    if (window_.closing()) {
        return;
    }
    // Re-enable saving (including any videos the user added while restore was running).
    restoring_ = false;
    changed();
    // Skip reopening if the user already loaded videos or started a run.
    if (!window_.rows.empty() || window_.rows.reference() || window_.reference_reading() || window_.run_active()) {
        return;
    }
    const Settings& settings = window_.settings;
    const std::size_t remembered = settings.remembered_tests.size();
    if (static_cast<std::size_t>(tests.size()) < remembered) {
        logger.info("Reopening " + std::to_string(tests.size()) + " of the " + std::to_string(remembered) +
                    " test videos open last time; the rest are no longer there");
    }
    // Notify the user of missing files using their remembered basenames (no disk access).
    QStringList gone;
    const auto name_of_path = [](const std::string& path) { return QFileInfo(QString::fromStdString(path)).fileName(); };
    if (reference.isEmpty() && !settings.remembered_reference.empty()) {
        gone.append(name_of_path(settings.remembered_reference));
    }
    for (const std::string& path : settings.remembered_tests) {
        if (!tests.contains(QString::fromStdString(path))) {
            gone.append(name_of_path(path));
        }
    }
    if (!reference.isEmpty()) {
        window_.choose_reference(path_of(reference));
    } else if (!settings.remembered_reference.empty()) {
        logger.info("The reference open last time is no longer there");
    }
    if (!gone.isEmpty()) {
        window_.notify_info(ntr("Not reopened: {names} is no longer there.", "Not reopened: {names} are no longer there.",
                                gone.size(), {{"names", gone.join(QStringLiteral(", "))}}));
    }
    std::vector<std::filesystem::path> paths;
    for (const QString& path : tests) {
        paths.push_back(path_of(path));
    }
    window_.add_tests(paths);
}

}  // namespace vml::app

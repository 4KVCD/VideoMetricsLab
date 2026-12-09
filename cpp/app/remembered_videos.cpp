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

// The text is app::tr's (i18n.h): inside a QObject, a bare tr() is Qt's own,
// which shows the English.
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
    // The files themselves, in the table's order. The rows made from other
    // rows are not kept: their paths are made up, no file's. Each decodes
    // another row's file (media_path: resolution tests, film grain twins,
    // other displays' rows), or is an opposite-direction row.
    Settings& settings = window_.settings;
    if (!settings.remember_videos) {
        return;
    }
    // A reference still being read is the one chosen: kept as it is.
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
    // The videos are saved as they change, not only as the window closes,
    // so that they are reopened after the app was ended another way (a
    // crash, the task manager, Windows shutting down). Not while the videos
    // open last time are being reopened, nor while a reference is read: the
    // reference is shown, and stored, only once it is read, and the end of
    // the reading asks again.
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
    // Looked for on a thread of its own: a path on a network drive that is
    // not there can take many seconds to say so, and the window would not
    // respond meanwhile. A thread let go of, not Qt's pool, which the app
    // waits for as it ends: closed meanwhile, it would stay running until
    // the drive had answered (the Python app's thread is a daemon too).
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
        // Held while the call is queued, so that the window cannot go in
        // between; one gone before the call comes takes it with it.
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
        lookup_->videos = nullptr;  // its answer has no window to go to now
    }
}

void RememberedVideos::reopen(const QString& reference, const QStringList& tests) {
    // Nothing while closing: their reading would hold the close up, and the
    // flag still says the remembered list was never taken, so a close held
    // up (closeEvent's retries) keeps it rather than saving none.
    if (window_.closing()) {
        return;
    }
    // Saved from now on, the videos added meanwhile too (save).
    restoring_ = false;
    changed();
    // Added unless the window has gained videos of its own since.
    if (!window_.rows.empty() || window_.rows.reference() || window_.reference_reading() || window_.run_active()) {
        return;
    }
    const Settings& settings = window_.settings;
    const std::size_t remembered = settings.remembered_tests.size();
    if (static_cast<std::size_t>(tests.size()) < remembered) {
        logger.info("Reopening " + std::to_string(tests.size()) + " of the " + std::to_string(remembered) +
                    " test videos open last time; the rest are no longer there");
    }
    // Left out, and forgotten as the videos are saved again: said in the
    // window too, by their file names (the paths as remembered; nothing is
    // asked of the disk here).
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

// The videos remembered for the next start (Settings > Remember last open
// reference and test videos): kept in the settings as they change and as
// the window closes, and reopened as the window starts, looked for on a
// thread of their own (a share slow to answer would hold the window up).
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vml/settings.h"

namespace vml::app {

class RowsModel;

class RememberedVideos : public QObject {
public:
    // What the remembered videos need of their window.
    struct Window {
        Settings& settings;  // remember_videos, remembered_reference, remembered_tests
        std::function<void()> settings_changed;  // saves them (MainWindow::settings_changed)
        const RowsModel& rows;  // the Videos list, in the table's order, and its reference
        // The reference to keep: the one being read, else the one shown.
        std::function<std::string()> reference_text;
        std::function<bool()> reference_reading;  // a reference chosen is still being read
        std::function<bool()> run_active;
        std::function<bool()> closing;
        // The videos found again, added as a user would add them.
        std::function<void(const std::filesystem::path&)> choose_reference;
        std::function<void(const std::vector<std::filesystem::path>&)> add_tests;
        std::function<void(const QString&)> notify_info;
    };

    explicit RememberedVideos(Window window);

    // The videos changed: saved once the window is next idle, one write for
    // every change that lands in one go.
    void changed();
    // The videos open now into the settings (not written), where Settings
    // ask to remember them.
    void store();
    // Looks for the videos open last time, and reopens those still there.
    void restore();
    // Still looking for them, and the window has no videos of its own
    // meanwhile: a close keeps the list remembered rather than an empty one.
    bool still_reopening() const;
    // The window is going: the look-up's answer, if it is still to come, has
    // nowhere to go (called first as the window is destroyed).
    void forget_window();

private:
    friend class WindowCloseRemembered;  // a close as the remembered videos are reopened (tests/app)

    void save();
    void reopen(const QString& reference, const QStringList& tests);

    // This object, for the thread that looks for the videos (restore),
    // which may outlive it: nullptr once it is gone.
    struct Lookup {
        std::mutex mutex;
        RememberedVideos* videos = nullptr;
    };

    Window window_;
    std::shared_ptr<Lookup> lookup_;
    // From restore until reopen: the table does not hold the videos open
    // last time yet, so they are not saved over.
    bool restoring_ = false;
    QTimer save_timer_;  // save once the window is next idle (changed)
};

}  // namespace vml::app

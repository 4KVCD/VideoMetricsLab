// Remembers the last open reference and test videos across launches
// (Settings > Remember last open reference and test videos).
// Saves paths as they change and on close, and checks file existence on a
// detached thread at startup so slow network shares do not block the UI.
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
    // Callbacks and state from MainWindow needed by RememberedVideos.
    struct Window {
        Settings& settings;  // Uses remember_videos, remembered_reference, and remembered_tests
        std::function<void()> settings_changed;  // Persists settings (MainWindow::settings_changed)
        const RowsModel& rows;  // Video list in table order, plus the reference
        // Reference path to save: the one currently being probed, or else the loaded one.
        std::function<std::string()> reference_text;
        std::function<bool()> reference_reading;  // True while a chosen reference is still being probed
        std::function<bool()> run_active;
        std::function<bool()> closing;
        // Re-adds found videos through the normal UI entry points.
        std::function<void(const std::filesystem::path&)> choose_reference;
        std::function<void(const std::vector<std::filesystem::path>&)> add_tests;
        std::function<void(const QString&)> notify_info;
    };

    explicit RememberedVideos(Window window);

    // Schedules a save on the next idle tick to coalesce rapid changes into one write.
    void changed();
    // Copies the currently open video paths into Settings (in memory only) if enabled.
    void store();
    // Checks the remembered paths on a background thread and reopens those that still exist.
    void restore();
    // True while restore() is still running and the user has not opened any videos yet;
    // closing during this window preserves the remembered list instead of overwriting it with empty.
    bool still_reopening() const;
    // Detaches from the window during destruction so an in-flight restore callback is ignored.
    void forget_window();

private:
    friend class WindowCloseRemembered;  // Tests closing while remembered videos are reopening (tests/app)

    void save();
    void reopen(const QString& reference, const QStringList& tests);

    // Shared state for the detached restore thread, which may outlive this object;
    // `videos` is cleared under `mutex` in forget_window().
    struct Lookup {
        std::mutex mutex;
        RememberedVideos* videos = nullptr;
    };

    Window window_;
    std::shared_ptr<Lookup> lookup_;
    // True between restore() and reopen() so the empty table does not overwrite remembered paths.
    bool restoring_ = false;
    QTimer save_timer_;  // Zero-delay coalescing timer triggered by changed()
};

}  // namespace vml::app

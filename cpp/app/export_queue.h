// Coordinates asynchronous graph bundle exports: waits for BitratePanel to finish scanning needed
// videos, then renders export PNGs one per event-loop turn on the GUI thread so the UI stays
// responsive during large multi-video exports, before handing file writing to FileWrites.
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>

#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <string>
#include <utility>
#include <vector>

#include "graph_bundle.h"
#include "results_export.h"

class QTimer;

namespace vml::app {

class BitratePanel;

// Non-graph bundle files and deferred per-frame score writers (generated on the write thread).
using MadeFiles = std::pair<std::vector<BundleFile>, std::vector<FrameFiles>>;
using MakeFiles = std::function<MadeFiles()>;
using PrepareFiles = std::function<MakeFiles()>;
MakeFiles files_maker(const PrepareFiles& prepare, std::vector<BundleFile> files, std::vector<FrameFiles> frames);

// Queued graph/archive export waiting for bitrate data and incremental PNG rendering.
struct PendingBundle {
    std::vector<BundleVideo> videos;
    std::filesystem::path reference;
    std::filesystem::path destination;
    std::vector<BundleFile> extra;
    bool together = true;
    bool automatic = false;
    bool loose = false;     // Write loose files into `destination` folder instead of a .zip
    bool numbered = false;  // Pick a unique filename if `destination` already exists
    SavedBitrates saved_bitrate{};
    std::vector<FrameFiles> frames{};
    std::vector<QString> folders{};
    std::vector<std::string> shared{};
    QString note{};
    PrepareFiles prepare{};  // Captures bitrate-dependent reports once bitrate scanning finishes
};

class ExportQueue : public QObject {
public:
    // Callbacks and dependencies provided by MainWindow.
    struct Window {
        QObject* parent;
        BitratePanel& bitrate;  // Supplies per-file bitrate data for exported graphs
        // Queried when each export begins rendering in case the user changed export graph colors.
        std::function<BundleStyle()> style;
        // Submits an export write job to the background write thread (MainWindow::submit_export);
        // `quiet` suppresses success notices, `note` describes the export, and `lacking` lists omitted data.
        std::function<void(const QString& description, std::function<QStringList()> write, bool quiet,
                           const QString& note, const QString& lacking)>
            submit;
        // Updates ExportIndicator when an export is queued or waiting for bitrate data.
        std::function<void(const QString&)> show_saving;
        // Restores the "Saving..." indicator for an already-queued export (ExportIndicator::go_on_saving).
        std::function<void()> go_on_saving;
    };

    explicit ExportQueue(Window window);

    // Queues `bundle` to export once its required bitrate scans finish (starting any missing scans).
    void queue(PendingBundle bundle);
    // Runs `then` once BitratePanel finishes scanning all `files` (immediately if none are scanning,
    // without starting new scans). Returns true if execution was deferred.
    bool when_read(std::vector<std::filesystem::path> files, std::function<void()> then);
    // Starts rendering queued exports whose bitrate data is ready; when `now` is true (window closing),
    // starts all queued exports immediately, omitting any unread bitrates.
    void write_ready(bool now = false);
    // Returns true while any export still has graph PNGs left to render on the GUI thread.
    bool drawing() const { return !drawing_.empty(); }
    // Returns true if any user-requested export is waiting for bitrates or rendering graphs.
    bool saving() const;

private:
    // An export actively rendering graph PNGs on the GUI thread before handing off to FileWrites.
    struct Drawing {
        PendingBundle bundle;
        MakeFiles make;
        std::vector<BundlePicture> pictures;
        std::vector<BundleFile> drawn;
        std::vector<QString> missing;

        bool done() const { return drawn.size() == pictures.size(); }
    };
    // Snapshots current window state/styles and begins rendering `bundle`.
    void start(PendingBundle bundle);
    // Renders the next pending graph PNG for the front export in `drawing_`.
    void draw_one();
    // Schedules draw_one() once per event-loop turn until `drawing_` is empty.
    void take_turns();
    // Submits all finished exports at the front of `drawing_` to FileWrites.
    void write_drawn();
    void write(Drawing drawing);

    Window window_;
    template<class T>
    struct Waiting {
        std::vector<std::filesystem::path> files;
        T action;
    };
    std::list<Waiting<PendingBundle>> pending_;
    std::list<Waiting<std::function<void()>>> waiting_;
    bool closing_ = false;
    bool checking_ = false;
    bool check_again_ = false;
    std::deque<Drawing> drawing_;  // FIFO order matching user requests
    bool turn_due_ = false;
    bool reading(const std::vector<std::filesystem::path>& files) const;
    void poll();               // Re-checks whether pending bitrate scans have completed
    QTimer* timer_ = nullptr;  // Polls bitrate scan readiness while exports are waiting
};

// Returns `out`, or a numbered sibling path if `out` already exists (used for automatic after-run .zip exports).
std::filesystem::path free_path(const std::filesystem::path& out);
// Writes loose export files into `folder` and returns the written paths for ExportIndicator.
QStringList write_loose(const std::filesystem::path& folder, const std::vector<BundleFile>& files);

}  // namespace vml::app

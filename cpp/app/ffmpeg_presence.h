// FFmpeg's presence: whether the window can use FFmpeg and ffprobe (both
// run, ffmpeg new enough), the tools it uses, and what it offers when it
// cannot: the banner over the tabs with Locate ffmpeg.exe (and Download
// FFmpeg on Windows), and FFmpeg's setup, the one dialog for an ffmpeg the
// app can't use (issue #239).
#pragma once

#include <QObject>
#include <QPointer>
#include <QString>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include "dialogs.h"
#include "vml/ffmpeg_tools.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/video.h"

class QFrame;
class QLabel;
class QPushButton;
class QVBoxLayout;
class QWidget;

namespace vml::app {

class FfmpegDownload;
class FfmpegSetupDialog;
class SettingsPanel;

// What FFmpeg's setup says is wrong with `status`, and where the tools
// were looked for.
QString ffmpeg_setup_text(const ToolsStatus& status);

class FfmpegPresence : public QObject {
public:
    // What FFmpeg's presence needs of its window.
    struct Window {
        QWidget& window;      // the setup's and the download's parent
        Settings& settings;   // ffmpeg_dir (kept by Locate and a download), default_gpu_decode
        Session& session;     // the saved scores' services, told the tools found
        Dialogs& dialogs;     // the file pickers (a reference: the tests answer them)
        // The GPUs found here, for the log: filled by build_ui, before the
        // start's check.
        const std::vector<GpuVendor>& gpu_vendors;
        // The Settings tab's panel, or nullptr until it is first built: its
        // folder field shows the folder kept.
        std::function<SettingsPanel*()> built_settings_panel;
        // Writes settings.json (MainWindow::save_settings_file): why it could not.
        std::function<std::optional<std::string>()> save_settings_file;
        std::function<void(const QString&)> show_status;
        std::function<void(const QString&)> notify_done;
        std::function<void(const QString&)> notify_info;
        // Every check asked for is done (checking() false again): a run that
        // waited for them can start (RunWaits::ffmpeg_checked).
        std::function<void()> tools_checked;
    };

    // `checked`: check_tools of the settings, begun as the program started
    // (main.cpp), taken by the first check; none: checked then.
    FfmpegPresence(Window window, std::future<ToolsStatus> checked);

    // The banner and its buttons, in one row under `root`'s previous rows
    // (build_ui), hidden until a check finds a problem.
    void build_banner_row(QVBoxLayout* root);
    // Both tools must run, and ffmpeg be new enough: whether they do, from
    // the start's check (or checked now where there is none: the tests). At
    // the start (`prompt`), FFmpeg's setup is offered rather than only the
    // banner.
    bool check(bool prompt);
    // Settings' FFmpeg folder changed: the tools checked there again, off the
    // window's thread (check_in_background), and taken once checked.
    void recheck();
    // The latest check of the tools taken: their paths, versions and problems.
    const ToolsStatus& tools() const { return tools_; }
    // Whether a check of the tools is under way: its result is not in tools()
    // yet. Window::tools_checked tells when none is left.
    bool checking() const { return checks_running_ > 0; }

private:
    // What a check in the background does once done, on the window's
    // thread: `latest` false where a newer check has superseded it.
    using CheckDone = std::function<void(const ToolsStatus& status, bool latest)>;

    // A check's result taken: the tools used (use_tools), the banner and the
    // setup as they now are; at the start (`prompt`) logged, and the setup
    // offered where the tools cannot be used.
    void apply(const ToolsStatus& status, bool prompt);
    // check_tools of `settings` on a thread of the pool (each tool started
    // with -version: about 0.1 s, up to tool_check_timeout on a busy PC),
    // then `done`. `supersedes`: a check of the folder asked for, which
    // supersedes those asked for before it (see the .cpp).
    void check_in_background(Settings settings, bool supersedes, CheckDone done);
    // Settings' line on FFmpeg as it is now (checking, or the tools taken).
    void show_settings_line();
    // The tools found (tools_), for the Session's services, and where new
    // videos decode on the GPU, its decoders asked in the background, so
    // that a run's plan does not wait for them.
    void use_tools(const ToolsStatus& status);
    // Asks for ffmpeg.exe, then ffprobe beside it, keeps their folder, and
    // checks it.
    void locate();
    // Downloads FFmpeg into the app's own folder and uses it (Windows).
    void download();
    void downloaded(const std::filesystem::path& folder);
    // Hides the FFmpeg banner and says which ffmpeg is used now.
    void found(const ToolsStatus& status, const std::filesystem::path& directory);
    void hide_banner();
    // Opens FFmpeg's setup (or keeps it open), `problem` on its line; empty: none.
    void open_setup(const QString& problem = {});

    Window window_;
    ToolsStatus tools_;
    // The start's check of the tools, begun before the window (main.cpp);
    // taken by the first check, which then asks afresh.
    std::future<ToolsStatus> checked_;
    QFrame* banner_box_ = nullptr;  // the banner: the warning glyph and banner_
    QLabel* banner_ = nullptr;
    QPushButton* locate_button_ = nullptr;
    QPushButton* download_button_ = nullptr;  // Windows only
    FfmpegDownload* download_ = nullptr;      // while one runs
    // FFmpeg's setup while it is open: where what goes wrong on the way is said.
    QPointer<FfmpegSetupDialog> setup_;
    // The checks in the background still running, and the id of the latest
    // check of the folder asked for (check_in_background).
    int checks_running_ = 0;
    std::uint64_t latest_check_ = 0;
};

}  // namespace vml::app

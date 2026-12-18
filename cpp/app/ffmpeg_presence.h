// Manages FFmpeg/ffprobe availability checks, the warning banner, the setup dialog, and
// locating or downloading FFmpeg binaries.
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

// Formats the diagnostic text for FfmpegSetupDialog (problems + search paths).
QString ffmpeg_setup_text(const ToolsStatus& status);

class FfmpegPresence : public QObject {
public:
    struct Window {
        QWidget& window;
        Settings& settings;
        Session& session;
        Dialogs& dialogs;
        const std::vector<GpuVendor>& gpu_vendors;
        std::function<SettingsPanel*()> built_settings_panel;  // May return nullptr until Settings tab opens
        std::function<void()> save_settings;
        std::function<void(const QString&)> notify_done;
        std::function<void(const QString&)> notify_info;
        std::function<void()> tools_checked;  // Fired when all background checks complete
    };

    // `checked`: optional startup check future from main.cpp (consumed on the first check()).
    FfmpegPresence(Window window, std::future<ToolsStatus> checked);

    void build_banner_row(QVBoxLayout* root);
    // Consumes startup check (or runs synchronously if none); if `prompt`, opens setup dialog on failure.
    bool check(bool prompt);
    // Re-verifies FFmpeg/ffprobe asynchronously after Settings::ffmpeg_dir changes.
    void recheck();
    const ToolsStatus& tools() const { return tools_; }
    bool checking() const { return checks_running_ > 0; }

private:
    using CheckDone = std::function<void(const ToolsStatus& status, bool latest)>;

    void apply(const ToolsStatus& status, bool prompt);
    // Runs check_tools() off the GUI thread; if `supersedes`, invalidates older in-flight checks.
    void check_in_background(Settings settings, bool supersedes, CheckDone done);
    void show_settings_line();
    void use_tools(const ToolsStatus& status);
    void locate();
    void download();
    void downloaded(const std::filesystem::path& folder);
    void found(const ToolsStatus& status, const std::filesystem::path& directory);
    void hide_banner();
    void open_setup(const QString& problem = {});

    Window window_;
    ToolsStatus tools_;
    std::future<ToolsStatus> checked_;
    QFrame* banner_box_ = nullptr;
    QLabel* banner_ = nullptr;
    QPushButton* locate_button_ = nullptr;
    QPushButton* download_button_ = nullptr;  // Windows only
    FfmpegDownload* download_ = nullptr;
    QPointer<FfmpegSetupDialog> setup_;
    int checks_running_ = 0;
    std::uint64_t latest_check_ = 0;
};

}  // namespace vml::app

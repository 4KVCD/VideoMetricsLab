#include "ffmpeg_presence.h"

#include <QFrame>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStringList>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <optional>
#include <system_error>
#include <utility>

#include "ffmpeg_download_dialog.h"
#include "ffmpeg_setup_dialog.h"
#include "i18n.h"
#include "label_widgets.h"
#include "settings_panel.h"
#include "theme.h"
#include "vml/app_log.h"
#include "vml/hardware_decoding.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "window_helpers.h"

// The text is app::tr's (i18n.h): inside a QObject, a bare tr() is Qt's own,
// which shows the English.
namespace vml::app {

namespace {

// What is wrong with FFmpeg, one text each.
QStringList tool_problems(const ToolsStatus& status) {
    QStringList problems;
    for (const std::string& problem : status.problems()) {
        problems.append(QString::fromStdString(problem));
    }
    return problems;
}

// FFmpeg's version and the GPUs found, for this session's log, from the
// checks made at the start (the Python app's log_tools).
void log_tools(const ToolsStatus& status, const std::vector<GpuVendor>& gpus) {
    const app_log::Logger main_logger("vml.main");
    if (status.ok()) {
        main_logger.info("FFmpeg " + format_version(status.ffmpeg.version) + ": " + status.ffmpeg.path);
    } else {
        for (const std::string& problem : status.problems()) {
            main_logger.warning("FFmpeg: " + problem);
        }
    }
    // Only where the system lists its GPUs: on macOS and Linux the list is
    // empty whatever the GPU, which is not "none detected"; the GPU metrics'
    // own lines name the GPU there.
    if (!platform::lists_gpus()) {
        return;
    }
    std::vector<std::string_view> names;
    for (const GpuVendor vendor : gpus) {
        names.push_back(vendor_label(vendor));
    }
    const std::string vendors = join(names, ", ");
    main_logger.info("GPUs: " + (vendors.empty() ? std::string("none detected") : vendors));
}

}  // namespace

QString ffmpeg_setup_text(const ToolsStatus& status) {
    const QStringList problems = tool_problems(status);
    const QString found_where = app::tr("\n\nFFmpeg was looked for at:\n  {path}", {{"path", status.ffmpeg.path}}) +
                                app::tr("\nffprobe at:\n  {path}", {{"path", status.ffprobe.path}});
#ifdef _WIN32
    return problems.join("\n") + found_where +
           app::tr("\n\nVideoMetricsLab can download FFmpeg for you (about 200 MB, from the FFmpeg-Builds project on "
                   "GitHub), or you can point it at an ffmpeg.exe you already have.");
#elif defined(__APPLE__)
    return problems.join("\n") + app::tr("  Install it with Homebrew: brew install ffmpeg-full.") + found_where;
#else
    return problems.join("\n") + found_where;
#endif
}

FfmpegPresence::FfmpegPresence(Window window, std::future<ToolsStatus> checked)
    : window_(std::move(window)), checked_(std::move(checked)) {}

void FfmpegPresence::build_banner_row(QVBoxLayout* root) {
    // The FFmpeg warning and its button, in one row.
    auto* banner_row = new QHBoxLayout;
    // The banner a box with the app's warning glyph and the text in it (the
    // box's colours by its name: a sheet without a selector is a tooltip's
    // and every child's too).
    banner_box_ = new QFrame;
    banner_box_->setObjectName("ffmpegBanner");
    theme::style(banner_box_, "#ffmpegBanner { background: {banner_background}; "
                              "border: 1px solid {banner_border}; }");
    auto* banner_layout = new QHBoxLayout(banner_box_);
    banner_layout->setContentsMargins(6, 6, 6, 6);
    banner_layout->setSpacing(6);
    banner_layout->addWidget(new WarningGlyph, 0, Qt::AlignTop);
    banner_ = new QLabel;
    banner_->setObjectName("ffmpegBannerText");
    theme::style(banner_, "#ffmpegBannerText { color: {banner_text}; background: transparent; }");
    banner_->setWordWrap(true);
    banner_layout->addWidget(banner_, 1);
    banner_box_->setVisible(false);
    locate_button_ = new QPushButton(app::with_program_names(app::tr("Locate ffmpeg.exe")));
    connect(locate_button_, &QPushButton::clicked, this, [this] { locate(); });
    locate_button_->setVisible(false);
    banner_row->addWidget(banner_box_, 1);
#ifdef _WIN32
    download_button_ = new QPushButton(app::tr("Download FFmpeg"));
    connect(download_button_, &QPushButton::clicked, this, [this] { download(); });
    download_button_->setVisible(false);
    banner_row->addWidget(download_button_);
#endif
    banner_row->addWidget(locate_button_);
    root->addLayout(banner_row);
}

void FfmpegPresence::use_tools(const ToolsStatus& status) {
    tools_ = status;
    // A remuxed or moved reference, and a remuxed test video, keep their
    // saved scores (file_fingerprint.h).
    window_.session.use_tools(status.ffmpeg.path, status.ffprobe.path);
    if (status.ok() && window_.settings.default_gpu_decode) {
        (void)QtConcurrent::run([ffmpeg = status.ffmpeg.path] { DecodingCapabilities::remembered(ffmpeg); });
    }
}

bool FfmpegPresence::check(bool prompt) {
    // Both tools must run, and ffmpeg be new enough. At the start (prompt),
    // a file picker to point at ffmpeg.exe is offered rather than only a
    // banner.
    const ToolsStatus status = checked_.valid() ? checked_.get() : check_tools(window_.settings);
    apply(status, prompt);
    return status.ok();
}

void FfmpegPresence::recheck() {
    check_in_background(window_.settings, true, [this](const ToolsStatus& status, bool latest) {
        if (latest) {
            apply(status, false);
        }
    });
}

void FfmpegPresence::check_in_background(Settings settings, bool supersedes, CheckDone done) {
    // Off the window's thread: each tool is started, which takes about 0.1 s
    // and on a busy PC up to tool_check_timeout. Checks may overlap (Return
    // in Settings' folder, then Locate), and the window takes one result:
    // a check of the folder asked for (Settings' field, Locate) supersedes
    // the checks asked for before it, whose `done` still runs, for what it
    // has to undo, with `latest` false. A download's trial check supersedes
    // nothing, so that a download found unusable never hides a newer
    // folder's result: it is taken only if usable, and then supersedes
    // every check still running (downloaded).
    const std::optional<std::uint64_t> id = supersedes ? std::optional(++latest_check_) : std::nullopt;
    ++checks_running_;
    if (setup_ != nullptr) {
        setup_->set_busy(true);  // no second Locate or download meanwhile
    }
    show_settings_line();
    auto* watcher = new QFutureWatcher<ToolsStatus>(this);  // deleted with the window: nothing told after it
    connect(watcher, &QFutureWatcher<ToolsStatus>::finished, this, [this, watcher, id, done = std::move(done)] {
        watcher->deleteLater();
        --checks_running_;
        done(watcher->result(), id == latest_check_);
        if (checks_running_ > 0) {
            return;
        }
        // None left: the setup usable again, Settings' line, and a run that
        // waited for the checks told, whatever they found.
        if (setup_ != nullptr) {
            setup_->set_busy(download_ != nullptr);
        }
        show_settings_line();
        if (window_.tools_checked) {
            window_.tools_checked();
        }
    });
    watcher->setFuture(QtConcurrent::run([settings = std::move(settings)] { return check_tools(settings); }));
}

void FfmpegPresence::show_settings_line() {
    if (SettingsPanel* panel = window_.built_settings_panel()) {
        panel->show_tools_status();
    }
}

void FfmpegPresence::apply(const ToolsStatus& status, bool prompt) {
    use_tools(status);
    if (prompt) {
        log_tools(status, window_.gpu_vendors);
    }
    if (status.ok()) {
        hide_banner();
        if (setup_ != nullptr) {
            setup_->accept();  // Settings' folder made it usable
        }
        return;
    }
    const QStringList problems = tool_problems(status);
#ifdef __APPLE__
    // The formula with zscale, which plain ffmpeg lacks (missing_zscale_text).
    const QString install = app::tr("  Install it with Homebrew: brew install ffmpeg-full.");
#else
    const QString install;
#endif
#ifdef _WIN32
    const QString click = app::tr("  Click \"Download FFmpeg\" to get it, or \"Locate ffmpeg.exe\" to point at it.");
    download_button_->setVisible(true);
#else
    const QString click = app::with_program_names(app::tr("  Click \"Locate ffmpeg.exe\" to point at it."));
#endif
    banner_->setText(problems.join("  ") + install + click);
    banner_box_->setVisible(true);
    locate_button_->setVisible(true);
    if (setup_ != nullptr) {
        setup_->set_text(ffmpeg_setup_text(tools_));  // looked at again: what it says is wrong now
    }
    // A run with no screen (the tests) has nobody to answer a dialog.
    if (!prompt || qEnvironmentVariable("QT_QPA_PLATFORM") == "offscreen") {
        return;
    }
    open_setup();
}

void FfmpegPresence::open_setup(const QString& problem) {
    // Not waited for: a download's progress and the file pickers come over
    // it, and what they find is said on its line.
    if (setup_ == nullptr) {
        setup_ = new FfmpegSetupDialog(&window_.window, ffmpeg_setup_text(tools_));
        setup_->setAttribute(Qt::WA_DeleteOnClose);
        connect(setup_, &FfmpegSetupDialog::download_requested, this, [this] { download(); });
        connect(setup_, &FfmpegSetupDialog::locate_requested, this, [this] { locate(); });
    }
    setup_->set_busy(download_ != nullptr || checking());
    setup_->show_problem(problem);
    if (!setup_->isVisible()) {
        setup_->open();
    }
    setup_->raise();
}

void FfmpegPresence::download() {
#ifdef _WIN32
    if (download_ != nullptr) {
        return;  // one is running
    }
    download_ = new FfmpegDownload(downloaded_ffmpeg_folder(), &window_.window);
    const auto finished = [this] {
        download_->deleteLater();
        download_ = nullptr;
        if (setup_ != nullptr) {
            setup_->set_busy(checking());
        }
    };
    if (setup_ != nullptr) {
        setup_->show_problem({});  // a new try
        setup_->set_busy(true);
    }
    connect(download_, &FfmpegDownload::downloaded, this, [this, finished](const QString& folder) {
        finished();
        downloaded(path_of(folder));
    });
    connect(download_, &FfmpegDownload::failed, this, [this, finished](const QString& message) {
        finished();
        open_setup(app::tr("FFmpeg download failed") + ": " + message);
    });
    connect(download_, &FfmpegDownload::cancelled, this, [this, finished] {
        finished();
        window_.notify_info(app::tr("FFmpeg download canceled"));
    });
    download_->start();
#endif
}

void FfmpegPresence::downloaded(const std::filesystem::path& folder) {
    // Checked before it is kept: a download that does not run leaves the
    // setting as it was. (Locate keeps the folder first, then checks: a
    // folder the user chose is theirs to keep.)
    Settings trial = window_.settings;
    trial.ffmpeg_dir = platform::path_text(normal_folder(folder));  // as Settings keeps a folder
    check_in_background(trial, false, [this, folder, kept = trial.ffmpeg_dir](const ToolsStatus& status, bool) {
        if (!status.ok()) {
            // Said in the setup, which stays open to try another way.
            open_setup(app::tr("Still not usable") + ": " + tool_problems(status).join("\n"));
            // Of no use, and the app's own: not left for the next start.
            std::error_code error;
            std::filesystem::remove(folder / "ffmpeg.exe", error);
            std::filesystem::remove(folder / "ffprobe.exe", error);
            return;
        }
        ++latest_check_;  // taken: every check still running is superseded (check_in_background)
        window_.settings.ffmpeg_dir = kept;
        if (SettingsPanel* panel = window_.built_settings_panel()) {
            panel->show_ffmpeg_folder(QString::fromStdString(window_.settings.ffmpeg_dir));
        }
        apply(status, false);
        log_tools(status, window_.gpu_vendors);
        found(status, folder);
        if (const std::optional<std::string> problem = window_.save_settings_file()) {
            window_.show_status(tr_message(QString::fromStdString(*problem)));  // used until the app closes
        }
    });
}

void FfmpegPresence::found(const ToolsStatus& status, const std::filesystem::path& directory) {
    if (setup_ != nullptr) {
        setup_->accept();  // done with: FFmpeg is usable
    }
    hide_banner();
    window_.notify_done(app::tr("Using FFmpeg {version} from {directory}",
                                {{"version", format_version(status.ffmpeg.version)}, {"directory", text_of(directory)}}));
}

void FfmpegPresence::hide_banner() {
    banner_box_->setVisible(false);
    locate_button_->setVisible(false);
    if (download_button_ != nullptr) {
        download_button_->setVisible(false);
    }
}

void FfmpegPresence::locate() {
    // Asks for ffmpeg.exe itself, not its folder, which a file picker makes
    // clearer; then looks for ffprobe beside it. The folder kept is the one
    // picked, through any link (open_program_at).
#ifdef _WIN32
    const QString ffmpeg_exe = "ffmpeg.exe";
    const QString ffprobe_exe = "ffprobe.exe";
#else
    const QString ffmpeg_exe = "ffmpeg";
    const QString ffprobe_exe = "ffprobe";
#endif
    const QString chosen = window_.dialogs.open_program_at(
        app::tr("Select {ffmpeg_exe}", {{"ffmpeg_exe", ffmpeg_exe}}), QString(),
        app::tr("{ffmpeg_exe} ({ffmpeg_exe});;All files (*)", {{"ffmpeg_exe", ffmpeg_exe}}));
    if (chosen.isEmpty()) {
        return;
    }
    const std::filesystem::path directory = path_of(chosen).parent_path();
    std::error_code error;
    if (!std::filesystem::is_regular_file(directory / platform::path_from_text(ffprobe_exe.toStdString()), error)) {
        // Said in the setup, the picker for ffprobe opening over it.
        open_setup(app::tr("{ffprobe_exe} wasn't found next to {ffmpeg_exe}.\n\nVideoMetricsLab needs both. "
                           "Select {ffprobe_exe} as well (it normally ships in the same folder).",
                           {{"ffprobe_exe", ffprobe_exe}, {"ffmpeg_exe", ffmpeg_exe}}));
        const QString probe_chosen = window_.dialogs.open_program_at(
            app::tr("Select {ffprobe_exe}", {{"ffprobe_exe", ffprobe_exe}}), text_of(directory),
            app::tr("{ffprobe_exe} ({ffprobe_exe});;All files (*)", {{"ffprobe_exe", ffprobe_exe}}));
        if (probe_chosen.isEmpty()) {
            return;
        }
        if (!same_path(path_of(probe_chosen).parent_path(), directory)) {
            open_setup(app::tr("{ffmpeg_exe} and {ffprobe_exe} need to be in the same folder for "
                               "VideoMetricsLab to find both.",
                               {{"ffmpeg_exe", ffmpeg_exe}, {"ffprobe_exe", ffprobe_exe}}));
            return;
        }
    }
    // Kept as the Settings tab's folder: the one place it is kept. (Kept,
    // then checked, where a download is checked before it is kept.)
    window_.settings.ffmpeg_dir = platform::path_text(normal_folder(directory));  // as Settings keeps a folder
    if (SettingsPanel* panel = window_.built_settings_panel()) {
        panel->show_ffmpeg_folder(QString::fromStdString(window_.settings.ffmpeg_dir));
    }
    if (const std::optional<std::string> problem = window_.save_settings_file()) {
        window_.show_status(tr_message(QString::fromStdString(*problem)));
        return;
    }
    check_in_background(window_.settings, true, [this, directory](const ToolsStatus& status, bool latest) {
        if (!latest) {
            return;  // another folder asked for since: its check says
        }
        apply(status, false);  // the banner, and the setup's text, as they are now
        if (status.ok()) {
            found(status, directory);
        } else {
            open_setup(app::tr("Still not usable") + ": " + tool_problems(status).join("\n"));
        }
    });
}

}  // namespace vml::app

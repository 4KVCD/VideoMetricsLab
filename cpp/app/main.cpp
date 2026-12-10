// VideoMetricsLab's window, in C++: the Python app's vmaf_app/main.py.
//
// This program is also the process of its own that native GPU code runs in
// (isolated.h), as the Python app's packaged program is: started with
// isolated_argument, it runs that task and makes no window. Started with
// --self-test, it checks what it finds at run time (self_test.h).
#include <QApplication>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <atomic>
#include <clocale>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d9.h>
#endif

#include "dev_tools.h"
#include "i18n.h"
#include "main_window.h"
#include "self_test.h"
#include "theme.h"
#include "widgets.h"
#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/isolated.h"  // the GPU probes' cancel
#include "vml/platform/blocking_calls.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/process_start.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship.h"

namespace {

// The system the language and the theme follow when Settings leaves them so.
#ifdef __APPLE__
const std::string system_name = "macOS";
#else
const std::string system_name = "Windows";
#endif

// Shows the window in the `chosen` language, or the system's (Windows' or
// macOS's) display language when none is chosen, with English where there
// is no translation. Qt's own dialogs and buttons follow, in Qt's
// translations where it has them, and a right-to-left language mirrors the
// window.
void apply_language(const QString& chosen) {
    const QString windows = vml::app::windows_language();
    const QString code = vml::app::set_language(chosen.isEmpty() ? windows : chosen);
    vml::app_log::write(vml::app_log::Level::info, "vml.main",
                        "Language: " + code.toStdString() + " (" +
                            (chosen.isEmpty() ? "as " + system_name : std::string("chosen in Settings")) + "; " +
                            system_name + ": " + windows.toStdString() + ")");
    vml::app::install_qt_translations(code);
    if (vml::app::right_to_left(code)) {
        QApplication::setLayoutDirection(Qt::RightToLeft);
    }
}

QtMessageHandler qt_default_handler = nullptr;

// Qt's warning of a table cell asked for that is not there: once a session.
// An accessibility client (VoiceOver, or any program reading the window's
// accessibility tree) asks Qt for each column's place, and on macOS Qt 6.12
// takes it from the column's first cell without checking that the table
// has a row (qcocoaaccessibilityelement.mm, accessibilityFrame): with the
// Videos list empty, every such question was a warning, 410 in one reading
// of the tree. Qt answers it with no cell, which its callers handle.
bool repeated_missing_cell_warning(const QString& message) {
    static std::atomic<bool> told{false};  // Qt's messages come from any thread
    return message.startsWith(QLatin1StringView("QAccessibleTable::cellAt: invalid index")) && told.exchange(true);
}

// Qt's own messages, written to the app's log at the matching level, and
// passed on to where Qt writes them otherwise.
void log_qt_message(QtMsgType type, const QMessageLogContext& context, const QString& message) {
    if (repeated_missing_cell_warning(message)) {
        return;
    }
    using vml::app_log::Level;
    Level level = Level::warning;
    switch (type) {
        case QtDebugMsg: level = Level::debug; break;
        case QtInfoMsg: level = Level::info; break;
        case QtWarningMsg: level = Level::warning; break;
        case QtCriticalMsg: level = Level::error; break;
        case QtFatalMsg: level = Level::critical; break;
    }
    vml::app_log::write(level, "vml.qt", message.toStdString());
    if (qt_default_handler != nullptr) {
        qt_default_handler(type, context, message);
    }
}

// An exception nothing caught ends the program: said in the log first, and
// the abort that follows is reported with its stack (report_crashes_to). On
// Windows this is the main thread's handler only, as Microsoft's run-time
// keeps one for each thread: an exception that escapes another thread is
// reported as the abort alone.
void log_uncaught_exception() {
    std::string what = "no exception";
    if (const std::exception_ptr error = std::current_exception()) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& exception) {
            what = exception.what();
        } catch (...) {
            what = "an exception of no standard type";
        }
    }
    vml::app_log::write(vml::app_log::Level::critical, "vml", "Uncaught exception: " + what);
    std::abort();
}

// Starts this session's log, headed with what the app runs on (the Python
// app's start_session_log).
void start_session_log() {
    if (!vml::app_log::start_logging()) {
        return;
    }
    // A crash ends the program before anything could reach the log: where it
    // happened goes to a file of its own beside it.
    vml::platform::report_crashes_to(vml::app_log::log_dir() / vml::app_log::crash_file_name);
    const vml::app_log::Logger log("vml.main");
    log.info("==== VideoMetricsLab" + std::string(vml::app_log::session_start));
    for (const std::string& line : vml::app_log::environment_lines(VML_VERSION)) {
        log.info(line);
    }
    log.info(std::string("Qt ") + qVersion());
    qt_default_handler = qInstallMessageHandler(log_qt_message);
    std::set_terminate(log_uncaught_exception);
}

// A call on the window's thread that waits for something else (a program, a
// thread) freezes the window until it is done: each kind is said in the log,
// once, as a warning. Calls on other threads are not told.
void watch_window_thread() {
    auto told = std::make_shared<std::set<std::string, std::less<>>>();
    vml::platform::watch_blocking_calls(std::this_thread::get_id(), [told](std::string_view what) {
        if (told->insert(std::string(what)).second) {
            vml::app_log::write(vml::app_log::Level::warning, "vml.main",
                                "Blocking call on the window's thread: " + std::string(what));
        }
    });
}

#ifdef _WIN32
// Direct3D 9, started on a thread of its own while the window is built. Qt
// starts it when it makes the window, to ask which display a GPU is on
// (QWindowsWindow::forcedScreenForGLWindow), though the window is drawn
// without the GPU; starting it loads the display driver and checks its
// signature, about half of the window thread's work as the window first
// shows (63 of 120 ms). Kept until the window has shown, so that the driver
// is still loaded for Qt.
class Direct3DWarmup {
public:
    Direct3DWarmup()
        : thread_([this] {
              using Create = IDirect3D9*(WINAPI*)(UINT);
              // From System32, where Qt loads it (QSystemLibrary): one beside the
              // app would be another library and warm nothing.
              HMODULE library = LoadLibraryExW(L"d3d9.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
              const auto create =
                  library != nullptr ? reinterpret_cast<Create>(GetProcAddress(library, "Direct3DCreate9")) : nullptr;
              if (create != nullptr) {
                  direct3d_ = create(D3D_SDK_VERSION);
                  if (direct3d_ != nullptr) {
                      D3DADAPTER_IDENTIFIER9 identifier{};
                      direct3d_->GetAdapterIdentifier(0, 0, &identifier);
                  }
              }
          }) {}
    ~Direct3DWarmup() {
        thread_.join();
        if (direct3d_ != nullptr) {
            direct3d_->Release();
        }
    }
    Direct3DWarmup(const Direct3DWarmup&) = delete;
    Direct3DWarmup& operator=(const Direct3DWarmup&) = delete;

private:
    IDirect3D9* direct3d_ = nullptr;
    std::thread thread_;  // last: it starts once the rest is set up
};
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace vml;
    prepare_process_environment();  // first: before any thread (process_start.h)
    const std::vector<std::string> words = platform::utf8_arguments(argc, argv);
    // This program again, as the process of its own that native GPU code
    // runs in (isolated.h): a task and its request, not the window.
    if (const std::optional<int> code = run_if_isolated_task(words)) {
        return *code;
    }
    // The log first, so that what reading the settings has to say (a value
    // of the wrong kind) reaches it; the self-test writes a report instead.
    const bool self_test = std::find(words.begin(), words.end(), "--self-test") != words.end();
    if (!self_test) {
        start_session_log();
    }
    // The settings, read once: the GPU to score on (Settings' GPU, unless the
    // environment names one), the self-test's and the window's.
    Settings settings = Settings::load();
    choose_process_gpu(std::nullopt, settings.gpu);
    // The window's first check of ffmpeg and ffprobe (each run with -version,
    // ~0.1 s), begun now, beside Qt's start and the window's building, rather
    // than in the window as it is built.
    std::future<ToolsStatus> tools_checked;
    if (!self_test) {
        tools_checked = std::async(std::launch::async, [checked = settings] { return check_tools(checked); });
    }
#ifdef _WIN32
    auto direct3d_warmup = std::make_unique<Direct3DWarmup>();
#endif

    QApplication app(argc, argv);
    QApplication::setApplicationName("VideoMetricsLab");
    new app::WrapLongToolTips(&app);  // before any widget: every long tooltip wraps
#ifndef _WIN32
    // Qt sets the C library's locale from the system's (setlocale(LC_ALL,
    // "")) on Linux and macOS, and with a decimal comma (German, French)
    // strtod and printf then read and write "93,75": FFmpeg's and the
    // metrics' numbers lost their decimals, CVVDP went missing and Vship's
    // scores changed. Numbers are read and written in C's way, as Windows'
    // C runtime keeps them; Qt's own text (QLocale) still follows the system.
    std::setlocale(LC_NUMERIC, "C");
#endif
#ifdef __APPLE__
    // Qt's Fusion style, as the window looks on Windows: macOS's own style
    // draws its controls larger, which squeezed the Videos tab's table to one
    // row and hid the metric headings' tick boxes. (Fusion is built into Qt
    // Widgets: no plugin.)
    QApplication::setStyle(QStringLiteral("Fusion"));
    // Started from Finder (or `open`), the app's working folder is the disk's
    // root, and the file dialogs, which start in it or name a file relative
    // to it (Export > Run file, Export graph as PNG), opened there, where
    // nothing can be saved. They start in the home folder instead, as a
    // Windows program started from its shortcut starts in its own.
    if (std::error_code error; std::filesystem::current_path(error) == "/") {
        std::filesystem::current_path(platform::home_directory(), error);
    }
#endif
    if (self_test) {
        return app::run_self_test(app, settings, std::find(words.begin(), words.end(), "--quiet") != words.end());
    }
    // What runs ended outright (End task, a crash) left in the temporary
    // folder, removed on a thread of its own so that a large folder does not
    // hold up the start. Qt waits for it as the program ends.
    (void)QtConcurrent::run([] {
        std::error_code error;
        const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
        if (!error) {
            remove_leftovers(folder);
        }
    });
    // The developers' long-text language (dev_tools.h) is asked for by the
    // environment, never saved in the settings.
    apply_language(vml::app::dev::startup_language(QString::fromStdString(settings.language),
                                                   qEnvironmentVariable("VML_DEV_LANGUAGE"),
                                                   vml::app::dev::enabled()));
    // VML Modern's style sheet, set once the window is built (SheetHeld).
    std::optional<app::theme::SheetHeld> sheet_held(std::in_place);
    // Before the window is built, which reads it to colour itself.
    app::theme::apply_theme(QString::fromStdString(settings.theme), QString::fromStdString(settings.light_look),
                            QString::fromStdString(settings.dark_look));
    app::theme::apply_appearance(app::theme::accent_of(settings.accent_colour));
    // Windows' Text size, which Qt's fonts do not follow: after the style,
    // whose setting reads the system's fonts again, and before the window is
    // built, which takes its sizes from the fonts.
    app::theme::apply_text_size();
    app_log::write(app_log::Level::info, "vml.main",
                   "Theme: " + (settings.theme.empty() ? "as " + system_name : settings.theme) + " (looks " +
                       settings.light_look + ", " + settings.dark_look + ")");
    // The first probes load Vship and start the GPU's driver, which takes
    // seconds; started now, they are usually done before a run is asked for.
    // The window never waits for them (window_helpers.h), but a run does
    // (MainWindow::wait_for_gpu_checks). Vship's for the build new videos
    // use; VMAF v1's (1.75 s on its own) too, when it is calculated by
    // default on the GPU.
    (void)QtConcurrent::run(
        [build = default_vship_build(settings.default_vship_build)] { detect_vship_device(build, gpu_probes_token()); });
    (void)QtConcurrent::run([] { gpu_vmaf_backend(gpu_probes_token()); });
    (void)QtConcurrent::run([] { small_integrated_gpu(gpu_probes_token()); });  // how many GPU metrics run at once
    if (settings.default_compute_vmaf_v1 && settings.default_vmaf_on_gpu) {
        (void)QtConcurrent::run([] { v1_available(gpu_probes_token()); });
    }

    Session session;
    app::MainWindow window(std::move(settings), session, std::move(tools_checked));
    sheet_held.reset();
    window.fit_to_style();
    window.show();
#ifdef _WIN32
    direct3d_warmup.reset();
#endif
    // Once the window shows: the start's own waits (the tools' check) come
    // before there is a window to freeze.
    watch_window_thread();
    window.check_for_updates();  // once, now, and at no other time
    const int code = QApplication::exec();
    // Qt waits for its pool's threads as the app ends: GPU probes still
    // running (a driver's start, seconds) are ended instead of waited for.
    stop_gpu_probes();
    // The window's close waits for GPU processes a Cancel asked to stop
    // (MainWindow::working); a close that did not (Windows ending the
    // session) waits for them a moment here, as the app's end ends them.
    wait_for_asked_children(std::chrono::steady_clock::now() + std::chrono::seconds(3));
    return code;
}

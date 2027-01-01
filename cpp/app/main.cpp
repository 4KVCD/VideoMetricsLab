// GUI application entry point.
//
// Also serves as the worker binary for isolated GPU subprocesses (isolated.h)
// when launched with `isolated_argument`, and runs runtime diagnostics when
// launched with `--self-test` (self_test.h).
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

#ifdef VML_MESA_D3D12_DRIVER
#include "linux_graphics.h"
#endif
#include "dev_tools.h"
#include "i18n.h"
#include "main_window.h"
#include "self_test.h"
#include "theme.h"
#include "widgets.h"
#include "vml/backend_probes.h"
#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_share.h"
#include "vml/isolated.h"  // the GPU probes' cancel
#include "vml/platform/blocking_calls.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/process_start.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace {

// OS label used in startup logs when language/theme follow system defaults.
#ifdef __APPLE__
const std::string system_name = "macOS";
#else
const std::string system_name = "Windows";
#endif

// Applies the chosen UI language (or OS display language if empty), loads Qt's
// standard dialog translations, and enables RTL layout when required.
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

// Suppresses repeated QAccessibleTable::cellAt warnings after the first one:
// on macOS Qt 6.12, VoiceOver/accessibility queries column geometry on empty
// tables by indexing row 0 without checking rowCount() (flooding hundreds of warnings).
bool repeated_missing_cell_warning(const QString& message) {
    static std::atomic<bool> told{false};  // Qt log handler can be called from any thread.
    return message.startsWith(QLatin1StringView("QAccessibleTable::cellAt: invalid index")) && told.exchange(true);
}

// Routes Qt diagnostics into app_log and forwards to Qt's default handler.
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

// std::terminate handler: logs the uncaught exception before aborting (so
// report_crashes_to can capture the stack). On Windows MSVC, std::set_terminate
// is per-thread, so this covers the main thread only.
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

// Initializes the session log, crash dump handler, Qt log bridge, and terminate handler.
void start_session_log() {
    if (!vml::app_log::start_logging()) {
        return;
    }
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

// Logs a one-time warning per call site if a blocking helper is invoked on the UI thread.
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
// Pre-warms d3d9.dll on a background thread during startup. Qt initializes
// D3D9 when first showing a window (QWindowsWindow::forcedScreenForGLWindow),
// which loads and verifies the display driver (~63 ms of a 120 ms cold show).
// Holding IDirect3D9 until after window.show() keeps the driver loaded for Qt.
class Direct3DWarmup {
public:
    Direct3DWarmup()
        : thread_([this] {
              using Create = IDirect3D9*(WINAPI*)(UINT);
              // Load from System32 (matching Qt's QSystemLibrary) so we warm the exact DLL Qt uses.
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
    std::thread thread_;  // Declared last so direct3d_ is initialized before thread starts.
};
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace vml;
    prepare_process_environment();  // Must run before spawning any threads (process_start.h).
    const std::vector<std::string> words = platform::utf8_arguments(argc, argv);
    // Dispatch isolated GPU worker subprocess mode without creating a GUI.
    if (const std::optional<int> code = run_if_isolated_task(words)) {
        return *code;
    }
    // Start logging before Settings::load() so any config warnings are recorded (--self-test writes its own report).
    const bool self_test = std::find(words.begin(), words.end(), "--self-test") != words.end();
    if (!self_test) {
        start_session_log();
    }
    // Load settings once and configure the process GPU selection before any GPU probe runs.
    Settings settings = Settings::load();
    choose_process_gpu(std::nullopt, settings.gpu);
#ifdef VML_MESA_D3D12_DRIVER
    app::prepare_linux_graphics();
#endif
    // Start probing ffmpeg/ffprobe (~100 ms) asynchronously while Qt and MainWindow initialize.
    std::future<ToolsStatus> tools_checked;
    if (!self_test) {
        tools_checked = std::async(std::launch::async, [checked = settings] { return check_tools(checked); });
    }
#ifdef _WIN32
    auto direct3d_warmup = std::make_unique<Direct3DWarmup>();
#endif

    QApplication app(argc, argv);
    QApplication::setApplicationName("VideoMetricsLab");
    new app::WrapLongToolTips(&app);  // Install before any widget so long tooltips wrap automatically.
    new app::ValueBoxGuard(&app);     // Before any widget too: no box is changed by scrolling past it.
#ifndef _WIN32
    // Qt calls setlocale(LC_ALL, "") on Linux/macOS. Reset LC_NUMERIC to "C" so
    // C/C++ parsing/formatting (strtod, printf) always uses '.' instead of ',' in
    // European locales, while QLocale still formats UI text per system locale.
    std::setlocale(LC_NUMERIC, "C");
#endif
#ifdef __APPLE__
    // Use built-in Fusion style on macOS (native macOS control padding squeezed the
    // Videos table and clipped metric header checkboxes).
    QApplication::setStyle(QStringLiteral("Fusion"));
    // Finder launches set cwd to "/", which breaks relative save dialogs; switch to home.
    if (std::error_code error; std::filesystem::current_path(error) == "/") {
        std::filesystem::current_path(platform::home_directory(), error);
    }
#endif
    if (self_test) {
        return app::run_self_test(app, settings, std::find(words.begin(), words.end(), "--quiet") != words.end());
    }
    // Sweep leftover temp files from crashed runs on a background thread.
    (void)QtConcurrent::run([] {
        std::error_code error;
        const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
        if (!error) {
            remove_leftovers(folder);
        }
    });
    // VML_DEV_LANGUAGE (dev_tools.h) overrides startup language without modifying settings.
    apply_language(vml::app::dev::startup_language(QString::fromStdString(settings.language),
                                                   qEnvironmentVariable("VML_DEV_LANGUAGE"),
                                                   vml::app::dev::enabled()));
    // Defer applying the VML Modern stylesheet until after MainWindow is constructed (SheetHeld).
    std::optional<app::theme::SheetHeld> sheet_held(std::in_place);
    app::theme::apply_theme(QString::fromStdString(settings.theme), QString::fromStdString(settings.light_look),
                            QString::fromStdString(settings.dark_look));
    app::theme::apply_appearance(app::theme::accent_of(settings.accent_colour));
    // Apply Windows accessibility text-size scaling after style setup and before widget creation.
    app::theme::apply_text_size();
    app_log::write(app_log::Level::info, "vml.main",
                   "Theme: " + (settings.theme.empty() ? "as " + system_name : settings.theme) + " (looks " +
                       settings.light_look + ", " + settings.dark_look + ")");
    // Pre-warm GPU capability probes in the background so driver initialization
    // finishes before the user starts a run (runs wait via MainWindow::wait_for_gpu_checks).
    (void)QtConcurrent::run([devices = with_bundled_vships(settings.default_devices)] {
        std::set<VshipBuild> builds;  // One after another: a process loads one Vship at a time.
        for (const std::string_view key : metrics_with_a_device()) {
            if (is_vship_metric(key) && builds.insert(devices.vship_build(key)).second) {
                detect_vship_device(devices.vship_build(key), gpu_probes_token());
            }
        }
    });
    (void)QtConcurrent::run([] { gpu_vmaf_backend(gpu_probes_token()); });
    (void)QtConcurrent::run([] { small_integrated_gpu(gpu_probes_token()); });  // Determines GPU concurrency limit.
    if (settings.computes_by_default("vmaf_v1") && settings.default_devices.on_gpu("vmaf_v1")) {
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
    // Enable UI-thread blocking-call watchdog after startup finishes.
    watch_window_thread();
    window.check_for_updates();  // Single startup update check.
    const int code = QApplication::exec();
    // Cancel any still-running background GPU probes so QThreadPool teardown does not stall exit.
    stop_gpu_probes();
    // Give cancelled GPU child processes up to 3 s to finish cleanup on abnormal/session shutdown.
    wait_for_asked_children(std::chrono::steady_clock::now() + std::chrono::seconds(3));
    return code;
}

// Injectable modal dialog callbacks so UI tests can answer prompts without blocking on real
// dialogs. All modal messages (app_dialog.h) and native file pickers route through Dialogs.
#pragma once

#include <QString>
#include <QStringList>

#include "app_dialog.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

class QFutureWatcherBase;
class QWidget;

namespace vml::app {

// The answer to the film grain question at Calculate metrics.
struct FilmGrainAnswer {
    bool with = true;             // scored with the videos' film grain
    bool dont_ask_again = false;  // the answer made Settings' default
};

// The frame rate entered for a raw stream that stores none.
struct FrameRateAnswer {
    double fps = 0;
    bool for_the_others = false;  // also for the other videos without one
};

// Closing the window during a run, answered Stop and close.
struct CloseAnswer {
    bool dont_ask_again = false;  // Settings' confirm_close_during_run turned off
};

// Synchronous wait before a modal question whose contents depend on a file read.
void wait_with_cursor(QFutureWatcherBase& read, const char* operation);

struct Dialogs {
    std::function<void(QFutureWatcherBase&, const char*)> wait_for_read = wait_with_cursor;
    // Single-OK notifications (info, error, warning) and custom Message dialogs.
    std::function<void(const QString& title, const QString& text)> inform;
    std::function<void(const QString& title, const QString& text)> alert;
    std::function<void(const QString& title, const QString& text)> warn;
    std::function<MessageAnswer(const Message& message)> message;
    // Yes/No prompts (`ask_no_default` makes No the default button for destructive/disruptive choices).
    std::function<bool(const QString& title, const QString& text)> ask;
    std::function<bool(const QString& title, const QString& text)> ask_no_default;
    // File and folder pickers; return empty on Cancel.
    std::function<QString(const QString& title, const QString& filter)> open_file;
    std::function<QString(const QString& title, const QString& start, const QString& filter)> open_file_at;
    std::function<QStringList(const QString& title, const QString& start)> open_files_at;
    std::function<QString(const QString& title, const QString& suggested, const QString& filter)> save_file;
    std::function<QString(const QString& title, const QString& start)> choose_folder;
    // Program pickers that preserve symlinks (e.g. Homebrew's /opt/homebrew/bin/ffmpeg).
    std::function<QString(const QString& title, const QString& start, const QString& filter)> open_program_at;
    std::function<QString(const QString& title, const QString& start)> choose_program_folder;
    // Prompts whether to apply film grain for `videos`; returns std::nullopt on Cancel.
    std::function<std::optional<FilmGrainAnswer>(const QStringList& videos)> ask_film_grain;
    // Prompts for the frame rate of a raw stream (`reference_fps` == 0 if unknown); std::nullopt on Cancel.
    std::function<std::optional<FrameRateAnswer>(const QString& video, double reference_fps, int others)>
        ask_frame_rate;
    // Confirms closing the window during an active run (default: Keep running); std::nullopt to stay open.
    std::function<std::optional<CloseAnswer>()> ask_close_during_run;
    // Current default export folder (Settings::export_dir or Documents).
    std::function<QString()> export_folder;
    // Prompts for a single line of text; returns std::nullopt on Cancel.
    std::function<std::optional<QString>(const QString& title, const QString& label, const QString& text)> ask_text;
};

// Standard refusal message when a deferred action cannot run because scoring started.
QString not_during_a_run_text();

// Resolves a relative `suggested` filename against `folder` so save dialogs don't open in the CWD.
QString save_dialog_start(const QString& suggested, const QString& folder);

// Prompts for an exported graph PNG title, defaulting to `standard` if left blank (std::nullopt on Cancel).
std::optional<QString> ask_graph_title(const Dialogs& dialogs, const QString& caption, const QString& standard);

// Default export folder (user's Documents directory).
std::filesystem::path default_export_folder();

// Normalizes Settings::export_dir (expanding relative/quoted paths against Documents; blank -> empty).
QString export_folder_in_use(const std::string& export_dir);

// Builds production Dialogs parented to `parent`, reading `export_dir` dynamically on each save.
Dialogs standard_dialogs(QWidget* parent, std::function<std::string()> export_dir = {});

}  // namespace vml::app

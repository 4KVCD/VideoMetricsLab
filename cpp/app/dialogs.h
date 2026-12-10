// The dialogs that wait for the user, behind functions: the window's tests
// answer them in the user's place, as the test harness fails any dialog that
// opens. Every one of the window's modals goes through here (the messages in
// show_message's look, app_dialog.h; the file dialogs Windows' own), as
// docs/ARCHITECTURE.md's "Asking and telling the user" says.
#pragma once

#include <QString>
#include <QStringList>

#include "app_dialog.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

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

struct Dialogs {
    // A message with an OK button: information, and a failure (critical).
    std::function<void(const QString& title, const QString& text)> inform;
    std::function<void(const QString& title, const QString& text)> alert;
    // A warning with an OK button: something to know before going on.
    std::function<void(const QString& title, const QString& text)> warn;
    // Any other message (app_dialog.h): its own icon, buttons and tick box.
    std::function<MessageAnswer(const Message& message)> message;
    // A question answered Yes or No: whether Yes.
    std::function<bool(const QString& title, const QString& text)> ask;
    // The same with No the default button, for a question whose No keeps
    // things as they are: Enter does not undo work (whether Yes).
    std::function<bool(const QString& title, const QString& text)> ask_no_default;
    // The file dialogs; an empty answer is Cancel.
    std::function<QString(const QString& title, const QString& filter)> open_file;
    // The same, opening at `start` (empty: wherever it opens); and several
    // files at once.
    std::function<QString(const QString& title, const QString& start, const QString& filter)> open_file_at;
    std::function<QStringList(const QString& title, const QString& start)> open_files_at;
    std::function<QString(const QString& title, const QString& suggested, const QString& filter)> save_file;
    // A folder, the dialog opening at `start` (none: wherever it opens).
    std::function<QString(const QString& title, const QString& start)> choose_folder;
    // open_file_at and choose_folder for a program and its folder (FFmpeg's),
    // the path kept as picked, through any link: a link to a program
    // (Homebrew's /opt/homebrew/bin/ffmpeg) is not replaced by the file it
    // points to, whose versioned folder goes with the next upgrade.
    std::function<QString(const QString& title, const QString& start, const QString& filter)> open_program_at;
    std::function<QString(const QString& title, const QString& start)> choose_program_folder;
    // Whether the `videos` named, which have film grain and no choice for it
    // yet, are scored with it or without: nothing for Cancel.
    std::function<std::optional<FilmGrainAnswer>(const QStringList& videos)> ask_film_grain;
    // The frame rate of `video`, a raw stream that stores none: nothing for
    // Cancel. `reference_fps` (0: not known) is shown, and `others` videos more
    // have none.
    std::function<std::optional<FrameRateAnswer>(const QString& video, double reference_fps, int others)>
        ask_frame_rate;
    // Whether the window closes, stopping the run in progress: nothing for
    // Keep running, the default.
    std::function<std::optional<CloseAnswer>()> ask_close_during_run;
    // The folder exports start in (issue #19): Settings' Export folder, or
    // Documents where it is blank. save_file starts a bare file name there.
    std::function<QString()> export_folder;
    // A line of text (a name), the field starting at `text`: nothing for
    // Cancel.
    std::function<std::optional<QString>(const QString& title, const QString& label, const QString& text)> ask_text;
};

// Why an action whose answer came once a run had started did nothing.
QString not_during_a_run_text();

// Where a save dialog for `suggested` starts: a bare name (or relative path)
// in `folder`, a full path as it is. Qt would start a bare name in the
// working folder: the program's own (issue #19).
QString save_dialog_start(const QString& suggested, const QString& folder);

// The title a graph exported as PNG carries (issue #259: a test video's file
// name says little on it), asked in `dialogs.ask_text` under `caption`,
// starting at `standard`, the graph's own: nothing for Cancel, `standard`
// where it is left blank.
std::optional<QString> ask_graph_title(const Dialogs& dialogs, const QString& caption, const QString& standard);

// Where exports go while Settings' Export folder is blank, and where a
// relative one typed there is taken (typed_folder): the user's Documents.
std::filesystem::path default_export_folder();

// Settings' Export folder (`export_dir`) as it is used and shown, taken as
// the box takes one typed (typed_folder): a relative or quoted one already
// in settings.json (by hand, an older version, an import) went to the
// folder the app was started in, or failed. Blank: empty.
QString export_folder_in_use(const std::string& export_dir);

// The real dialogs, over `parent`. `export_dir` gives Settings' Export
// folder, read at each export (none, or blank: default_export_folder).
Dialogs standard_dialogs(QWidget* parent, std::function<std::string()> export_dir = {});

}  // namespace vml::app

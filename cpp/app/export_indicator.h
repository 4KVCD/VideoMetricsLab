// How the window says what an action did (issue #224, then every outcome:
// docs/ARCHITECTURE.md, "Asking and telling the user"): the indicator at the
// right of the window's status line (ExportIndicator), in place of the windows that said
// "Export complete" or "Export failed" and of the status lines and footers
// that said what a click had done. No export opens a window to say it
// worked.
#pragma once

#include <QString>
#include <QStringList>
#include <QWidget>

#include <functional>
#include <string>
#include <string_view>
#include <vector>

class QImage;
class QLabel;
class QGraphicsOpacityEffect;
class QPropertyAnimation;
class QTimer;

namespace vml::app {

// How an export went: the files it wrote, or why it wrote none (`error`, a
// line; `details`, all of it, shown on asking); `note`, what the files were
// made by (the weak segments' starting condition), said plainly beside them.
struct ExportOutcome {
    QStringList files;
    QString error;
    QString details;
    QString note{};
};

// Where an export says how it went: the indicator's (ExportIndicator::show_outcome).
using ExportReport = std::function<void(const ExportOutcome&)>;

// Says `outcome` to `report`, where set and where something was written or
// failed (not a Save dialog's Cancel).
void report_to(const ExportReport& report, const ExportOutcome& outcome);

// Writes `bytes` to `path` whole (write_file_whole): the error, empty when
// written.
QString write_export_file(const QString& path, std::string_view bytes);

// `image` as a file of `format`'s ("PNG"): empty where it could not be made.
std::string image_bytes(const QImage& image, const char* format);

// Writes `image` to `path` (write_export_file), in the format its extension
// names, as QImage::save(path) would (PNG for none): the error, empty when
// written.
QString write_image_file(const QString& path, const QImage& image);

// A file of the Save as... dialog's, written by `write` (the error, empty when
// written): its outcome, nothing written where `path` is empty (Cancel).
ExportOutcome save_as(const QString& path, const std::function<QString(const QString&)>& write);

// "Could not write {path}", the error a file that could not be written gives.
QString could_not_write(const QString& path);

// What the indicator says of a save that went through: "Saved 2 files", or the
// file's name where it is one.
QString saved_text(const QStringList& files);

// The folder the files were saved in, for Open folder: the first file's.
QString saved_folder(const QStringList& files);

// Who says a note (ExportIndicator::show_note's `from`): a later note of the
// same sender replaces a failure or kept note of its own, which is no longer
// the latest word on it. None (empty): a note that only stays or fades.
namespace note_from {
// The settings' save: "Could not save settings: ...", then "Settings saved.".
inline const QString settings_save = QStringLiteral("settings save");
// Calculate metrics: what a run could not do as it ran (a result not
// cached), and why a click on it did nothing ("... nothing to run.").
inline const QString run = QStringLiteral("run");
// A notification service (its name, as the notes say it): Settings' Send
// test, and the run's notification to it.
QString notification(const QString& service);
// The run's notifications as a whole: those not sent for want of a setting
// (notification_problems), which name no single service.
inline const QString notifications = QStringLiteral("notifications");
}  // namespace note_from

// At the right of the status line: "Saving..." while an export is written,
// "Saved 2 files · Open folder" once it is (fading after a few seconds, with
// no window, sound or focus taken; "Saved 2 files · {note} · Open folder"
// where it says what the files were made by, fading as well), and "Not saved:
// {why} · Details" in the error color where it failed, kept until clicked.
class ExportIndicator : public QWidget {
    Q_OBJECT

public:
    explicit ExportIndicator(QWidget* parent = nullptr);

    // An export is being written; `why` its tooltip (what it waits for).
    void show_saving(const QString& why = {});
    // The same for an export begun before, which takes the place of another
    // one's outcome, but not of a failure: that has come since, and stays
    // until clicked.
    void go_on_saving();
    // How it went. With `begun_before` (as go_on_saving's), not over a
    // failure: said once that is clicked away.
    void show_outcome(const ExportOutcome& outcome, bool begun_before = false);
    // A line of what an action did, or why it did nothing:
    // - `done`: something done, shown as a save that went through is, its
    //   check in the good colour drawing the eye, fading ("Settings
    //   saved.", a line sent back to the graph);
    // - `info`: why a click did nothing, plain, fading ("...is already in
    //   Metric Graphs.", "...nothing to run.");
    // - `kept`: kept until clicked, for what must not be missed (the app to
    //   be restarted for a setting, a run's end);
    // - `failed`: in the failure colour with a cross, kept until clicked (a
    //   write that failed, a run with failed videos); `details`, where set,
    //   is its tooltip.
    // A `done` or `info` note doesn't replace a failure or a kept note, nor
    // a save under way; the others replace whatever is shown, a kept note
    // coming back once what took its place goes (a save said, a failure
    // clicked away), as an export's outcome and "Saving..." leave it too.
    // Except that a
    // note `from` a sender (note_from) replaces that sender's own failed or
    // kept note: a notification service's test that now works says so over
    // its earlier failure, and "Settings saved." over "Could not save
    // settings".
    enum class Note { done, info, kept, failed };
    void show_note(const QString& note, Note kind = Note::done, const QString& details = {},
                   const QString& from = {});
    // A kept note no longer true (a setting changed back): taken away, where
    // it is `note` that is shown.
    void dismiss_note(const QString& note);
    // A failed or kept note of `from`'s (note_from) taken away, where it is
    // shown: something it said went wrong has since gone right, with nothing
    // to say of its own (a run's notification sent).
    void dismiss_from(const QString& from);

    // For the tests: the text shown (rich text), and whether a failure is.
    QString text() const;
    bool failed() const { return failed_; }
    // Opens the folder, or shows the details (a link clicked): the whole
    // reason in a tooltip beside it, never a window.
    std::function<void(const QString& folder)> open_folder;
    std::function<void(const QString& error, const QString& details)> show_details;
    // Whether an export is still being made, asked when another's outcome
    // goes: "Saving..." again. None set: no.
    std::function<bool()> still_saving;

    // Hidden, its height but none of its width: the status line doesn't
    // move as it comes and goes, and the line on its left gets the room.
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void changeEvent(QEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;

private:
    void show_text();
    // Whether what is shown stays until clicked: a failure or a kept note.
    bool stays() const;
    // Whether a failed or kept note of `from`'s is shown (not an export's
    // failure, which is no sender's).
    bool shows_own(const QString& from) const;
    // A failure shown, clicked away.
    void dismiss_failure();
    // A kept note shown, about to give its place to another line: kept
    // behind it, to come back when that line goes.
    void keep_behind();
    // Nothing more to say of what is shown: what is behind it shown, an
    // outcome, "Saving..." or the kept note; else hidden.
    void go_idle();
    void say_saving(const QString& why);
    void fade();

    QLabel* label_ = nullptr;
    QTimer* fade_timer_ = nullptr;
    QGraphicsOpacityEffect* opacity_ = nullptr;
    QPropertyAnimation* fading_ = nullptr;
    enum class State { idle, saving, saved, failed, note, kept_note } state_ = State::idle;
    ExportOutcome outcome_;
    QString note_;
    QString note_from_;  // its sender (note_from), where it has one
    QString behind_;     // a kept note another line took the place of (keep_behind)
    std::vector<ExportOutcome> outcomes_behind_;  // to say after the failure shown (show_outcome)
    bool note_failed_ = false;  // the failure shown is a note's (show_note), not an export's
    bool note_done_ = false;    // the note shown is of something done: drawn with its check
    QString note_details_;
    QString saving_why_;
    bool dismiss_pending_ = false;  // a click to dismiss a failure, unless it was on a link
    bool failed_ = false;
};

}  // namespace vml::app

// Non-blocking status-bar outcome indicator (ExportIndicator) replacing modal "Export complete" /
// "Export failed" dialogs and transient action confirmations.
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

// Result of an export operation: written file paths, or error summary/details, plus optional note.
struct ExportOutcome {
    QStringList files;
    QString error;
    QString details;
    QString note{};
};

using ExportReport = std::function<void(const ExportOutcome&)>;

// Forwards `outcome` to `report` if non-empty (ignores cancelled saves).
void report_to(const ExportReport& report, const ExportOutcome& outcome);

// Atomically writes `bytes` to `path`; returns empty string on success or an error message.
QString write_export_file(const QString& path, std::string_view bytes);

// Encodes `image` in `format` (e.g. "PNG"); returns empty string on failure.
std::string image_bytes(const QImage& image, const char* format);

// Writes `image` to `path` using its extension format (defaults to PNG); returns error or empty.
QString write_image_file(const QString& path, const QImage& image);

// Invokes `write(path)` if `path` is non-empty and wraps the result in an ExportOutcome.
ExportOutcome save_as(const QString& path, const std::function<QString(const QString&)>& write);

QString could_not_write(const QString& path);
QString saved_text(const QStringList& files);
QString saved_folder(const QStringList& files);

// Sender tags for ExportIndicator::show_note so a newer note from the same sender supersedes its
// own earlier sticky failure or kept note.
namespace note_from {
inline const QString settings_save = QStringLiteral("settings save");
inline const QString run = QStringLiteral("run");
QString notification(const QString& service);
inline const QString notifications = QStringLiteral("notifications");
}  // namespace note_from

// Right-aligned status-bar widget showing transient "Saving..." / "Saved · Open folder" notices
// (auto-fading) and sticky failures/notes (dismissed by click or Esc).
class ExportIndicator : public QWidget {
    Q_OBJECT

public:
    explicit ExportIndicator(QWidget* parent = nullptr);

    // Displays "Saving..." (with optional tooltip `why`), replacing any prior notice.
    void show_saving(const QString& why = {});
    // Displays "Saving..." for an already-queued export without overwriting a newer failure.
    void resume_saving();
    // Displays an export outcome; if `begun_before` and a failure is active, queues it behind.
    void show_outcome(const ExportOutcome& outcome, bool begun_before = false);
    // Displays a status note:
    // - `done` / `info`: fades after a few seconds (does not displace sticky notes/failures unless
    //   from the same `from` sender);
    // - `kept` / `failed`: stays until dismissed by click or Esc (`kept` restores after transient
    //   saves/failures finish).
    enum class Note { done, info, kept, failed };
    void show_note(const QString& note, Note kind = Note::done, const QString& details = {},
                   const QString& from = {});
    void dismiss_note(const QString& note);
    void dismiss_from(const QString& from);

    QString text() const;
    bool failed() const { return failed_; }
    std::function<void(const QString& folder)> open_folder;
    std::function<void(const QString& error, const QString& details)> show_details;
    std::function<bool()> still_saving;

    // Retains height when hidden (preventing layout jitter) while releasing width to the status bar.
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void changeEvent(QEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;

private:
    void show_text();
    // True when the current notice stays visible until dismissed (a failure or kept note).
    bool is_sticky() const;
    // True when a sticky failure or kept note from `from` is currently displayed (excluding export failures).
    bool is_showing_from(const QString& from) const;
    // Dismisses the currently displayed sticky failure or kept note.
    void dismiss_failure();
    void cancel_dismissal();
    // Saves the currently displayed kept note so it can be restored after a temporary notice finishes.
    void stash_kept_note();
    // Advances to the next queued outcome, resumes "Saving…", restores a stashed kept note, or hides.
    void go_idle();
    void show_saving_state(const QString& why);
    void fade();

    QLabel* label_ = nullptr;
    QTimer* fade_timer_ = nullptr;
    QGraphicsOpacityEffect* opacity_ = nullptr;
    QPropertyAnimation* fading_ = nullptr;
    enum class State { idle, saving, saved, failed, note, kept_note } state_ = State::idle;
    ExportOutcome outcome_;
    QString note_;
    QString note_from_;  // Sender tag (note_from::*), if any
    struct Reminder {
        QString text;
        QString from;
    };
    Reminder stashed_note_;  // Kept note temporarily displaced by a newer notice (stash_kept_note)
    std::vector<ExportOutcome> queued_outcomes_;  // Outcomes queued behind an active failure (show_outcome)
    bool note_failed_ = false;  // True if the active failure came from show_note() rather than an export
    bool note_done_ = false;    // True if the active note represents a completion (renders a checkmark)
    QString note_details_;
    QString saving_why_;
    QTimer* dismissal_ = nullptr;  // defer until a link has had a chance to handle the click
    bool pressed_ = false;
    bool failed_ = false;
};

}  // namespace vml::app

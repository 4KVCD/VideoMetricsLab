// Background startup update check against GitHub Releases. Surfaces newer
// versions via the TitleButtons update badge and popup panel (update_panel.h);
// recommended/important updates also auto-open a non-modal UpdateNotice once.
// Runs on a detached thread so network or proxy delays never block window
// close or app exit.
#pragma once

#include <QObject>
#include <QPointer>
#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "vml/settings.h"
#include "vml/update_check.h"

class QFrame;
class QPushButton;

namespace vml::app {

class PopupPanel;
class TitleButtons;
class UpdateNotice;

class UpdateOffer : public QObject {
public:
    // Dependencies injected by MainWindow.
    struct Window {
        QWidget* widget;                         // parent for QObject and PopupPanel
        Settings& settings;                      // check_for_updates, skipped_update_version, opened_update_notice
        std::function<void()> settings_changed;  // persists Settings changes
        // Looked up lazily because TitleButtons is created after UpdateOffer.
        std::function<TitleButtons*()> badge;
        std::function<std::filesystem::path()> cache_folder;  // displayed in the panel
        // Returns false when a native video child window (Video Compare) would cover the notice.
        std::function<bool()> notice_seen;
        UpdateQuestion ask{};  // optional test stub for ask_for_releases()
    };

    explicit UpdateOffer(Window window);
    ~UpdateOffer() override;

    // Schedules a one-shot background GitHub release check after startup if enabled.
    void check();
    // Displays the update badge (unless skipped) and auto-opens UpdateNotice if warranted.
    void offer(const UpdateAdvice& advice);
    // Closes the auto-opened UpdateNotice if visible.
    void close_notice();
    // Accessors for open popup/notice (used by tests).
    PopupPanel* panel() const;
    UpdateNotice* notice() const;

private:
    // Shared cancellation/callback state between the detached worker and `this`.
    struct Asking;
    // Result returned from the background check thread.
    struct Answer {
        std::optional<UpdateAdvice> advice;
        std::string newest;
        std::string error;
    };
    void ask();
    static Answer answer_of(const Asking& asking);
    // Detaches from any in-flight check so its result is discarded without blocking.
    void stop_asking();
    void on_answer(const Answer& answer);
    // Toggles the update popup panel (or closes an open UpdateNotice).
    void badge_pressed();
    // Auto-opens UpdateNotice once per version and UpdateKind if unobstructed.
    void open_by_itself();
    // Populates `panel` with the offered update via fill_update_panel().
    QPushButton* fill(QFrame* panel);
    // Panel button handlers: open download URL, or skip this release version.
    void download(const Release& release) const;
    void skip(const Release& release);
    // Note explaining that saved scores and settings are stored separately.
    QString keeps_text() const;

    Window window_;
    std::shared_ptr<Asking> asking_;       // non-null while a check is in flight
    QPointer<PopupPanel> panel_;           // open badge PopupPanel, if any
    QPointer<UpdateNotice> notice_;        // open auto-shown UpdateNotice, if any
    QPointer<QWidget> hooked_badge_;       // badge button already connected to badge_pressed()
    std::optional<UpdateAdvice> offered_;  // update currently shown on the badge
};

}  // namespace vml::app

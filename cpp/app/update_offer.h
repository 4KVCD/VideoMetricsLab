// The update check: asks GitHub for its releases once, when the app starts,
// and offers the newest, if it is newer: as a badge among the title buttons,
// whose press opens a panel under it (update_panel.h). An update as any other
// can be skipped; one recommended or important (UpdateKind), as this version
// is many releases behind or has an important bug, has a yellow or red badge
// and opens once by itself (update_notice.h).
//
// The window, its close and the program's end wait for nothing of it,
// whatever the network does: finding the proxy alone can take many seconds
// on a poor one.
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
    // What the offer needs of its window.
    struct Window {
        QWidget* widget;  // the panel's parent, and this object's
        Settings& settings;  // check_for_updates, skipped_update_version, opened_update_notice
        std::function<void()> settings_changed;  // saves them (MainWindow::settings_changed)
        // The title buttons: asked at each use, as they are made after this.
        std::function<TitleButtons*()> badge;
        std::function<std::filesystem::path()> cache_folder;  // named in the panel
        // Whether a notice over the tab shown would be seen: Video Compare's
        // video, a native window, covers it.
        std::function<bool()> notice_seen;
        UpdateQuestion ask{};  // ask_for_releases' `send`: a stand-in for the tests
    };

    explicit UpdateOffer(Window window);
    ~UpdateOffer() override;

    // Asks GitHub for its releases on a thread of its own, once the event
    // loop runs, and gives up after update_check_timeout_seconds. Called
    // once, when the app starts: building a window never uses the network.
    void check();
    // Offers an update on the badge, unless the user chose to skip it.
    void offer(const UpdateAdvice& advice);
    // Closes the notice that opened by itself, if it is open.
    void close_notice();
    // The badge's panel while it is open, and the notice, for the tests.
    PopupPanel* panel() const;
    UpdateNotice* notice() const;

private:
    // What the thread that asks shares with this object, which may go first.
    struct Asking;
    // What it found: the update to offer, if there is one, and the newest
    // version there is; or why GitHub could not be asked.
    struct Answer {
        std::optional<UpdateAdvice> advice;
        std::string newest;
        std::string error;
    };
    void ask();
    static Answer answer_of(const Asking& asking);
    // From now on its answer is dropped. Never waits for the thread.
    void stop_asking();
    void on_answer(const Answer& answer);
    // The badge's press: opens the panel under it, or closes the notice.
    void badge_pressed();
    // The update offered, opened without a press; once for each version and
    // kind.
    void open_by_itself();
    // Fills `panel` with the update offered (fill_update_panel).
    QPushButton* fill(QFrame* panel);
    // What the panel's buttons do: Download opens the package, Skip forgets
    // this release until a newer one, Later only closes.
    void download(const Release& release) const;
    void skip(const Release& release);
    // That updating keeps the saved results and settings, and where they are.
    QString keeps_text() const;

    Window window_;
    std::shared_ptr<Asking> asking_;       // while GitHub is asked
    QPointer<PopupPanel> panel_;           // the badge's panel, while it is open
    QPointer<UpdateNotice> notice_;        // the notice, while it is open
    QPointer<QWidget> hooked_badge_;       // the badge whose press opens the panel (connected once)
    std::optional<UpdateAdvice> offered_;  // on the badge
};

}  // namespace vml::app

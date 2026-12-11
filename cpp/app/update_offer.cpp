#include "update_offer.h"

#include <QAbstractButton>
#include <QDesktopServices>
#include <QMetaObject>
#include <QPushButton>
#include <QTimer>
#include <QUrl>

#include <atomic>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "i18n.h"
#include "popup_panel.h"
#include "title_buttons.h"
#include "update_notice.h"
#include "update_panel.h"
#include "vml/app_log.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");  // the window's: the update check's lines are as they were

}  // namespace

struct UpdateOffer::Asking {
    std::mutex mutex;
    UpdateOffer* offer = nullptr;  // nullptr once its answer is wanted no more
    std::atomic<bool> stop = false;
    UpdateQuestion ask;
};

UpdateOffer::UpdateOffer(Window window) : QObject(window.widget), window_(std::move(window)) {}

UpdateOffer::~UpdateOffer() { stop_asking(); }

void UpdateOffer::check() {
    if (window_.settings.check_for_updates) {
        QTimer::singleShot(0, this, [this] { ask(); });
    }
}

void UpdateOffer::ask() {
    // Not Qt's network: it finds the proxy on the thread that asks, and the
    // app's end waits for its look-up of a name. And a thread let go of, not a
    // pool's, whose end is waited for.
    asking_ = std::make_shared<Asking>();
    asking_->offer = this;
    asking_->ask = window_.ask;
    try {
        std::thread([asking = asking_] {
            const Answer answer = answer_of(*asking);
            // Held while the call is queued, so that the offer cannot go in
            // between; one gone before the call comes takes it with it.
            const std::lock_guard lock(asking->mutex);
            if (UpdateOffer* offer = asking->offer) {
                QMetaObject::invokeMethod(offer, [offer, answer] { offer->on_answer(answer); }, Qt::QueuedConnection);
            }
        }).detach();
    } catch (const std::system_error& error) {  // no thread to be had
        on_answer({.advice = {}, .newest = {}, .error = error.what()});
        return;
    }
    // The question has the same limit, but a call it is in may not heed it.
    QTimer::singleShot(update_check_timeout_seconds * 1000, this,
                       [this] { on_answer({.advice = {}, .newest = {}, .error = "no answer in time"}); });
}

UpdateOffer::Answer UpdateOffer::answer_of(const Asking& asking) {
    Answer answer;
    try {
        const std::vector<Release> releases = ask_for_releases([&asking] { return asking.stop.load(); }, asking.ask);
        answer.advice = update_advice(releases, VML_VERSION);
        answer.newest = releases.front().version;
    } catch (const std::exception& error) {
        answer.error = error.what();
    }
    return answer;
}

void UpdateOffer::stop_asking() {
    if (asking_) {
        const std::lock_guard lock(asking_->mutex);
        asking_->offer = nullptr;
        asking_->stop = true;
    }
    asking_.reset();
}

void UpdateOffer::on_answer(const Answer& answer) {
    if (!asking_) {
        return;  // too late, or the time up after the answer
    }
    stop_asking();
    if (!answer.error.empty()) {
        logger.info("Update check: GitHub could not be asked (" + answer.error + ")");
    } else if (answer.advice) {
        logger.info("Update check: VideoMetricsLab " + answer.advice->offered().version +
                    " is available (this is " VML_VERSION ", " + std::to_string(answer.advice->missed.size()) +
                    " behind)");
        offer(*answer.advice);
    } else if (is_newer(answer.newest, VML_VERSION)) {
        logger.info("Update check: VideoMetricsLab " + answer.newest +
                    " is available, but not yet for this system (this is " VML_VERSION ")");
    } else {
        logger.info("Update check: VideoMetricsLab " VML_VERSION " is the latest release");
    }
}

void UpdateOffer::offer(const UpdateAdvice& advice) {
    // Nothing is shown for a release the user chose to skip, until updating
    // is recommended or important.
    if (advice.kind == UpdateKind::normal && advice.offered().version == window_.settings.skipped_update_version) {
        return;
    }
    offered_ = advice;
    TitleButtons* badge = window_.badge();
    badge->set_update(QString::fromStdString(advice.offered().version), advice.kind);
    // Opened on the badge's press, as Add/remove metrics' panel is on its
    // button's (popup_panel.h): connected once a badge.
    auto* button = qobject_cast<QAbstractButton*>(badge->update_button());
    if (button != nullptr && hooked_badge_ != button) {
        hooked_badge_ = button;
        PopupPanel::open_on_press(button, [this] { badge_pressed(); });
    }
    if (advice.kind != UpdateKind::normal) {
        open_by_itself();
    }
}

void UpdateOffer::open_by_itself() {
    QWidget* badge = window_.badge()->update_button();
    const std::string opened =
        offered_->offered().version + (offered_->kind == UpdateKind::important ? " important" : " recommended");
    // Where it may not now, it does at the next start.
    if (opened == window_.settings.opened_update_notice || !window_.notice_seen() || !UpdateNotice::may_open(badge)) {
        return;
    }
    notice_ = new UpdateNotice(badge);
    fill(notice_);
    notice_->setAccessibleDescription(update_reason(*offered_));
    notice_->open();
    window_.settings.opened_update_notice = opened;
    window_.settings_changed();
}

PopupPanel* UpdateOffer::panel() const { return panel_; }
UpdateNotice* UpdateOffer::notice() const { return notice_; }

void UpdateOffer::close_notice() {
    if (notice_ != nullptr) {
        notice_->close();
    }
}

void UpdateOffer::badge_pressed() {
    if (!offered_) {
        return;
    }
    if (notice_ != nullptr && notice_->isVisible()) {
        close_notice();  // as a press on a PopupPanel's button closes it
        return;
    }
    delete panel_;  // made again each time, for the update offered now
    panel_ = new PopupPanel(window_.widget);
    panel_->setAttribute(Qt::WA_DeleteOnClose);
    QPushButton* download_button = fill(panel_);
    panel_->open_under(window_.badge()->update_button());
    download_button->setFocus();
}

QPushButton* UpdateOffer::fill(QFrame* panel) {
    const Release& release = offered_->offered();
    panel->setAccessibleName(update_heading(offered_->kind));
    return fill_update_panel(panel, {.advice = *offered_, .keeps = keeps_text()},
                             {.download = [this, release] { download(release); },
                              .skip = [this, release] { skip(release); }});
}

QString UpdateOffer::keeps_text() const {
    return app::tr("Updating does not affect your saved results or settings: they are stored separately from "
                   "VideoMetricsLab, in {cache_dir} and {user_data_dir}.",
                   {{"cache_dir", text_of(window_.cache_folder())},
                    {"user_data_dir", text_of(Settings::file().parent_path())}});
}

void UpdateOffer::download(const Release& release) const {
    // This system's package itself, where the release names it.
    QDesktopServices::openUrl(QUrl(QString::fromStdString(release.download_url.value_or(release.page_url))));
}

void UpdateOffer::skip(const Release& release) {
    window_.settings.skipped_update_version = release.version;
    window_.settings_changed();
    offered_.reset();
    window_.badge()->set_update({});
}

}  // namespace vml::app

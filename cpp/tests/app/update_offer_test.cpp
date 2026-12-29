// The update offered in the window (update_offer.h), from made-up releases: nothing asks GitHub.
#include "update_offer.h"

#include <QAbstractButton>
#include <QApplication>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QTest>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "popup_panel.h"
#include "test_window.h"
#include "title_buttons.h"
#include "update_notice.h"

namespace vml::app {
namespace {

// What is offered to someone on `current`, the newest of `released` first.
UpdateAdvice advice_for(const std::string& current, const std::vector<std::string>& released) {
    const std::string page = "https://example.org/releases";
    std::vector<Release> releases;
    for (const std::string& version : released) {
        releases.push_back({version, page, "## v" + version + "\n\nv" + version + " adds a thing.\n\n### New\n", page});
    }
    return *update_advice(releases, current);
}

UpdateAdvice normal_advice() { return advice_for("2.5", {"3.2", "3.0", "2.6"}); }
UpdateAdvice recommended_advice() { return advice_for("2.5", {"3.2", "3.1", "3.0", "2.6"}); }
UpdateAdvice important_advice() { return advice_for("2.5", {"3.2", "3.1", "3.0", "2.6", "2.5.1"}); }

// A window with the title buttons and a line being typed in, which has the focus.
struct Window {
    QWidget window;
    TitleButtons* buttons = new TitleButtons;
    QLineEdit* typing = new QLineEdit;
    Settings settings;
    int saves = 0;
    bool video_compare_shown = false;
    UpdateOffer* offer = nullptr;

    explicit Window(UpdateQuestion ask = {}) {
        auto* layout = new QVBoxLayout(&window);
        layout->addWidget(buttons, 0, Qt::AlignRight);
        layout->addWidget(typing);
        layout->addStretch(1);
        window.resize(1000, 700);
        window.show();
        EXPECT_TRUE(activate(&window));
        typing->setFocus();
        offer = new UpdateOffer({&window, settings, [this] { ++saves; }, [this] { return buttons; },
                                 [] { return std::filesystem::path("saved results"); },
                                 [this] { return !video_compare_shown; }, std::move(ask)});
    }
    ~Window() { QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete); }
    // Offered at the next start: what opened before is gone.
    void offer_again(const UpdateAdvice& advice) {
        offer->close_notice();
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        offer->offer(advice);
    }
    QAbstractButton* badge() const { return qobject_cast<QAbstractButton*>(buttons->update_button()); }
};

// A recommended update opens by itself under its badge, once for each version, and leaves the focus where it was. It
// can't be skipped, and is offered to who skipped it before. A press on the badge closes it; the next opens the panel.
TEST(UpdateOffer, ARecommendedUpdateOpensByItselfOnce) {
    Window window;
    window.settings.skipped_update_version = "3.2";
    window.offer->offer(recommended_advice());
    EXPECT_EQ(window.badge()->text(), "Update recommended");
    UpdateNotice* notice = window.offer->notice();
    ASSERT_NE(notice, nullptr);
    QApplication::processEvents();  // the badge is laid out
    EXPECT_TRUE(notice->isVisible());
    EXPECT_TRUE(window.window.rect().contains(notice->geometry()));
    EXPECT_GE(notice->y(), window.badge()->mapTo(&window.window, QPoint(0, window.badge()->height())).y());
    EXPECT_EQ(QApplication::focusWidget(), window.typing);
    EXPECT_EQ(window.saves, 1);
    EXPECT_NE(button_saying(notice, "Download 3.2"), nullptr);
    EXPECT_NE(button_saying(notice, "Later"), nullptr);
    EXPECT_EQ(button_saying(notice, "Skip this version"), nullptr);
    EXPECT_EQ(notice->findChild<QLabel*>("updateReason")->text(),
              "Your version 2.5 is 4 versions behind. The latest is 3.2.");

    QTest::mouseClick(window.badge(), Qt::LeftButton);
    EXPECT_FALSE(notice->isVisible());
    EXPECT_EQ(window.offer->panel(), nullptr);
    window.offer_again(recommended_advice());
    EXPECT_EQ(window.offer->notice(), nullptr);
    EXPECT_EQ(window.saves, 1);
    QTest::mousePress(window.badge(), Qt::LeftButton);
    ASSERT_NE(window.offer->panel(), nullptr);
    EXPECT_TRUE(window.offer->panel()->isVisible());
    button_saying(window.offer->panel(), "Later")->click();
    EXPECT_TRUE(window.badge()->isVisible());
}

// An important update opens once too, also where the same version was offered as a recommended one before. Its words
// name the release that fixed the bug, and the one offered where that is a newer one. A release without notes is listed
// by its version alone.
TEST(UpdateOffer, AnImportantUpdateOpensOnceAfterARecommendedOne) {
    Window window;
    window.offer->offer(recommended_advice());
    window.offer_again(important_advice());
    EXPECT_EQ(window.badge()->text(), "Important update");
    ASSERT_NE(window.offer->notice(), nullptr);
    EXPECT_EQ(button_saying(window.offer->notice(), "Skip this version"), nullptr);
    EXPECT_EQ(window.offer->notice()->findChild<QLabel*>("updateReason")->text(),
              "Your version 2.5 has an important bug, fixed since 2.5.1. Update now to 3.2, the latest.");
    window.offer_again(important_advice());
    EXPECT_EQ(window.offer->notice(), nullptr);
    UpdateAdvice without_notes = advice_for("3.1", {"3.1.1"});
    without_notes.missed.front().notes.clear();
    window.offer_again(without_notes);
    ASSERT_NE(window.offer->notice(), nullptr);
    EXPECT_EQ(window.offer->notice()->findChild<QLabel*>("updateReason")->text(),
              "Version 3.1.1 fixes an important bug in your version 3.1. Update now.");
    const auto* missed = window.offer->notice()->findChild<QWidget*>("updateNotes");
    EXPECT_GE(missed->parentWidget()->height(), missed->sizeHint().height());  // all of it seen
}

// Esc closes the notice once the focus is in it, as it does a popup, and the focus is then where it was.
TEST(UpdateOffer, EscClosesTheNoticeAndGivesTheFocusBack) {
    Window window;
    window.offer->offer(recommended_advice());
    UpdateNotice* notice = window.offer->notice();
    ASSERT_NE(notice, nullptr);
    QTest::keyClick(window.typing, Qt::Key_Escape);
    EXPECT_TRUE(notice->isVisible());
    QPushButton* later = button_saying(notice, "Later");
    later->setFocus();
    QTest::keyClick(later, Qt::Key_Escape);
    EXPECT_FALSE(notice->isVisible());
    EXPECT_EQ(QApplication::focusWidget(), window.typing);
}

// Under a popup or Video Compare's video the notice would not be seen: it waits for the next start, the badge does not.
TEST(UpdateOffer, ANoticeThatWouldNotBeSeenWaits) {
    Window window;
    PopupPanel popup(&window.window);
    popup.open_under(window.typing);
    window.offer->offer(recommended_advice());
    EXPECT_EQ(window.offer->notice(), nullptr);
    popup.close();
    window.video_compare_shown = true;
    window.offer->offer(recommended_advice());
    EXPECT_EQ(window.offer->notice(), nullptr);
    EXPECT_EQ(window.settings.opened_update_notice, "");
    EXPECT_TRUE(window.badge()->isVisible());
}

// The check asks GitHub on a thread of its own once the event loop runs, and offers what it finds.
TEST(UpdateOffer, TheCheckOffersWhatGitHubLists) {
    const auto list = [window_thread = std::this_thread::get_id()](const platform::HttpRequest& request,
                                                                  const std::function<bool()>&) {
        EXPECT_EQ(request.url, releases_url);
        EXPECT_NE(std::this_thread::get_id(), window_thread);
        platform::HttpResponse response;
        response.status = 200;
        response.body = R"([{"tag_name": "v999.0", "assets": [
            {"name": "VideoMetricsLab-windows.zip", "browser_download_url": "https://example.org/windows"},
            {"name": "VideoMetricsLab-macos-arm64.zip", "browser_download_url": "https://example.org/mac"}]}])";
        return response;
    };
    Window window(list);
    window.offer->check();
    EXPECT_TRUE(QTest::qWaitFor([&window] { return window.badge()->isVisible(); }));
    EXPECT_EQ(window.badge()->text(), "Update to 999.0");
}

// A question still in the network's hands (a proxy looked for, a name) holds up neither the window nor its end: the
// window goes while the question waits, here for what is done only after that.
TEST(UpdateOffer, TheWindowsEndDoesNotWaitForTheCheck) {
    struct Network {
        std::promise<bool> asked;
        std::promise<void> answer;
        std::promise<bool> told_to_stop;
    };
    const auto ready = [](std::future<bool>& event) {
        return QTest::qWaitFor([&event] {
            return event.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        });
    };
    const auto network = std::make_shared<Network>();
    auto asked = network->asked.get_future();
    auto told_to_stop = network->told_to_stop.get_future();
    bool started = false;
    {
        Window window([network](const platform::HttpRequest&, const std::function<bool()>& stop) {
            network->asked.set_value(stop());
            network->answer.get_future().wait();
            network->told_to_stop.set_value(stop());
            return platform::HttpResponse{};
        });
        window.offer->check();
        started = ready(asked);
    }
    network->answer.set_value();  // Release even a late worker before any fatal assertion.
    ASSERT_TRUE(started);
    EXPECT_FALSE(asked.get());
    ASSERT_TRUE(ready(told_to_stop));
    EXPECT_TRUE(told_to_stop.get());
}

// Any other update is a badge with the version, whose panel can skip it.
TEST(UpdateOffer, AnUpdateUpToThreeBehindOnlyShowsItsBadge) {
    Window window;
    window.offer->offer(normal_advice());
    EXPECT_EQ(window.badge()->text(), "Update to 3.2");
    EXPECT_EQ(window.offer->notice(), nullptr);
    QTest::mousePress(window.badge(), Qt::LeftButton);
    ASSERT_NE(window.offer->panel(), nullptr);
    QPushButton* skip = button_saying(window.offer->panel(), "Skip this version");
    ASSERT_NE(skip, nullptr);
    skip->click();
    EXPECT_EQ(window.settings.skipped_update_version, "3.2");
    EXPECT_FALSE(window.badge()->isVisible());
    window.offer->offer(normal_advice());  // the next start
    EXPECT_FALSE(window.badge()->isVisible());
}

}  // namespace
}  // namespace vml::app

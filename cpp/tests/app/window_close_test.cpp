// Closing the window (MainWindow::closeEvent): with the Settings tab never
// opened, whose panel is built only when first wanted (settings_panel()), so
// the close has none to save a pending edit of; and with no run, held by
// slow work. And where the window opens again: inside the screen.
#include <QApplication>
#include <QTest>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "i18n.h"
#include "label_widgets.h"
#include "main_window.h"
#include "remembered_videos.h"
#include "settings_panel.h"
#include "test_window.h"
#include "vml/comparison_run.h"
#include "vml/settings.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Ignore cancellation until the test releases the worker. On an early return
// destroying the promise also wakes wait(), so teardown cannot strand the task.
std::promise<void> hold_close(BackgroundTasks& tasks, TaskPool& pool) {
    auto started = std::make_shared<std::promise<void>>();
    const auto ready = started->get_future();
    std::promise<void> release;
    const auto done = release.get_future().share();
    tasks.run(pool, TaskPool::When::now, [started, done](const BackgroundTasks::Post&, const CancelToken&) {
        started->set_value();
        done.wait();
    });
    EXPECT_EQ(ready.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    return release;
}

}  // namespace

class WindowClose : public WindowTest {
protected:
    static void SetUpTestSuite() {
        Settings settings = Settings::load();
        settings.remember_window_size = false;
        settings.remember_videos = false;
        make_window(settings);
    }
};

// A close with no run hides the window at once; work still going after the
// limit (a read on a slow share that does not stop when told) shows it
// again with "Finishing up", rather than leave a process with no window.
// The window's clock is a fake one, moved by the test.
class WindowCloseUnseen : public WindowClose {
protected:
    static void SetUpTestSuite() {
        WindowClose::SetUpTestSuite();
        now_ = 1000.0;
        window_->clock_ = [] { return now_; };
    }
    static auto start_slow_work() { return hold_close(window_->tasks_, window_->session_.work()); }
    static void close_pass() { window_->close_when_idle(); }
    static QString held() { return window_->status_label_->full_text(); }  // what the status line says
    static bool busy() { return window_->tasks_.busy(); }
    // A reference and a ticked test video, both read, asking for PSNR alone
    // (no GPU check to wait for), and the next run faked (nothing scored).
    static void ready_to_run() {
        VideoInfo reference;
        reference.path = "C:/clips/reference.mkv";
        reference.width = 640;
        reference.height = 360;
        reference.fps = 30;
        reference.codec_name = "h264";
        window_->rows_.set_reference(reference);
        VideoInfo test = reference;
        test.path = "C:/clips/crf20.mkv";
        const auto video = add_psnr_row(test.path);
        const int row = window_->rows_.index_of(video.get()).value();
        window_->set_row_info(row, test);
        window_->videos_->set_checked(row, true);
        window_->run_controller_->fake_run() = FakeRun::endless;
        window_->settings_.use_cache = false;
    }
    static void click_run() { window_->run_button_->click(); }
    static inline double now_;
};

// Remember last open videos on: a close while they are still being
// reopened or read keeps them.
class WindowCloseRemembered : public WindowTest {
protected:
    static void SetUpTestSuite() {
        Settings settings = Settings::load();
        settings.remember_window_size = false;
        settings.remember_window_position = false;
        settings.remember_videos = false;  // none looked for: the test sets the look-up as under way
        make_window(settings);
        window_->settings_.remember_videos = true;
    }
    static void store_with_reference_read(const char* path) {
        ReadAnswers pending;
        window_->read_batches_.start({QString::fromUtf8(path)}, {}, window_->read_progress(), [&](ReadAnswers replies) {
            pending = std::move(replies);
            return nullptr;
        }, [] {});
        window_->remembered_->store();
        window_->read_batches_.cancel_reference();
        pending.finished();
    }
    static void close_while_looked_for() {
        window_->remembered_->restoring_ = true;  // as restore leaves it until its thread answers
        window_->close();
    }
    static Settings& settings() { return window_->settings_; }
    static auto start_slow_work() { return hold_close(window_->tasks_, window_->session_.work()); }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static void look_up_answers() { window_->remembered_->reopen({}, {}); }  // none of them found in time
    static void close_pass() { window_->close_when_idle(); }
    static bool busy() { return window_->tasks_.busy(); }
};

// The same with a window of its own, closed while slow work holds it up.
class WindowCloseRememberedHeld : public WindowCloseRemembered {};

// A: the remembered videos still being looked for (a share slow to answer),
// the window empty meanwhile: closed, they were saved as none. B: a
// reference still being read is remembered, not left out.
TEST_F(WindowCloseRemembered, ClosingAsTheVideosAreReopenedKeepsThem) {
    store_with_reference_read("Y:/clips/other.mkv");
    EXPECT_EQ(settings().remembered_reference, "Y:/clips/other.mkv");
    settings().remembered_reference = "Y:/clips/reference.mkv";
    settings().remembered_tests = {"Y:/clips/crf20.mkv", "Y:/clips/crf22.mkv"};

    close_while_looked_for();
    QTRY_VERIFY_WITH_TIMEOUT(!window_->isVisible(), 10000);
    EXPECT_EQ(settings().remembered_reference, "Y:/clips/reference.mkv");
    EXPECT_EQ(settings().remembered_tests, (std::vector<std::string>{"Y:/clips/crf20.mkv", "Y:/clips/crf22.mkv"}));
}

// The look-up answering while the close is held up (by slow work here):
// the next pass of the close saved both lists as none.
TEST_F(WindowCloseRememberedHeld, TheLookUpAnsweringDuringAHeldCloseKeepsThem) {
    settings().remembered_reference = "Y:/clips/reference.mkv";
    settings().remembered_tests = {"Y:/clips/crf20.mkv"};
    auto release = start_slow_work();
    close_while_looked_for();
    ASSERT_TRUE(window_->isVisible());  // held

    look_up_answers();
    release.set_value();
    QTRY_VERIFY_WITH_TIMEOUT(!busy(), 10000);  // the task's end, handed to this thread
    close_pass();  // the next pass, without waiting for its timer
    EXPECT_FALSE(window_->isVisible());
    EXPECT_EQ(settings().remembered_reference, "Y:/clips/reference.mkv");
    EXPECT_EQ(settings().remembered_tests, std::vector<std::string>{"Y:/clips/crf20.mkv"});
}

// With a window of its own: settings changed just before a close that can't
// save them (here a damaged file no copy can be kept of) were lost unsaid.
class WindowCloseUnsaved : public WindowCloseRemembered {};

TEST_F(WindowCloseUnsaved, SaysThatSettingsCouldNotBeSaved) {
    const std::filesystem::path file = Settings::file();
    const std::filesystem::path no_copy = file.parent_path() / "settings.json.unreadable";
    std::ofstream(file, std::ios::binary) << "null";
    std::filesystem::create_directory(no_copy);
    std::vector<Message> said;
    dialogs().message = [&said](const Message& message) {
        said.push_back(message);
        return MessageAnswer{};
    };
    settings().graph_worst_frames = 37;
    window_->close();
    QTRY_VERIFY_WITH_TIMEOUT(!window_->isVisible(), 10000);
    std::filesystem::remove(no_copy);
    ASSERT_EQ(said.size(), 1u);
    EXPECT_EQ(said[0].headline, "Could not save settings: settings.json could not be read");
}

namespace {

TEST_F(WindowClose, ClosesWithSettingsNeverOpened) {
    ASSERT_EQ(window_->findChild<SettingsPanel*>(), nullptr);  // Settings not built

    window_->close();  // closes once any startup work has stopped (close_when_idle)
    QTRY_VERIFY_WITH_TIMEOUT(!window_->isVisible(), 10000);
    EXPECT_EQ(window_->findChild<SettingsPanel*>(), nullptr);  // not built just to close
}

TEST_F(WindowCloseUnseen, ShownAgainWhenSlowWorkOutlastsTheLimit) {
    auto release = start_slow_work();
    window_->close();
    ASSERT_TRUE(window_->isVisible());
    EXPECT_EQ(window_->windowOpacity(), 0.0);  // nothing to say yet: unseen

    now_ += 0.9;  // each pass still busy: the limit counts from the close, not the last pass
    close_pass();
    EXPECT_EQ(window_->windowOpacity(), 0.0);
    now_ += 0.2;
    close_pass();
    EXPECT_EQ(window_->windowOpacity(), 1.0);
    EXPECT_EQ(held(), app::tr("Finishing up; the window will close automatically."));

    release.set_value();
    QTRY_VERIFY_WITH_TIMEOUT(!busy(), 10000);  // the task's end, handed to this thread
    close_pass();  // the next pass, without waiting for its timer
    EXPECT_FALSE(window_->isVisible());
}

// With a window of its own: Calculate metrics (or F5) reaching the window
// while its close is held starts no run. The close cancels only the run
// there is as it begins: a run started later was waited for to its end.
class WindowCloseUnseenAskedToRun : public WindowCloseUnseen {};

TEST_F(WindowCloseUnseenAskedToRun, NoRunStartsWhileTheWindowCloses) {
    ready_to_run();
    auto release = start_slow_work();
    window_->close();
    ASSERT_TRUE(window_->isVisible());  // held

    click_run();
    EXPECT_FALSE(run_started());

    release.set_value();
    QTRY_VERIFY_WITH_TIMEOUT(!busy(), 10000);
    close_pass();
    EXPECT_FALSE(window_->isVisible());
}

// A window from a place or size remembered on its own (the other not):
// fitted inside the screen's room, so it never opens partly off it.
TEST(WindowPlace, FitsInsideTheScreen) {
    const QRect room(0, 0, 1920, 1040);  // a 1080p screen less its taskbar
    const QRect inside(200, 120, 1440, 900);
    EXPECT_EQ(fit_inside(inside, room), inside);  // already inside: unchanged
    // Closed near the right edge, opened at a larger default size: moved in.
    EXPECT_EQ(fit_inside(QRect(1500, 100, 1440, 900), room), QRect(480, 100, 1440, 900));
    // A size from a larger screen, centred: made the room's size first.
    EXPECT_EQ(fit_inside(QRect(-320, -200, 2560, 1440), room), room);
    // On a second screen left of the main one, with its own origin.
    const QRect left(-2560, 0, 2560, 1400);
    EXPECT_EQ(fit_inside(QRect(-300, 50, 1440, 900), left), QRect(-1440, 50, 1440, 900));
}

}  // namespace
}  // namespace vml::app

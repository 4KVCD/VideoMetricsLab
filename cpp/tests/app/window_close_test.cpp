// Closing the window (MainWindow::closeEvent): with the Settings tab never
// opened, whose panel is built only when first wanted (settings_panel()), so
// the close has none to save a pending edit of; and with no run, held by
// slow work.
#include <QApplication>
#include <QTest>

#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "i18n.h"
#include "main_window.h"
#include "settings_panel.h"
#include "test_session.h"

namespace vml::app {

// A close with no run hides the window at once; work still going after the
// limit (a read on a slow share that does not stop when told) shows it
// again with "Finishing up", rather than leave a process with no window.
// The window's clock is a fake one, moved by the test.
class WindowCloseUnseen : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        Settings settings = Settings::load();
        settings.remember_window_size = false;
        settings.remember_videos = false;
        window_ = new MainWindow(settings, test_session());
        window_->show();
        QApplication::processEvents();
        window_->clock_ = [] { return now_; };
    }
    static void TearDownTestSuite() {
        released_ = true;  // a failed test's task ends too
        delete window_;
        window_ = nullptr;
    }
    // A task that runs until released, cancelled or not.
    static void start_slow_work() {
        window_->tasks_.run(window_->session_.work(), TaskPool::When::now,
                            [](const BackgroundTasks::Post&, const CancelToken&) {
                                started_ = true;
                                while (!released_) {
                                    std::this_thread::yield();
                                }
                            });
        while (!started_) {
            std::this_thread::yield();
        }
    }
    static void close_pass() { window_->close_when_idle(); }
    static QString held() { return window_->run_hold_message_; }
    static bool busy() { return window_->tasks_.busy(); }
    static MainWindow* window_;
    static double now_;
    static std::atomic<bool> started_;
    static std::atomic<bool> released_;
};

MainWindow* WindowCloseUnseen::window_ = nullptr;
double WindowCloseUnseen::now_ = 1000.0;
std::atomic<bool> WindowCloseUnseen::started_ = false;
std::atomic<bool> WindowCloseUnseen::released_ = false;

namespace {

// The window built once, outside the test's time, as the other window
// tests build theirs.
class WindowClose : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        Settings settings = Settings::load();
        // Nothing written to the tests' profile, which the other windows load.
        settings.remember_window_size = false;
        settings.remember_videos = false;
        window_ = new MainWindow(settings, test_session());
        window_->show();
        QApplication::processEvents();
    }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
    }
    static MainWindow* window_;
};

MainWindow* WindowClose::window_ = nullptr;

TEST_F(WindowClose, ClosesWithSettingsNeverOpened) {
    ASSERT_EQ(window_->findChild<SettingsPanel*>(), nullptr);  // Settings not built

    window_->close();  // closes once any startup work has stopped (close_when_idle)
    QTRY_VERIFY_WITH_TIMEOUT(!window_->isVisible(), 10000);
    EXPECT_EQ(window_->findChild<SettingsPanel*>(), nullptr);  // not built just to close
}

TEST_F(WindowCloseUnseen, ShownAgainWhenSlowWorkOutlastsTheLimit) {
    start_slow_work();
    window_->close();
    ASSERT_TRUE(window_->isVisible());
    EXPECT_EQ(window_->windowOpacity(), 0.0);  // nothing to say yet: unseen

    now_ += 0.9;  // each pass still busy: the limit counts from the close, not the last pass
    close_pass();
    EXPECT_EQ(window_->windowOpacity(), 0.0);
    now_ += 0.2;
    close_pass();
    EXPECT_EQ(window_->windowOpacity(), 1.0);
    EXPECT_EQ(held(), app::tr("Finishing up; the window will close on its own."));

    released_ = true;
    QTRY_VERIFY_WITH_TIMEOUT(!busy(), 10000);  // the task's end, handed to this thread
    close_pass();  // the next pass, without waiting for its timer
    EXPECT_FALSE(window_->isVisible());
}

}  // namespace
}  // namespace vml::app

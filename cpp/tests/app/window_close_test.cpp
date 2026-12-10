// Closing the window (MainWindow::closeEvent): with the Settings tab never
// opened, whose panel is built only when first wanted (settings_panel()), so
// the close has none to save a pending edit of; and with no run, held by
// slow work. And where the window opens again: inside the screen.
#include <QApplication>
#include <QTest>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <thread>

#include "i18n.h"
#include "label_widgets.h"
#include "main_window.h"
#include "remembered_videos.h"
#include "settings_panel.h"
#include "test_session.h"
#include "vml/comparison_run.h"
#include "vml/metrics.h"
#include "vml/settings.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Until the slow work runs: 30 s is only there so that a failure doesn't hang.
void wait_for_start(const std::atomic<bool>& started) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!started && std::chrono::steady_clock::now() < until) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(started.load()) << "the work never started";
}

}  // namespace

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
        wait_for_start(started_);
    }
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
        const int row = window_->add_table_row("C:/clips/crf20.mkv");
        VideoInfo test = reference;
        test.path = "C:/clips/crf20.mkv";
        window_->set_row_info(row, test);
        RowData& data = *window_->rows_[static_cast<std::size_t>(row)];
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                data.options.set_metric_enabled(metric.key, metric.key == "psnr");
            }
        }
        data.extra_metric_keys.clear();
        data.options.vmaf_on_gpu = false;
        data.options.gpu_decode = false;
        window_->videos_->set_checked(row, true);
        window_->fake_run_ = FakeRun::endless;
        window_->settings_.use_cache = false;
    }
    static void click_run() { window_->run_button_->click(); }
    static bool run_started() { return window_->run_ != nullptr; }
    static MainWindow* window_;
    static double now_;
    static std::atomic<bool> started_;
    static std::atomic<bool> released_;
};

MainWindow* WindowCloseUnseen::window_ = nullptr;
double WindowCloseUnseen::now_ = 1000.0;
std::atomic<bool> WindowCloseUnseen::started_ = false;
std::atomic<bool> WindowCloseUnseen::released_ = false;

// Remember last open videos on: a close while they are still being
// reopened or read keeps them. The window built outside the test's time;
// the settings file the close saves is put back as it was, for the other
// windows' tests.
class WindowCloseRemembered : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        std::ifstream file(Settings::file(), std::ios::binary);
        saved_ = file ? std::optional(std::string(std::istreambuf_iterator<char>(file), {})) : std::nullopt;
        Settings settings = Settings::load();
        settings.remember_window_size = false;
        settings.remember_window_position = false;
        settings.remember_videos = false;  // none looked for: the test sets the look-up as under way
        window_ = new MainWindow(settings, test_session());
        window_->show();
        QApplication::processEvents();
        window_->settings_.remember_videos = true;
    }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
        if (saved_) {
            std::ofstream(Settings::file(), std::ios::binary) << *saved_;
        } else {
            std::error_code ignored;
            std::filesystem::remove(Settings::file(), ignored);
        }
    }
    static void store_with_reference_read(const char* path) {
        window_->source_reading_ = std::filesystem::path(path);
        window_->remembered_->store();
        window_->source_reading_.reset();
    }
    static void close_while_looked_for() {
        window_->remembered_->restoring_ = true;  // as restore leaves it until its thread answers
        window_->close();
    }
    static Settings& settings() { return window_->settings_; }
    // A task that runs until released, which holds the close up.
    static void start_slow_work() {
        window_->tasks_.run(window_->session_.work(), TaskPool::When::now,
                            [](const BackgroundTasks::Post&, const CancelToken&) {
                                started_ = true;
                                while (!released_) {
                                    std::this_thread::yield();
                                }
                            });
        wait_for_start(started_);
    }
    static void look_up_answers() { window_->remembered_->reopen({}, {}); }  // none of them found in time
    static void close_pass() { window_->close_when_idle(); }
    static bool busy() { return window_->tasks_.busy(); }
    static MainWindow* window_;
    static std::optional<std::string> saved_;
    static std::atomic<bool> started_;
    static std::atomic<bool> released_;
};

MainWindow* WindowCloseRemembered::window_ = nullptr;
std::optional<std::string> WindowCloseRemembered::saved_;
std::atomic<bool> WindowCloseRemembered::started_ = false;
std::atomic<bool> WindowCloseRemembered::released_ = false;

// The same with a window of its own, closed while slow work holds it up.
class WindowCloseRememberedHeld : public WindowCloseRemembered {
protected:
    static void TearDownTestSuite() {
        released_ = true;  // a failed test's task ends too
        WindowCloseRemembered::TearDownTestSuite();
    }
};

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
    start_slow_work();
    close_while_looked_for();
    ASSERT_TRUE(window_->isVisible());  // held

    look_up_answers();
    released_ = true;
    QTRY_VERIFY_WITH_TIMEOUT(!busy(), 10000);  // the task's end, handed to this thread
    close_pass();  // the next pass, without waiting for its timer
    EXPECT_FALSE(window_->isVisible());
    EXPECT_EQ(settings().remembered_reference, "Y:/clips/reference.mkv");
    EXPECT_EQ(settings().remembered_tests, std::vector<std::string>{"Y:/clips/crf20.mkv"});
}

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

// With a window of its own: Calculate metrics (or F5) reaching the window
// while its close is held starts no run. The close cancels only the run
// there is as it begins: a run started later was waited for to its end.
class WindowCloseUnseenAskedToRun : public WindowCloseUnseen {};

TEST_F(WindowCloseUnseenAskedToRun, NoRunStartsWhileTheWindowCloses) {
    ready_to_run();
    started_ = false;
    released_ = false;  // the suite before ended its task
    start_slow_work();
    window_->close();
    ASSERT_TRUE(window_->isVisible());  // held

    click_run();
    EXPECT_FALSE(run_started());

    released_ = true;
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

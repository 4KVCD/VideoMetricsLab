// Closing the window (MainWindow::closeEvent) with the Settings tab never
// opened: its panel is built only when first wanted (settings_panel()), so
// the close has none to save a pending edit of.
#include <QApplication>
#include <QTest>

#include <gtest/gtest.h>

#include "main_window.h"
#include "settings_panel.h"
#include "test_session.h"

namespace vml::app {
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

}  // namespace
}  // namespace vml::app

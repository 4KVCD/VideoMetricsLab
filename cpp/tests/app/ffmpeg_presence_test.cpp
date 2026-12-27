// FFmpeg startup refusal, Locate cancellation and overlapping Settings checks.
#include "ffmpeg_presence.h"

#include <QApplication>
#include <QFrame>
#include <QFutureWatcher>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include <future>
#include <vector>

#include "empty_tools.h"
#include "test_window.h"

namespace vml::app {
namespace {

TEST(FfmpegPresence, CancellingLocateKeepsTheWarningUntilTheLatestFolderIsChecked) {
    auto status = tools_found().get();
    status.ffmpeg.version = {8};
    status.ffprobe.runnable = false;
    std::promise<ToolsStatus> startup;
    startup.set_value(status);

    QWidget window;
    Settings settings;
    Dialogs dialogs;
    const std::vector<GpuVendor> vendors;
    int checked = 0;
    FfmpegPresence ffmpeg({.window = window,
                           .settings = settings,
                           .session = test_session(),
                           .dialogs = dialogs,
                           .gpu_vendors = vendors,
                           .built_settings_panel = [] { return nullptr; },
                           .save_settings = [] { ADD_FAILURE() << "Cancelled Locate saved a folder"; },
                           .notify_done = [](const QString&) {},
                           .notify_info = [](const QString&) {},
                           .tools_checked = [&] { ++checked; }},
                          startup.get_future());
    ffmpeg.build_banner_row(new QVBoxLayout(&window));
    auto* banner = window.findChild<QFrame*>("ffmpegBanner");
    auto* text = window.findChild<QLabel*>("ffmpegBannerText");
    ASSERT_TRUE(banner && text);
    EXPECT_TRUE(banner->isHidden());
    EXPECT_FALSE(ffmpeg.check(false));
    EXPECT_FALSE(banner->isHidden());
    EXPECT_TRUE(text->text().contains("too old"));
    EXPECT_TRUE(text->text().contains("ffprobe"));
    bool asked = false;
    dialogs.open_program_at = [&](const QString&, const QString&, const QString&) {
        asked = true;
        return QString();
    };
    for (auto* button : window.findChildren<QPushButton*>()) {
        EXPECT_FALSE(button->isHidden());
        EXPECT_TRUE(text->text().contains("\"" + button->text() + "\""));
        if (button->text().startsWith("Locate")) {
            button->click();
        }
    }
    EXPECT_TRUE(asked);
    EXPECT_FALSE(banner->isHidden());
    EXPECT_FALSE(ffmpeg.checking());

    // Deliver the newer answer first. The late one must neither replace it nor notify twice.
    const auto latest = empty_tools("second");
    settings.ffmpeg_dir = platform::path_text(empty_tools("first"));
    ffmpeg.recheck();
    settings.ffmpeg_dir = platform::path_text(latest);
    ffmpeg.recheck();
    const auto checks = ffmpeg.findChildren<QFutureWatcherBase*>();
    ASSERT_EQ(checks.size(), 2);
    for (auto* check : {checks.last(), checks.first()}) {
        EXPECT_TRUE(ffmpeg.checking());
        EXPECT_EQ(checked, 0);
        check->waitForFinished();
        QApplication::sendPostedEvents(check);
        EXPECT_TRUE(uses_tools_in(ffmpeg.tools(), latest));
    }
    EXPECT_FALSE(ffmpeg.checking());
    EXPECT_EQ(checked, 1);
}

}  // namespace
}  // namespace vml::app

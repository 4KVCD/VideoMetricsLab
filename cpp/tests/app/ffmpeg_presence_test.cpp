// FFmpeg's presence (ffmpeg_presence.h) by itself, no window around it: the check of its programs, and the banner.
#include "ffmpeg_presence.h"

#include <QFrame>
#include <QLabel>
#include <QPushButton>
#include <QTest>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "empty_tools.h"
#include "test_session.h"
#include "vml/platform/blocking_calls.h"

namespace vml::app {
namespace {

// What FFmpeg's presence asks of its window, kept here.
struct PresenceRig {
    explicit PresenceRig(const std::filesystem::path& folder) {
        settings.ffmpeg_dir = platform::path_text(folder);
        ffmpeg.build_banner_row(new QVBoxLayout(&window));
        window.show();
    }

    QWidget window;
    Settings settings;
    Dialogs dialogs;
    std::vector<GpuVendor> gpu_vendors;
    int told = 0;  // Window::tools_checked
    FfmpegPresence ffmpeg{{.window = window,
                           .settings = settings,
                           .session = test_session(),
                           .dialogs = dialogs,
                           .gpu_vendors = gpu_vendors,
                           .built_settings_panel = [] { return nullptr; },
                           .save_settings_file = [] { return std::nullopt; },
                           .show_status = [](const QString&) {},
                           .notify_done = [](const QString&) {},
                           .notify_info = [](const QString&) {},
                           .tools_checked = [this] { ++told; }},
                          {}};
};

// Programs that do not run are said over the tabs, with the way out beside it.
TEST(FfmpegPresence, ProgramsThatDoNotRunAreSaidInTheBanner) {
    PresenceRig rig(empty_tools("first"));
    const auto* banner = rig.window.findChild<QFrame*>("ffmpegBanner");
    const auto* text = rig.window.findChild<QLabel*>("ffmpegBannerText");
    ASSERT_TRUE(banner != nullptr && text != nullptr);
    EXPECT_FALSE(banner->isVisible());
    EXPECT_FALSE(rig.ffmpeg.check(false));
    EXPECT_TRUE(uses_tools_in(rig.ffmpeg.tools(), empty_tools("first")));
    EXPECT_TRUE(banner->isVisible());
    EXPECT_FALSE(text->text().isEmpty());
    const QList<QPushButton*> ways_out = rig.window.findChildren<QPushButton*>();
    EXPECT_FALSE(ways_out.isEmpty());
    for (const QPushButton* button : ways_out) {
        EXPECT_TRUE(button->isVisible()) << button->text().toStdString();
        EXPECT_TRUE(text->text().contains("\"" + button->text() + "\"")) << text->text().toStdString();
    }
}

// A folder asked for while the check of the one before runs: the newer one's
// tools are used, whichever check ends first, none is left running, and the
// end of the last is told once. Nothing is waited for on the window's thread.
TEST(FfmpegPresence, TheFolderAskedForLastIsTheOneUsed) {
    const std::filesystem::path first = empty_tools("first");
    PresenceRig rig(empty_tools("second"));
    std::vector<std::string> blocked;
    platform::watch_blocking_calls(std::this_thread::get_id(),
                                   [&blocked](std::string_view what) { blocked.emplace_back(what); });
    rig.ffmpeg.recheck();
    rig.settings.ffmpeg_dir = platform::path_text(first);
    rig.ffmpeg.recheck();
    platform::watch_blocking_calls({}, {});
    EXPECT_EQ(blocked, std::vector<std::string>{});
    EXPECT_TRUE(rig.ffmpeg.checking());
    ASSERT_TRUE(QTest::qWaitFor([&rig] { return !rig.ffmpeg.checking(); }));
    EXPECT_TRUE(uses_tools_in(rig.ffmpeg.tools(), first));
    EXPECT_EQ(rig.told, 1);
}

}  // namespace
}  // namespace vml::app

// Saved Results' "Relocate files..." (relocate_dialog.h): what it says it did.
#include "relocate_dialog.h"

#include <QLabel>
#include <QLineEdit>
#include <QTest>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>

#include "test_videos.h"
#include "vml/analysis_request.h"
#include "vml/metric_cache.h"
#include "window_helpers.h"

namespace vml::app {
namespace {

// Three saved results found at the new folder; by Rewrite paths, one's file
// was written again and a run has taken another. One is rewritten, and the
// line says why each of the others was not (both were told as "could not be
// written (a file in use?)").
TEST(RelocateDialog, SaysWhyAResultWasLeftAsItIs) {
    const test::Folder folder;
    const std::filesystem::path before = folder / "old";
    const std::filesystem::path after = folder / "new";
    std::filesystem::create_directories(before);
    std::ofstream(before / "r.mkv") << "r";
    std::map<std::string, std::filesystem::path> saved;
    for (const char* name : {"moved", "changed", "locked"}) {
        const std::filesystem::path test = before / (std::string(name) + ".mkv");
        std::ofstream(test) << name;
        ComparisonResult result;
        result.source = before / "r.mkv";
        result.distorted = test;
        result.fps = 24.0;
        FrameMetricResult vmaf;
        vmaf.key = "vmaf";
        vmaf.frame = {0};
        vmaf.time = {0.0};
        vmaf.values = {90.0F};
        result.metric_results.add(std::move(vmaf));
        const AnalysisRequest request =
            analysis_request(VmafOptions{}, {"vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        saved[name] = store_result(folder / "cache", result.source, result.distorted, request.recipe, result, name,
                                   request.metrics);
    }
    std::filesystem::rename(before, after);  // moved, their times kept

    std::filesystem::path taken;  // by a run
    RelocateDialog dialog(nullptr, folder / "cache", {text_of(before)},
                          [&taken](const std::filesystem::path& used) { return used == taken; }, {});
    dialog.findChild<QLineEdit*>("relocateTo")->setText(text_of(after));
    dialog.preview();
    ASSERT_TRUE(QTest::qWaitFor([&dialog] { return dialog.plan().size() == 3; }, 30000));
    ASSERT_EQ(dialog.ticked(), std::vector<bool>(3, true));

    std::ofstream(after / "changed.mkv") << "written again since";
    taken = saved["locked"];
    dialog.rewrite();
    const auto* status = dialog.findChild<QLabel*>("relocateStatus");
    ASSERT_TRUE(QTest::qWaitFor([&dialog] { return dialog.plan().empty(); }, 30000));
    EXPECT_EQ(status->text(), "Rewrote 1 saved result. 1 left alone: a file at the new path changed since the preview. "
                              "1 left alone: a run saves its scores there.");
    EXPECT_EQ(dialog.rewritten(), 1);
}

}  // namespace
}  // namespace vml::app

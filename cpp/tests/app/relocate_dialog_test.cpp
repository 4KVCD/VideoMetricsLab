// Saved Results distinguishes a file changed since Preview from a newly locked result.
#include "relocate_dialog.h"

#include <QCoreApplication>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>

#include <gtest/gtest.h>

#include <filesystem>
#include <future>
#include <vector>

#include "saved_scores.h"
#include "vml/metric_cache.h"
#include "window_helpers.h"

namespace vml::app {
namespace {

TEST(RelocateDialog, SaysWhyAResultWasLeftAsItIs) {
    // The dialog edits paths in the context. No score archive is opened.
    const test::SavedScores saved(std::vector<std::string>{});
    // Only the reference is shared. Finish all three independent saves before moving the files.
    saved.folder.write("s.mp4", "s.mp4");
    auto save_moved = std::async(std::launch::async, [&] { return saved.save("old/moved.mkv"); });
    auto save_changed = std::async(std::launch::async, [&] { return saved.save("old/changed.mkv"); });
    const auto locked = saved.save("old/locked.mkv");
    const auto moved = save_moved.get();
    const auto changed = save_changed.get();
    std::filesystem::rename(saved.folder / "old", saved.folder / "new");

    bool running = false;
    RelocateDialog dialog(nullptr, saved.cache, {text_of(saved.folder / "old")},
                          [&](const auto& folder) { return running && folder == locked; }, {});
    const auto finish = [&] {
        for (auto* job : dialog.findChildren<QFutureWatcherBase*>()) {
            job->waitForFinished();
            QCoreApplication::sendPostedEvents(job);
        }
    };
    auto* to = dialog.findChild<QLineEdit*>("relocateTo");
    auto* rewrite = dialog.findChild<QPushButton*>("relocateRewrite");
    auto* status = dialog.findChild<QLabel*>("relocateStatus");
    ASSERT_TRUE(to && rewrite && status);
    EXPECT_FALSE(rewrite->isEnabled());
    to->setText(text_of(saved.folder / "new"));
    dialog.preview();
    finish();
    ASSERT_EQ(dialog.ticked(), std::vector<bool>(3, true));
    saved.folder.write("new/changed.mkv", "different size");
    running = true;
    rewrite->click();
    finish();
    EXPECT_EQ(status->text(), "Rewrote 1 saved result. 1 left alone: a file at the new path changed since the preview. "
                              "1 left alone: a run saves its scores there.");
    EXPECT_EQ(dialog.rewritten(), 1);
    EXPECT_FALSE(rewrite->isEnabled());
    EXPECT_TRUE(dialog.plan().empty());

    const auto check_path = [&](const auto& folder, const char* expected) {
        SCOPED_TRACE(expected);
        const auto context = saved_comparison(folder);
        ASSERT_TRUE(context);
        EXPECT_EQ(context->first.distorted, saved.folder / expected);
    };
    check_path(moved, "new/moved.mkv");
    check_path(changed, "old/changed.mkv");
    check_path(locked, "old/locked.mkv");
}

}  // namespace
}  // namespace vml::app

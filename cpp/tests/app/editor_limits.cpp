// Limits shared by graph archives, Qt frame editors and translated counts.
#include <QSpinBox>
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "fake_hosts.h"
#include "graph_bundle.h"
#include "i18n.h"
#include "options_panel.h"
#include "test_data.h"
#include "test_session.h"
#include "widgets.h"

namespace vml::app {
namespace {

TEST(GraphBundle, GeneratedNumbersSkipEvenLaterVideoNames) {
    const std::vector<BundleVideo> videos{{nullptr, {}, "mix/A.mp4"}, {nullptr, {}, "mix/A.mkv"},
                                          {nullptr, {}, "mix/A (mix) 2.mov"}};
    EXPECT_EQ(bundle_names(videos), (std::vector<QString>{"A (mix)", "A (mix) 3", "A (mix) 2"}));
}

TEST(GraphBundle, OnlyMultipleVideosReserveTheCombinedGraphName) {
    const QString together = app::tr("All test videos");
    const BundleVideo first{nullptr, together, "clip.mov"};
    EXPECT_EQ(bundle_names({first}), (std::vector<QString>{together}));
    EXPECT_EQ(bundle_names({first, {nullptr, together + " 2", "other.mov"}}),
              (std::vector<QString>{together + " 3", together + " 2"}));
}

TEST(I18n, MinimumSignedCountUsesItsMagnitudeForArabicPlurals) {
    // 9223372036854775808 ends in 08, in the Arabic 3–10 group.
    EXPECT_EQ(plural_index("ar", std::numeric_limits<long long>::min()), 3);
}

TEST(OptionsPanel, AnInclusiveLastFrameAtTheSpinLimitSurvivesRoundTrip) {
    OptionsPanel panel({});
    VmafOptions frames;
    frames.range_unit = RangeUnit::frames;
    panel.show_options(frames, {frames});
    const int last = panel.range_last_spin->maximum();
    panel.range_last_spin->setValue(last);
    const auto read = panel.read_options();
    EXPECT_EQ(read.range_end, last + 1LL);
    panel.range_last_spin->setValue(-1);
    panel.show_options(read, {read});
    EXPECT_EQ(panel.range_last_spin->value(), last);

    frames.range_start = std::numeric_limits<int>::max() + 12LL;
    frames.range_end = frames.range_start + 20;
    panel.show_options(frames, {frames});
    EXPECT_EQ(panel.range_first_spin->value(), panel.range_first_spin->maximum());
    EXPECT_EQ(panel.range_last_spin->value(), last);
}

TEST(FrameCompare, LongVideosHaveTheSameLastReachableFrameInBothControlsAndOpenAt) {
    const int last = std::numeric_limits<int>::max();
    FrameComparison pair;
    pair.fps = 60;
    pair.frame_count = last + 50LL;
    pair.source_info = test::video(640, 360, "source.mkv");
    pair.distorted_info = test::video(640, 360, "test.mkv");
    for (auto* info : {&pair.source_info, &pair.distorted_info}) {
        info->fps = pair.fps;
        info->nb_frames = pair.frame_count;
    }
    FakeFrameCompareHost host;
    host.ffmpeg_path.clear();
    FrameComparePanel panel(PreviewColorMode::unmanaged, 1, test_session().work(), host);
    panel.set_runs({{"long", "Long", pair, nullptr, "long"}});
    ASSERT_EQ(panel.last_frame(), last);
    EXPECT_EQ(panel.open_at("long", last + 1LL), FrameComparePanel::OpenAt::past_end);
    panel.set_frame(last + 1LL);
    EXPECT_EQ(panel.frame_spin->value(), last);
    EXPECT_EQ(panel.timeline->value(), last);
}

}  // namespace
}  // namespace vml::app

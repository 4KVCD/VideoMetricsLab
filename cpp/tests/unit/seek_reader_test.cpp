#include <gtest/gtest.h>

#include <algorithm>
#include <array>

#include "test_scopes.h"
#include "vml/range_seek_proof.h"
#include "vml/temp_files.h"

namespace vml {
namespace {

class ContainerClock : public ::testing::Test {
protected:
    void prove(const char* name, GridReach reach) {
        info.path = folder.path() / name;
        info.codec_name = plan.codec = "prores";
        info.start_offset = 0.375;
        info.fps = 2;
        info.duration = 45;
        test::write_fixture(info.path, "temporary file identity");
        plan_range_seek(plan, info, 75, VML_REPLY_TOOL, VML_REPLY_TOOL, {}, reach);
    }

    TempFolder folder = TempFolder::make<std::runtime_error>("grid-", "Cannot create proof folder");
    VideoInfo info;
    DecodePlan plan;
};

TEST_F(ContainerClock, CountAndEndpointProofSubtractsTheTrackOriginFromTheLanding) {
    prove("clock-grid.mov", GridReach::whole_file);
    ASSERT_TRUE(plan.seek);
    EXPECT_EQ(plan.seek->first_pts, 375);
    EXPECT_EQ(plan.seek->landed, 72);
}

TEST_F(ContainerClock, RepeatedPresentationTimeDisqualifiesAnOtherwiseMonotonePacketRun) {
    prove("clock-gap.mov", GridReach::to_the_range);
    EXPECT_FALSE(plan.seek);
    const auto proofs = range_proofs_of({info.path});
    ASSERT_EQ(proofs.grids.size(), 1u);
    EXPECT_FALSE(proofs.grids.front().grid);
    EXPECT_TRUE(proofs.landings.empty());
}

TEST_F(ContainerClock, PrefixProofCanBeReusedWithoutOpeningEitherReaderAgain) {
    prove("clock-prefix.mov", GridReach::to_the_range);
    ASSERT_TRUE(plan.seek);
    const auto original = plan.seek;
    plan.seek.reset();
    plan_range_seek(plan, info, 75, "missing-tool", "missing-tool", {});
    EXPECT_EQ(plan.seek, original);
}
}  // namespace
}  // namespace vml

// How the window names what calculates a metric (vship_names.h), in the Options
// panel's choices, the mark of a cell whose score another Vship made, and its
// tooltip's word.
#include <gtest/gtest.h>

#include "vship_names.h"

namespace vml::app {
namespace {

TEST(VshipNames, EachDeviceHasAShortName) {
    QStringList names;
    for (const MetricDevice device : metric_devices) {
        names += metric_device_name(device);
    }
    EXPECT_EQ(names.join(", "), QStringLiteral("GPU, CPU, Vship Vulkan, Vship HIP, Vship CUDA"));
}

// Square brackets say which build made a score; parentheses already say where
// it was calculated ("(CPU)").
TEST(VshipNames, AScoreOfTheOtherBuildIsMarkedInBrackets) {
    EXPECT_EQ(vship_build_mark(VshipBuild::stock), QStringLiteral(" [Vship]"));
    EXPECT_EQ(vship_build_mark(VshipBuild::fast), QStringLiteral(" [GPU]"));
    EXPECT_EQ(other_vship_build_note(VshipBuild::stock, VshipBuild::fast),
              QStringLiteral("\n\nCalculated with Vship Vulkan, not with this video's GPU; their scores differ "
                             "slightly, so the next run calculates it again with GPU."));
}

}  // namespace
}  // namespace vml::app

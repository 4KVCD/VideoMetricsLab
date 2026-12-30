#include "vulkan_instance.h"

#include <gtest/gtest.h>

namespace vml {
namespace {

// A driver's version as its maker numbers it, for the results file's record
// of the machine: proprietary drivers can pack it differently from Mesa.
TEST(Vship, DriverVersionsAreReadAsTheirMakersNumberThem) {
    EXPECT_EQ(driver_version_text(0x10DE, (616u << 22) | (92u << 14), true), "616.92");
    EXPECT_EQ(driver_version_text(0x10DE, (581u << 22) | (5u << 14), false), "581.05");
    EXPECT_EQ(driver_version_text(0x8086, (101u << 14) | 6130u, true), "101.6130");
    EXPECT_EQ(driver_version_text(0x8086, (24u << 22) | (1u << 12) | 3u, false), "24.1.3");  // Mesa's
    EXPECT_EQ(driver_version_text(0x1002, (2u << 22) | 302u, true), "2.0.302");
    EXPECT_EQ(driver_version_text(0x106B, 10402, false, VK_DRIVER_ID_MOLTENVK), "1.4.2");
    EXPECT_EQ(driver_version_text(0x106B, 41215, false, VK_DRIVER_ID_MOLTENVK), "4.12.15");
    constexpr auto mesa = VK_MAKE_API_VERSION(0, 26, 2, 4);
    EXPECT_EQ(driver_version_text(0x10DE, mesa, false, VK_DRIVER_ID_MESA_DOZEN), "26.2.4");
    EXPECT_EQ(driver_version_text(0x10DE, (617u << 22) | (24u << 14), false, VK_DRIVER_ID_NVIDIA_PROPRIETARY), "617.24");
    EXPECT_EQ(driver_version_text(0x8086, (101u << 14) | 9028u, true, VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS),
              "101.9028");
}

TEST(VulkanInstance, OnlyACompleteDeviceListCanBeUsedForSelection) {
    // The first query underestimates the list. On retry, one of the
    // three devices disappears before the driver fills the array.
    int queries = 0;
    const auto changing = [&](std::uint32_t* count, VkPhysicalDevice* devices) {
        if (!devices) {
            *count = ++queries == 1 ? 1 : 3;
            return VK_SUCCESS;
        }
        if (*count == 1) {
            return VK_INCOMPLETE;
        }
        EXPECT_EQ(*count, 3u);
        *count = 2;
        return VK_SUCCESS;
    };
    std::vector<VkPhysicalDevice> found;
    EXPECT_EQ(enumerate_vulkan_devices(changing, found), VK_SUCCESS);
    EXPECT_EQ(queries, 2);
    EXPECT_EQ(found.size(), 2u);

    // Never leave the stale selection or any partial results on failure.
    int reads = 0;
    const auto unstable = [&](std::uint32_t* count, VkPhysicalDevice* devices) {
        if (devices && ++reads > 10) {
            return VK_ERROR_INITIALIZATION_FAILED;  // Catch an unbounded retry.
        }
        *count = 1;
        return devices ? VK_INCOMPLETE : VK_SUCCESS;
    };
    EXPECT_EQ(enumerate_vulkan_devices(unstable, found), VK_INCOMPLETE);
    EXPECT_TRUE(found.empty());
}

}  // namespace
}  // namespace vml

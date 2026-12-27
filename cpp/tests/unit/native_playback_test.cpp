// Video Compare's native playback decisions held to reference/native.json: which comparisons play natively and why not,
// what the presenter's shader does to each video's colours and with which parameters, and the YUV-to-RGB rows.
#include "vml/native_playback.h"
#include "vml/platform/system.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <limits>
#include <string>

#include "preview_reference.h"

namespace vml {
namespace {

using Json = nlohmann::json;

std::string shading_name(NativeShading shading) {
    return shading == NativeShading::sdr ? "sdr" : shading == NativeShading::hdr ? "hdr" : "none";
}

TEST(NativePlayback, DecidesAndShadesAsThePythonAppDoes) {
    const Json reference = test::load_reference("native.json");

    const Json& shadings = reference.at("shadings");
    ASSERT_FALSE(shadings.empty());
    for (const Json& item : shadings) {
        const std::string wanted = item.at("shading").is_null() ? "none" : item.at("shading").get<std::string>();
        const auto video = test::preview_video(item.at("video"), test::Preview::native);
        EXPECT_EQ(shading_name(native_shading_mode(video, test::preview_colours(item.at("colours")))), wanted)
            << item.dump();
    }

    const Json& problems = reference.at("problems");
    ASSERT_FALSE(problems.empty());
    for (const Json& item : problems) {
        const auto comparison = test::preview_comparison(item, test::Preview::native);
        const auto problem = native_playback_problem(comparison, test::preview_colours(item.at("colours")));
        EXPECT_EQ(problem.value_or("none"), item.at("problem").is_null() ? "none" : item.at("problem").get<std::string>())
            << item.dump();
    }

    // The shader's parameters, as C floats; numpy's matrix inverse leaves
    // residues near 1e-17 where an exact inverse gives 0.
    const Json& parameters = reference.at("parameters");
    ASSERT_FALSE(parameters.empty());
    for (const Json& item : parameters) {
        const std::array<float, 16> made =
            shading_parameters(item.at("kind").get<std::string>(), item.at("primaries").get<std::string>(),
                               item.at("hdr").get<bool>());
        const Json& wanted = item.at("parameters");
        ASSERT_EQ(wanted.size(), made.size());
        for (std::size_t index = 0; index < made.size(); ++index) {
            const double expected = test::reference_number(wanted[index]).value();
            EXPECT_NEAR(made[index], expected, 1e-6 * std::max(1.0, std::abs(expected)))
                << item.at("kind") << " " << item.at("primaries") << " hdr " << item.at("hdr") << " [" << index << "]";
        }
    }

    // The rows exactly: worked out in the same order, they round alike.
    const Json& rows = reference.at("rows");
    ASSERT_FALSE(rows.empty());
    for (const Json& item : rows) {
        const std::array<float, 12> made = yuv_to_rgb(item.at("matrix").get<std::string>(),
                                                      item.at("full_range").get<bool>(), item.at("ten_bit").get<bool>());
        const Json& wanted = item.at("rows");
        ASSERT_EQ(wanted.size(), made.size());
        for (std::size_t index = 0; index < made.size(); ++index) {
            EXPECT_EQ(static_cast<double>(made[index]), test::reference_number(wanted[index]).value())
                << item.dump() << " [" << index << "]";
        }
    }
}

// macOS's display state from its EDR headroom (display_hdr_from_edr): HDR on
// where there is headroom above SDR white, so that PQ and HLG are shown in
// HDR there and tone-mapped to SDR elsewhere; nothing known from a value that
// is no headroom at all.
TEST(NativePlayback, MacOSShowsHdrWhereTheDisplayHasEdrHeadroom) {
    const platform::DisplayHdrInfo xdr = platform::display_hdr_from_edr(16.0, "Built-in Retina Display");
    EXPECT_EQ(xdr.device_name, "Built-in Retina Display");
    EXPECT_EQ(xdr.hdr_enabled, true);
    EXPECT_EQ(xdr.hdr_supported, true);
    EXPECT_FALSE(xdr.sdr_white_nits);
    EXPECT_EQ(platform::display_hdr_from_edr(2.0, "").hdr_enabled, true);
    for (const double none : {1.0, 0.5}) {
        const platform::DisplayHdrInfo sdr = platform::display_hdr_from_edr(none, "GP01");
        EXPECT_EQ(sdr.hdr_enabled, false) << none;
        EXPECT_FALSE(sdr.hdr_supported) << none;
    }
    for (const double unknown : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
        const platform::DisplayHdrInfo info = platform::display_hdr_from_edr(unknown, "");
        EXPECT_FALSE(info.hdr_enabled) << unknown;
        EXPECT_FALSE(info.hdr_supported) << unknown;
    }

    PreviewColorSettings colours;
    colours.display_hdr_enabled = xdr.hdr_enabled;
    EXPECT_FALSE(needs_sdr_tonemap(colours));
    colours.display_hdr_enabled = platform::display_hdr_from_edr(1.0, "GP01").hdr_enabled;
    EXPECT_TRUE(needs_sdr_tonemap(colours));
    EXPECT_EQ(colours.target_nits(), 100.0);
}

}  // namespace

}  // namespace vml

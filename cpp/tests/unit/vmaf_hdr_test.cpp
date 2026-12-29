// HDR VMAF model targets, colour conversion and sizing against libvmaf's conversion policy.
#include "vml/vmaf_hdr.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <variant>

#include "vml/libvmaf.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

VideoInfo video(const std::string& transfer, const std::string& matrix = "", const std::string& primaries = "") {
    VideoInfo info;
    info.color_range = "tv";
    info.color_transfer = transfer;
    info.color_space = matrix;
    info.color_primaries = primaries;
    return info;
}

const HdrModelTarget& uhd_model() {
    static const auto model = hdr_model_target(builtin_model_path("hdr_vmaf_1d5h_2160"));
    return model;
}

TEST(HdrVmaf, ScoresPqVideosOnlyAndReadsTheirUntaggedColoursAsBt2020) {
    const auto p3 = std::get<HdrColours>(hdr_colours(video("smpte2084", "bt2020nc", "smpte432"), video("")));
    EXPECT_EQ(p3.distorted.primaries, VMAF_COLOR_PRIMARIES_SMPTE432);
    EXPECT_EQ(p3.source.range, VMAF_COLOR_RANGE_LIMITED);

    const auto pq = video("smpte2084");
    const auto untagged = std::get<HdrColours>(hdr_colours(pq, pq));
    EXPECT_EQ(untagged.source.matrix, VMAF_COLOR_MATRIX_BT2020_NCL);
    EXPECT_EQ(untagged.source.primaries, VMAF_COLOR_PRIMARIES_BT2020);
    for (const char* transfer : {"bt709", "arib-std-b67", ""}) {
        const auto refusal = hdr_colour_error(video(transfer), video(transfer));
        ASSERT_TRUE(refusal) << transfer;
        EXPECT_NE(refusal->find("PQ (HDR10)"), std::string::npos);
    }
    EXPECT_TRUE(hdr_colour_error(video("smpte2084", "bt2020nc"), video("smpte2084", "smpte170m")));
}

TEST(HdrVmaf, PicturesAreConvertedToTheSizesLibvmafChooses) {
    const auto hd = hdr_model_target(builtin_model_path("hdr_vmaf_3d0h"));
    EXPECT_THROW(hdr_model_target(builtin_model_path("vmaf_v1_3d0h")), LibvmafError);
    // 1080p for a 4K model: both upscaled with bicubic.
    auto targets = hdr_targets(1920, 1080, 1920, 1080, uhd_model());
    EXPECT_EQ(targets[0].w, 3840U);
    EXPECT_EQ(targets[0].h, 2160U);
    EXPECT_EQ(targets[0].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].bpc, 16U);

    // A 4K source keeps its size; only the 1080p test video is scaled.
    targets = hdr_targets(3840, 2160, 1920, 1080, uhd_model());
    EXPECT_EQ(targets[0].resample_filter, VMAF_RESAMPLE_DEFAULT);
    EXPECT_EQ(targets[1].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].w, 3840U);

    // Down to a 1080p model with lanczos; sizes 2 pixels apart from rounding
    // (854x480 scales to 1922x1080) still pair, at the source's size.
    EXPECT_EQ(hdr_targets(3840, 2160, 3840, 2160, hd)[1].resample_filter, VMAF_RESAMPLE_LANCZOS);
    targets = hdr_targets(854, 480, 1280, 720, hd);
    EXPECT_EQ(targets[1].w, 1922U);

    // Refused as libvmaf refuses: other shapes, other orientations, and a long
    // side over 4x the display size.
    EXPECT_THROW(hdr_targets(1920, 1080, 1440, 1080, uhd_model()), std::invalid_argument);
    EXPECT_THROW(hdr_targets(1920, 1080, 1080, 1920, uhd_model()), std::invalid_argument);
    EXPECT_THROW(hdr_targets(4000, 400, 4000, 400, hd), std::invalid_argument);
    // An odd side, which the conversion takes from neither video.
    EXPECT_THROW(hdr_targets(1919, 1080, 1919, 1080, hd), std::invalid_argument);
    EXPECT_THROW(hdr_targets(1920, 1080, 1920, 1079, hd), std::invalid_argument);
}

TEST(HdrVmaf, APictureAlreadyInTheModelsFormIsTakenAsItIs) {
    const VmafPictureConvertTarget target = hdr_targets(3840, 2160, 3840, 2160, uhd_model())[0];
    VmafPicture picture{};
    picture.pix_fmt = VMAF_PIX_FMT_YUV420P;
    picture.bpc = 16;
    picture.w[0] = 3840;
    picture.h[0] = 2160;
    picture.color = {VMAF_COLOR_RANGE_LIMITED, VMAF_COLOR_PRIMARIES_BT2020, VMAF_COLOR_TRC_SMPTE2084,
                     VMAF_COLOR_MATRIX_ICTCP};
    EXPECT_TRUE(picture_matches(picture, target));
    picture.bpc = 10;
    EXPECT_FALSE(picture_matches(picture, target));
    picture.bpc = 16;
    picture.color.matrix = VMAF_COLOR_MATRIX_BT2020_NCL;
    EXPECT_FALSE(picture_matches(picture, target));

    EXPECT_EQ(hdr_conversion_threads(2, false, 0), 1);
    EXPECT_EQ(hdr_conversion_threads(24, false, 0), 8);
    EXPECT_EQ(hdr_conversion_threads(64, false, 0), 12);
    EXPECT_EQ(hdr_conversion_threads(1, true, 0), 1);
    EXPECT_EQ(hdr_conversion_threads(12, true, 0), 8);
    EXPECT_EQ(hdr_conversion_threads(64, true, 0), 16);
    EXPECT_EQ(hdr_conversion_threads(64, true, 4), 4);  // the CPU threads setting is a limit, not a number to reach
    EXPECT_EQ(hdr_conversion_threads(12, true, 24), 8);
}

// PQ (SMPTE ST 2084): a signal's light, 1 for 10,000 cd/m2, and back.
constexpr double pq_m1 = 2610.0 / 16384, pq_m2 = 2523.0 / 32, pq_c1 = 3424.0 / 4096, pq_c2 = 2413.0 / 128,
                 pq_c3 = 2392.0 / 128;

double pq_light(double signal) {
    const double root = std::pow(std::clamp(signal, 0.0, 1.0), 1 / pq_m2);
    return std::pow(std::max(root - pq_c1, 0.0) / (pq_c2 - pq_c3 * root), 1 / pq_m1);
}

double pq_signal(double light) {
    const double power = std::pow(std::max(light, 0.0), pq_m1);
    return std::pow((pq_c1 + pq_c2 * power) / (1 + pq_c3 * power), pq_m2);
}

// A 10-bit limited-range BT.2020 colour as the 4K models' 16-bit ICtCp, from
// BT.2100's formulas.
using Colour = std::array<double, 3>;

Colour ictcp(const Colour& code) {
    const double luma = (code[0] - 64) / 876.0, cb = (code[1] - 512) / 896.0, cr = (code[2] - 512) / 896.0;
    const double red = luma + 1.4746 * cr, blue = luma + 1.8814 * cb;
    const double r = pq_light(red), g = pq_light((luma - 0.2627 * red - 0.0593 * blue) / 0.6780), b = pq_light(blue);
    const double l = pq_signal((1688 * r + 2146 * g + 262 * b) / 4096);
    const double m = pq_signal((683 * r + 2951 * g + 462 * b) / 4096);
    const double s = pq_signal((99 * r + 309 * g + 3688 * b) / 4096);
    return {(l + m) / 2 * 56064 + 4096, (6610 * l - 13613 * m + 7003 * s) / 4096 * 57344 + 32768,
            (17933 * l - 17390 * m - 543 * s) / 4096 * 57344 + 32768};
}

// At 150 pixels the Mac's 64-pixel NEON loop and its tail both run.
void check_bt2100(unsigned scale) {
    const Libvmaf& library = libvmaf();
    auto target = hdr_targets(3840, 2160, 3840, 2160, uhd_model())[0];
    VmafPicture given{};
    ASSERT_EQ(library.picture_alloc(&given, VMAF_PIX_FMT_YUV420P, 10, 150, 8), 0);
    given.color = {VMAF_COLOR_RANGE_LIMITED, VMAF_COLOR_PRIMARIES_BT2020, VMAF_COLOR_TRC_SMPTE2084,
                   VMAF_COLOR_MATRIX_BT2020_NCL};
    target.w = given.w[0] * scale;
    target.h = given.h[0] * scale;
    target.resample_filter = scale == 1 ? VMAF_RESAMPLE_DEFAULT : VMAF_RESAMPLE_BICUBIC;
    VmafPictureConvertContext* context = nullptr;
    const int error = library.picture_convert_context_init(&context, &given, &target);
    if (error) library.picture_unref(&given);
    ASSERT_EQ(error, 0);

    // In 4:2:0 each chroma column corresponds to an even luma column.
    const auto each = [](const VmafPicture& picture, const auto& use) {
        for (std::size_t plane = 0; plane < 3; ++plane) {
            for (unsigned y = 0; y < picture.h[plane]; ++y) {
                auto* row = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(picture.data[plane]) +
                                                             static_cast<std::ptrdiff_t>(y) * picture.stride[plane]);
                for (unsigned x = 0; x < picture.w[plane]; ++x) {
                    use(row[x], plane, plane == 0 ? x : 2 * x);
                }
            }
        }
    };
    const auto check = [&](Colour first, Colour step = {}) {
        each(given, [&](std::uint16_t& sample, std::size_t plane, unsigned x) {
            sample = static_cast<std::uint16_t>(first[plane] + x * step[plane]);
        });
        VmafPicture converted{};
        ASSERT_EQ(library.picture_convert(context, &converted, &given), 0);
        const auto flat = ictcp(first);
        double furthest = 0;
        each(converted, [&](std::uint16_t sample, std::size_t plane, unsigned x) {
            auto wanted = flat;
            if (step != Colour{}) {
                if (x < 2 || x >= converted.w[0] - 2) return;  // Outside the filter's interior.
                wanted = ictcp({first[0] + x * step[0], first[1] + x * step[1], first[2] + x * step[2]});
            }
            furthest = std::max(furthest, std::abs(sample - wanted[plane]));
        });
        library.picture_unref(&converted);
        EXPECT_LE(furthest, 16) << first[0] << " at " << scale << "x";  // zimg approximates PQ by table.
    };
    for (const Colour& colour : {Colour{64, 512, 512}, {940, 512, 512}, {500, 512, 512},
                                 {300, 600, 400}, {420, 380, 650}, {150, 530, 505}})
        check(colour);
    if (scale == 1) check({300, 600, 420}, {3, -1.5, 1});  // Changing columns reveal shifted samples.
    library.picture_convert_context_close(context);
    library.picture_unref(&given);
}

TEST(HdrVmaf, PicturesAreConvertedToBt2100sColours) {
    if (!std::filesystem::exists(libvmaf_folder() / platform::shared_library_name("libvmaf"))) {
        GTEST_SKIP() << "the app ships no libvmaf-fast for this system yet";
    }
    ASSERT_NE(libvmaf().picture_convert, nullptr);
    check_bt2100(1);
    check_bt2100(2);
}

}  // namespace
}  // namespace vml

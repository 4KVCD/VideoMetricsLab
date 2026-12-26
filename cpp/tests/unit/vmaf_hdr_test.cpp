// HDR VMAF's reading of a pair's colours and the sizes it converts pictures
// to: libvmaf's own choices (conversion_policy.c), so that it takes the
// pictures HdrScorer converts as they are.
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

// The 4K models' target: ICtCp, limited range, 4:2:0, 16 bits, 2160 lines.
HdrModelTarget model_at(unsigned display) {
    HdrModelTarget model;
    model.colour = {VMAF_COLOR_RANGE_LIMITED, VMAF_COLOR_PRIMARIES_BT2020, VMAF_COLOR_TRC_SMPTE2084,
                    VMAF_COLOR_MATRIX_ICTCP};
    model.pixel_format = VMAF_PIX_FMT_YUV420P;
    model.bit_depth = 16;
    model.display = display;
    return model;
}

TEST(HdrVmaf, ScoresPqVideosOnlyAndReadsTheirUntaggedColoursAsBt2020) {
    // A PQ source with P3 primaries; the untagged test video takes its tags.
    const auto p3 = hdr_colours(video("smpte2084", "bt2020nc", "smpte432"), video(""));
    ASSERT_TRUE(std::holds_alternative<HdrColours>(p3));
    EXPECT_EQ(std::get<HdrColours>(p3).distorted.primaries, VMAF_COLOR_PRIMARIES_SMPTE432);
    EXPECT_EQ(std::get<HdrColours>(p3).source.range, VMAF_COLOR_RANGE_LIMITED);

    // PQ with neither matrix nor primaries tagged: BT.2020's.
    const auto untagged = hdr_colours(video("smpte2084"), video("smpte2084"));
    ASSERT_TRUE(std::holds_alternative<HdrColours>(untagged));
    EXPECT_EQ(std::get<HdrColours>(untagged).source.matrix, VMAF_COLOR_MATRIX_BT2020_NCL);
    EXPECT_EQ(std::get<HdrColours>(untagged).source.primaries, VMAF_COLOR_PRIMARIES_BT2020);

    // SDR, HLG and untagged transfers are refused, and so is a matrix libvmaf
    // does not convert from.
    for (const char* transfer : {"bt709", "arib-std-b67", ""}) {
        const auto refused = hdr_colours(video(transfer), video(transfer));
        ASSERT_TRUE(std::holds_alternative<std::string>(refused)) << transfer;
        EXPECT_NE(std::get<std::string>(refused).find("PQ (HDR10)"), std::string::npos);
    }
    EXPECT_TRUE(std::holds_alternative<std::string>(hdr_colours(video("smpte2084", "smpte170m"), video(""))));
}

TEST(HdrVmaf, PicturesAreConvertedToTheSizesLibvmafChooses) {
    // 1080p for a 4K model: both upscaled with bicubic.
    auto targets = hdr_targets(1920, 1080, 1920, 1080, model_at(2160));
    EXPECT_EQ(targets[0].w, 3840U);
    EXPECT_EQ(targets[0].h, 2160U);
    EXPECT_EQ(targets[0].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].bpc, 16U);

    // A 4K source keeps its size; only the 1080p test video is scaled.
    targets = hdr_targets(3840, 2160, 1920, 1080, model_at(2160));
    EXPECT_EQ(targets[0].resample_filter, VMAF_RESAMPLE_DEFAULT);
    EXPECT_EQ(targets[1].resample_filter, VMAF_RESAMPLE_BICUBIC);
    EXPECT_EQ(targets[1].w, 3840U);

    // Down to a 1080p model with lanczos; sizes 2 pixels apart from rounding
    // (854x480 scales to 1922x1080) still pair, at the source's size.
    EXPECT_EQ(hdr_targets(3840, 2160, 3840, 2160, model_at(1080))[1].resample_filter, VMAF_RESAMPLE_LANCZOS);
    targets = hdr_targets(854, 480, 1280, 720, model_at(1080));
    EXPECT_EQ(targets[1].w, 1922U);

    // Refused as libvmaf refuses: other shapes, other orientations, and a long
    // side over 4x the display size.
    EXPECT_THROW(hdr_targets(1920, 1080, 1440, 1080, model_at(2160)), std::invalid_argument);
    EXPECT_THROW(hdr_targets(1920, 1080, 1080, 1920, model_at(2160)), std::invalid_argument);
    EXPECT_THROW(hdr_targets(4000, 400, 4000, 400, model_at(1080)), std::invalid_argument);
}

TEST(HdrVmaf, APictureAlreadyInTheModelsFormIsTakenAsItIs) {
    const VmafPictureConvertTarget target = hdr_targets(3840, 2160, 3840, 2160, model_at(2160))[0];
    VmafPicture picture{};
    picture.pix_fmt = VMAF_PIX_FMT_YUV420P;
    picture.bpc = 16;
    picture.w[0] = 3840;
    picture.h[0] = 2160;
    picture.color = target.color;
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

// The bundled libvmaf's conversion on a small 4:2:0 picture whose colour in
// luma column x is first + x * step: how far any of its pixels, at `scale`
// times the size, is from BT.2100's colour there, in the target's 65,536
// codes. A step only at scale 1, and a whole number of codes for chroma's
// columns too, which are luma's even ones; the outermost columns are then left
// out, where the filters take the edge's colour for what lies past it.
double furthest_from_bt2100(const Colour& first, const Colour& step, unsigned scale) {
    const Libvmaf& library = libvmaf();
    VmafPicture given{}, converted{};
    EXPECT_EQ(library.picture_alloc(&given, VMAF_PIX_FMT_YUV420P, 10, 150, 8), 0);
    given.color = {VMAF_COLOR_RANGE_LIMITED, VMAF_COLOR_PRIMARIES_BT2020, VMAF_COLOR_TRC_SMPTE2084,
                   VMAF_COLOR_MATRIX_BT2020_NCL};
    // Each sample of a picture, with its plane and luma column.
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
    each(given, [&](std::uint16_t& sample, std::size_t plane, unsigned x) {
        sample = static_cast<std::uint16_t>(first[plane] + x * step[plane]);
    });
    const HdrModelTarget model = model_at(2160);
    VmafPictureConvertTarget target{};
    target.pix_fmt = model.pixel_format;
    target.bpc = model.bit_depth;
    target.w = given.w[0] * scale;
    target.h = given.h[0] * scale;
    target.color = model.colour;
    target.resample_filter = scale == 1 ? VMAF_RESAMPLE_DEFAULT : VMAF_RESAMPLE_BICUBIC;
    VmafPictureConvertContext* context = nullptr;
    const int readied = library.picture_convert_context_init(&context, &given, &target);
    const int error = readied != 0 ? readied : library.picture_convert(context, &converted, &given);
    if (context != nullptr) {
        library.picture_convert_context_close(context);
    }
    library.picture_unref(&given);
    EXPECT_EQ(error, 0);
    if (error != 0) {
        return 0;
    }
    double furthest = 0;
    const unsigned edge = step == Colour{} ? 0 : 2;
    each(converted, [&](std::uint16_t sample, std::size_t plane, unsigned x) {
        if (x < edge || x >= converted.w[0] - edge) {
            return;
        }
        const Colour wanted = ictcp({first[0] + x * step[0], first[1] + x * step[1], first[2] + x * step[2]});
        furthest = std::max(furthest, std::abs(sample - wanted[plane]));
    });
    library.picture_unref(&converted);
    return furthest;
}

// On the Mac libvmaf's zimg has this project's NEON code (scripts/patches/zimg),
// which takes 64 pixels at a time and the rest of a row apart.
TEST(HdrVmaf, PicturesAreConvertedToBt2100sColours) {
    if (!std::filesystem::exists(libvmaf_folder() / platform::shared_library_name("libvmaf"))) {
        GTEST_SKIP() << "the app ships no libvmaf-fast for this system yet";
    }
    ASSERT_NE(libvmaf().picture_convert, nullptr);
    // zimg's tables of PQ are a little off the formula.
    constexpr double tolerance = 16;
    for (const Colour& colour : {Colour{64, 512, 512}, {940, 512, 512}, {500, 512, 512},
                                 {300, 600, 400}, {420, 380, 650}, {150, 530, 505}}) {
        for (const unsigned scale : {1U, 2U}) {
            EXPECT_LE(furthest_from_bt2100(colour, {}, scale), tolerance) << colour[0] << " at " << scale << "x";
        }
    }
    // Another colour in every column: one out of its place is further off.
    EXPECT_LE(furthest_from_bt2100({300, 600, 420}, {3, -1.5, 1}, 1), tolerance);
}

}  // namespace
}  // namespace vml

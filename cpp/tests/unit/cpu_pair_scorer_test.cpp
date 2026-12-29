// The app's SSIMULACRA2 and Butteraugli engines (cpu_pair_scorer.h) give
// the scores of libjxl 0.12.0's official tools to the last bit, on a small
// pair of odd size read as BT.709 SDR, as PQ, and with the source and the
// test read with different colours; and the same scores whatever number of
// threads each engine's work is split between. And SSIMULACRA2's scores are the decimals its tool prints.
#include "vml/cpu_pair_scorer.h"

#include "vml/structural.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "reference.h"
#include "vml/colour.h"
#include "vml/direct_metrics.h"

namespace vml {
namespace {

constexpr int width = 67;
constexpr int height = 45;

// A picture with gradients and detail, and a copy of it with noise added,
// as 16-bit RGB samples. The expected scores below are the official tools'
// for these pictures written as 16-bit PNG files, each tagged with its own
// colours as the app tagged them for the tools.
void write_synthetic_pair(std::uint16_t* source, std::uint16_t* test) {
    for (long long y = 0; y < height; ++y) {
        for (long long x = 0; x < width; ++x) {
            for (long long c = 0; c < 3; ++c) {
                const long long value = (x * 977 + y * 613 + c * 20011 + ((x * y) % 97) * 331) % 65536;
                const long long noise = (((x * 31 + y * 17 + c * 7 + 1) * 2654435761LL) >> 20) & 0xFFF;
                const std::size_t at = static_cast<std::size_t>((y * width + x) * 3 + c);
                source[at] = static_cast<std::uint16_t>(value);
                test[at] = static_cast<std::uint16_t>(std::clamp(value + noise - 2048, 0LL, 65535LL));
            }
        }
    }
}

std::vector<double> scores(const VideoColour& source, const VideoColour& test, std::size_t threads) {
    CpuPairScorer scorer({"ssimulacra2", "butteraugli"}, source, test, width, height, threads);
    std::vector<std::uint16_t> source_samples(width * height * 3), test_samples(source_samples.size());
    write_synthetic_pair(source_samples.data(), test_samples.data());
    const auto row = scorer.score(source_samples.data(), test_samples.data());
    return {row.begin(), row.end()};
}

const VideoColour bt709{1, 1, 1, false};

TEST(CpuPairScorer, GivesTheOfficialToolsScores) {
#if defined(_WIN32)
    const VideoColour pq_bt2020{9, 16, 9, false};
    const VideoColour hlg_bt2020{9, 18, 9, false};
    // ssimulacra2.exe and butteraugli_main.exe of libjxl 0.12.0's Windows
    // release, run with the source first (Butteraugli with --intensity_target
    // 203 where neither picture is HDR), the map's 3-norm taken as
    // butteraugli_norm3_top_row_first takes it.
    EXPECT_EQ(scores(bt709, bt709, 1), (std::vector<double>{72.45142825, 0.6687956082571304}));
    EXPECT_EQ(scores(pq_bt2020, pq_bt2020, 1), (std::vector<double>{51.91229247, 2.6565961682898442}));
    // Each picture read with its own colours; Butteraugli at the source's
    // brightness (PQ's, HLG's), or the tool's 80 nits for an SDR source, with
    // the test brought to the source's scale.
    EXPECT_EQ(scores(pq_bt2020, hlg_bt2020, 1), (std::vector<double>{-101.84809807, 95.89014463433348}));
    EXPECT_EQ(scores(hlg_bt2020, pq_bt2020, 1), (std::vector<double>{-117.84570985, 97.92656861863976}));
    EXPECT_EQ(scores(bt709, pq_bt2020, 1), (std::vector<double>{-523.52227903, 130.4644224855373}));
#else
    // The Mac's reference is its own build of the tools (without fused
    // multiply-adds), whose scores of this pair are not recorded here yet.
    GTEST_SKIP() << "the tools' scores of this pair are recorded for Windows only";
#endif
}

TEST(CpuPairScorer, Ssimulacra2sScoreIsTheDecimalsItsToolPrints) {
    EXPECT_EQ(as_printed_by_ssimulacra2(72.451428254), 72.45142825);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    // How a NaN is printed differs: "-nan(ind)" on Windows, "-nan" or "nan" elsewhere
    for (const double score : {nan, std::copysign(nan, -1.0), std::numeric_limits<double>::infinity()}) {
        SCOPED_TRACE(score);
        const auto message = test::rejection<DirectRunError>([&] { as_printed_by_ssimulacra2(score); });
        EXPECT_TRUE(message.starts_with("ssimulacra2 did not produce a numeric score: ")) << message;
    }
}

TEST(CpuPairScorer, ThreadsDoNotChangeTheScores) {
    const std::vector<double> one_thread = scores(bt709, bt709, 1);
    EXPECT_EQ(scores(bt709, bt709, 3), one_thread);
    // More threads than rows of the half-size level, or of SSIMULACRA2's
    // smallest scale.
    EXPECT_EQ(scores(bt709, bt709, 32), one_thread);
}

void expect_scalar_agreement(const StructuralScores& actual, const StructuralScores& scalar) {
    EXPECT_NEAR(actual.three, scalar.three, 1e-8);
    EXPECT_NEAR(actual.psnr, scalar.psnr, 1e-6);
    EXPECT_NEAR(actual.ssim, scalar.ssim, 1e-7);
    EXPECT_NEAR(actual.multi, scalar.multi, 1e-7);
}

TEST(Structural, NativePlanesWithMixedDepthPaddingAndVectorTail) {
    constexpr int w = 184, h = 178, pitch = 192;
    std::vector<std::uint8_t> a(pitch * h * 3 / 2);
    std::vector<std::uint16_t> b(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<std::uint8_t>(i * 71 + i / 27);
        b[i] = static_cast<std::uint16_t>((a[i] * 4 + i % 17) % 1024);
    }
    constexpr auto u = pitch * h, v = u + u / 4;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(b.data());
    const std::array<StructuralYuv, 2> planes{{
        {{a.data(), a.data() + u, a.data() + v}, {pitch, pitch / 2, pitch / 2}, false, true, 1},
        {{bytes, bytes + 2 * u, bytes + 2 * v}, {2 * pitch, pitch, pitch}, true, false, 9},
    }};
    StructuralScratch scratch;
    const StructuralOptions all{true, true, true, true};
    const auto native = structural_yuv420(all, planes, w, h, scratch);
    expect_scalar_agreement(native, structural_yuv420(all, planes, w, h, scratch, true));
    EXPECT_EQ(native.three, structural_yuv420({true}, planes, w, h, scratch).three);
    EXPECT_EQ(native.psnr, structural_yuv420({false, true}, planes, w, h, scratch).psnr);
}

TEST(Structural, ThreeUsesOnlyRangeNormalizedLuma) {
    constexpr int w = 184, h = 18;
    std::vector<std::uint8_t> a(w * h), u(w * h / 4, 0), v(w * h / 4, 255);
    std::vector<std::uint16_t> b(w * h);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool white = i % 7 < 3;
        a[i] = white ? (i % 2 ? 235 : 255) : (i % 2 ? 16 : 0);
        b[i] = white ? 1023 : 0;
    }
    std::array<StructuralYuv, 2> planes{{
        {{a.data(), u.data(), v.data()}, {w, w / 2, w / 2}, false, false, 1},
        {{reinterpret_cast<const std::uint8_t*>(b.data()), nullptr, nullptr}, {2 * w, 0, 0}, true, true, 9},
    }};
    StructuralScratch scratch;
    EXPECT_NEAR(structural_yuv420({true}, planes, w, h, scratch).three, 1., 1e-7);
    for (auto& sample : b) sample = sample ? 940 : 64;
    planes[1].full = false;
    EXPECT_NEAR(structural_yuv420({true}, planes, w, h, scratch).three, 1., 1e-7);
    std::swap(planes[0].data[1], planes[0].data[2]);
    EXPECT_NEAR(structural_yuv420({true}, planes, w, h, scratch).three, 1., 1e-7);
}

TEST(Structural, AbsoluteLuminanceAndRange) {
    EXPECT_NEAR(pu21_luminance(100), 256.3838973, .0001);
    EXPECT_NEAR(pu21_luminance(1000), 420.0969214, .0001);
    EXPECT_NEAR(pu21_luminance(10000), 595.39392, .0001);
    StructuralScratch s;
    const std::uint16_t black[3]{}, red[3]{65535, 0, 0};
    // BT.2020 red at maximum PQ has 2627 cd/m² of luminance.
    EXPECT_NEAR(structural_scores({false, true}, black, red, 1, 1, s).psnr, -5.72552653, .0001);
}

TEST(Structural, ThreeRegionsWithIndependentTwoDimensionalGaussian) {
    for (const bool gray : {false, true}) {
        SCOPED_TRACE(gray ? "gray16" : "rgb48");
        const auto channels = gray ? 1u : 3u;
        std::vector<std::uint16_t> a, b;
        for (int y = 0; y < 17; ++y) {
            for (int x = 0; x < 23; ++x) {
                const int u = x < 10 ? 32 : x < 14 ? 205 : 140 + (x - 14) * 9 + y;
                const int v = u + (x == 12 ? 8 : y % 3 == 0 ? 2 : 0);
                a.insert(a.end(), channels, static_cast<std::uint16_t>(u * 257));
                b.insert(b.end(), channels, static_cast<std::uint16_t>(v * 257));
            }
        }
        StructuralScratch s;
        const StructuralOptions options{.three = true, .gray16 = gray};
        // 28 edge, 42 smooth and 21 textured windows.
        EXPECT_NEAR(structural_scores(options, a.data(), b.data(), 23, 17, s).three, .9973421242767123, 1e-7);
        EXPECT_NEAR(structural_scores(options, a.data(), b.data(), 23, 17, s, true).three, .9973421242767123, 1e-7);
    }
}

TEST(Structural, ConstantPatchesHaveUnitContrastAtEveryScale) {
    // Uniform black and white have no variance. Only luminance contributes
    // to SSIM and to the coarsest level of MS-SSIM.
    const std::vector<std::uint16_t> a(176 * 176 * 3), b(a.size(), 65535);
    StructuralScratch s;
    const auto result = structural_scores({false, true, true, true}, a.data(), b.data(), 176, 176, s);
    const double c1 = 2.56 * 2.56;
    const double white = 595.39392;
    const double expected = c1 / (white * white + c1);
    EXPECT_NEAR(result.ssim, expected, 1e-8);
    EXPECT_NEAR(result.multi, std::pow(expected, .1333), 1e-6);
}

TEST(Structural, OddPicturesAndIndividualScoresMatchTheSharedPass) {
    std::vector<std::uint16_t> a(191 * 179 * 3), b(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<std::uint16_t>(i * 257);
        b[i] = static_cast<std::uint16_t>(i * 251);
    }
    StructuralScratch s;
    const StructuralOptions all{true, true, true, true};
    const auto r = structural_scores(all, a.data(), b.data(), 177, 179, s);
    const auto scalar = structural_scores(all, a.data(), b.data(), 177, 179, s, true);
    expect_scalar_agreement(r, scalar);
    EXPECT_EQ(scalar.psnr, structural_scores({false, true}, a.data(), b.data(), 177, 179, s, true).psnr);
    // A partial float vector can still contain complete double vectors.
    for (int tail_width : {188, 191}) {
        const auto shared = structural_scores({false, true, true}, a.data(), b.data(), tail_width, 179, s);
        EXPECT_EQ(shared.psnr, structural_scores({false, true}, a.data(), b.data(), tail_width, 179, s).psnr);
    }
    EXPECT_EQ(r.psnr, structural_scores({false, true}, a.data(), b.data(), 177, 179, s).psnr);
    EXPECT_EQ(r.ssim, structural_scores({false, false, true}, a.data(), b.data(), 177, 179, s).ssim);
    EXPECT_EQ(r.multi, structural_scores({false, false, false, true}, a.data(), b.data(), 177, 179, s).multi);
    const auto self = structural_scores(all, a.data(), a.data(), 177, 179, s);
    EXPECT_NEAR(self.three, 1, 1e-10);
    EXPECT_EQ(self.psnr, 120);
    EXPECT_NEAR(self.ssim, 1, 1e-10);
    EXPECT_NEAR(self.multi, 1, 1e-10);
    EXPECT_THROW(structural_scores(all, a.data(), a.data(), 175, 179, s), std::invalid_argument);
}

}  // namespace
}  // namespace vml

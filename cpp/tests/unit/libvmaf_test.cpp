#include "../device_groups.h"
#include "vml/libvmaf.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "reference.h"
#include "vml/chroma_vmaf.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/libvmaf_cpu.h"
#include "vml/model_select.h"
#include "vml/vmaf_v1_features.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/pair_scorer.h"
#include "vml/platform/machine.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

TEST(PackedFrame, LumaOnlyViewsDoNotExposeChroma) {
    const PackedFrame layout(5, 3, 10);
    std::array<std::uint8_t, 30> pixels{};
    ASSERT_EQ(layout.bytes(true), pixels.size());
    const auto planes = layout.planes(pixels.data(), true);
    EXPECT_EQ(planes[0].data, pixels.data());
    EXPECT_EQ(planes[0].stride, 10);
    for (int i : {1, 2}) {
        EXPECT_EQ(planes[i].data, nullptr);
        EXPECT_EQ(planes[i].stride, 0);
    }
}

class BundledLibvmaf : public ::testing::Test {
    void SetUp() override {
        if (!std::filesystem::exists(libvmaf_folder() / platform::shared_library_name("libvmaf"))) {
            GTEST_SKIP() << "the app ships no libvmaf-fast for this system yet";
        }
    }
};

TEST_F(BundledLibvmaf, ExtractedModelFeaturesPredictTheSameSampledScoresAfterDetailLoss) {
    constexpr int width = 320, height = 180;
    using Frame = std::vector<std::uint8_t>;
    Frame image(width * height * 3 / 2, 128);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image[y * width + x] = static_cast<std::uint8_t>(32 + ((x * 13 + y * 7) % 192));
        }
    }
    const std::vector<Frame> source(3, image);
    auto copy = source;
    std::fill_n(copy.back().begin(), width * height, 128);
    const auto model = resource_folder() / "models/vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json";
    auto result = v1_cpu_reference(model, width, height, 8, source, copy, 2, 1);
    ASSERT_EQ(result.features.frames, (std::vector<unsigned>{0, 2}));
    ASSERT_EQ(result.scores.size(), 2u);
    EXPECT_GT(result.scores.front(), result.scores.back());
    ASSERT_FALSE(result.features.values.empty());
    for (const auto& [key, values] : result.features.values) {
        EXPECT_EQ(values.size(), 2u) << key;
    }
    EXPECT_EQ(predict_v1(model, result.features), result.scores);
    result.features.values.erase(result.features.values.begin());
    EXPECT_THROW(predict_v1(model, result.features), VmafV1Error);
}

// Write a packed 10-bit 4:2:0 picture in FFmpeg's little-endian order.
std::vector<std::uint8_t> picture10(int width, int height, const auto& sample_at) {
    std::vector<std::uint8_t> bytes(PackedFrame(width, height, 10).bytes());
    for (std::size_t i = 0; i < bytes.size() / 2; ++i) {
        const auto sample = sample_at(i);
        bytes[2 * i] = static_cast<std::uint8_t>(sample);
        bytes[2 * i + 1] = static_cast<std::uint8_t>(sample >> 8);
    }
    return bytes;
}

// The bundled libvmaf predicts the scores of reference/predict.json from its features, to the last digit: they are the
// same library's numbers, kept to 6 decimals.
TEST_F(BundledLibvmaf, PredictsVmafFromFeaturesAsThePythonApp) {
    // The headers in third_party/libvmaf-fast are release v1.7's. A local
    // build after it ("v1.7-2-g...") has the same while the fork keeps
    // libvmaf's headers as they are; another release needs its own.
    const std::string bundled = libvmaf_fast_version();
    EXPECT_TRUE(bundled == "v1.7" || bundled.starts_with("v1.7-"))
        << bundled << ": the headers in third_party/libvmaf-fast are release v1.7's; copy this library's with it";
    const nlohmann::json reference = test::load_reference("predict.json");
    ASSERT_FALSE(reference.empty());
    for (const nlohmann::json& expected : reference) {
        const std::string version = expected["version"];
        SCOPED_TRACE(version);
        std::vector<std::pair<std::string, std::vector<double>>> columns;
        for (const auto& [name, values] : expected["features"].items()) {
            columns.emplace_back(name, test::reference_numbers(values));
        }
        std::vector<FeatureValues> features;
        for (const auto& [name, values] : columns) {
            features.emplace_back(name, values);
        }
        const std::vector<double> scores =
            predict_scores(version, expected["frames"].get<std::vector<unsigned>>(), features);
        const std::vector<double> wanted = test::reference_numbers(expected["scores"]);
        ASSERT_EQ(scores.size(), wanted.size());
        for (std::size_t i = 0; i < scores.size(); ++i) {
            EXPECT_EQ(scores[i], wanted[i]) << "frame " << expected["frames"][i];
        }
    }
}

// The CPU's metrics score planes read where a decoder holds them, rows
// padded with whatever its memory holds, as they score the same frames
// packed: only each row's samples are read.
TEST_F(BundledLibvmaf, CpuMetricsReadPaddedPlanesAsPackedOnes) {
    constexpr int width = 66, height = 40, frames = 3;
    constexpr std::size_t row_bytes = width * 2, padded = row_bytes + 30;
    CpuScorer packed(width, height, 10, {"psnr", "ssim"}, 1, {.threads = 1});
    CpuScorer planes(width, height, 10, {"psnr", "ssim"}, 1, {.threads = 1});
    for (std::size_t index = 0; index < frames; ++index) {
        const auto reference = picture10(width, height, [=](std::size_t i) { return (i * 7 + index * 13) % 1024; });
        const auto test = picture10(width, height, [=](std::size_t i) { return (i * 7 + index * 13 + i % 5) % 1024; });
        packed.add(reference, test);

        // Only luma, with different noise in the gaps on each side.
        std::vector<std::uint8_t> reference_luma(padded * height, 0xa5), test_luma(padded * height, 0x5a);
        for (std::size_t row = 0; row < height; ++row) {
            std::copy_n(reference.data() + row * row_bytes, row_bytes, reference_luma.data() + row * padded);
            std::copy_n(test.data() + row * row_bytes, row_bytes, test_luma.data() + row * padded);
        }
        planes.add_planes(FramePlanes{Plane{reference_luma.data(), padded}},
                          FramePlanes{Plane{test_luma.data(), padded}});
    }
    const auto from_frames = packed.finish(), from_planes = planes.finish();
    ASSERT_EQ(from_frames.frames.size(), static_cast<std::size_t>(frames));
    EXPECT_EQ(from_planes.frames, from_frames.frames);
    EXPECT_EQ(from_planes.by_metric, from_frames.by_metric);
}

// A 10-bit 4:2:0 pair of an odd size, packed as FFmpeg writes it: chroma
// rounded up. `same_chroma` gives the test the reference's chroma.
constexpr int yuv_width = 65, yuv_height = 39;
constexpr std::size_t luma_samples = yuv_width * yuv_height;

int yuv_sample(std::size_t frame, std::size_t i, bool changed) {
    const auto noise = changed ? i % 5 + (i % 3) * 9 : 0;
    return static_cast<int>((i * 7 + frame * 13 + noise) % 1024);
}

PairScores score_yuv_pairs(const std::vector<std::string>& metrics, bool same_chroma) {
    CpuScorer scorer(yuv_width, yuv_height, 10, metrics, 1, {.threads = 1});
    for (std::size_t frame = 0; frame < 2; ++frame) {
        const auto reference = picture10(yuv_width, yuv_height, [frame](std::size_t i) {
            return yuv_sample(frame, i, false);
        });
        const auto test = picture10(yuv_width, yuv_height, [=](std::size_t i) {
            return yuv_sample(frame, i, !same_chroma || i < luma_samples);
        });
        scorer.add(reference, test);
    }
    return scorer.finish();
}

// (Kept as copies by the tests: GCC 13's -Wdangling-reference takes what
// this returns for a reference to the temporary key.)
const std::vector<double>& scores_of(const PairScores& scores, const std::string& key) {
    const auto found = std::ranges::find(scores.by_metric, key, &std::pair<std::string, std::vector<double>>::first);
    if (found == scores.by_metric.end() || found->second.size() != scores.frames.size()) {
        throw std::runtime_error("Missing or incomplete scores for " + key);
    }
    return found->second;
}

// PSNR YUV is (6 Y + Cb + Cr) / 8 of the three planes' PSNRs, and PSNR YUV
// avg. MSE the PSNR of (6 Y + Cb + Cr) / 8 of their MSEs, each worked out
// here from the samples: the chroma's whole samples only (32 x 19 of the 33 x
// 20 an odd 65 x 39 frame has), at the 10-bit peak of 1023.
TEST_F(BundledLibvmaf, PsnrYuvWeighsTheLumaSixTimesTheChroma) {
    const PairScores scores = score_yuv_pairs({"psnr_yuv", "psnr_yuv_mse"}, false);
    const std::vector<double> yuv = scores_of(scores, "psnr_yuv"), yuv_mse = scores_of(scores, "psnr_yuv_mse");
    ASSERT_EQ(yuv.size(), 2U);
    ASSERT_EQ(yuv_mse.size(), 2U);
    for (std::size_t frame = 0; frame < 2; ++frame) {
        SCOPED_TRACE(frame);
        const auto plane_mse = [frame](std::size_t start, int stride, int columns, int rows) {
            double sse = 0;
            for (int row = 0; row < rows; ++row) {
                for (int column = 0; column < columns; ++column) {
                    const auto i = start + static_cast<std::size_t>(row * stride + column);
                    const double difference = yuv_sample(frame, i, false) - yuv_sample(frame, i, true);
                    sse += difference * difference;
                }
            }
            return sse / (columns * rows);
        };
        const auto psnr = [](double mse) { return 10.0 * std::log10(1023.0 * 1023.0 / mse); };
        const double y = plane_mse(0, yuv_width, yuv_width, yuv_height);
        const double cb = plane_mse(luma_samples, 33, 32, 19);
        const double cr = plane_mse(luma_samples + 33 * 20, 33, 32, 19);
        EXPECT_NEAR(yuv[frame], (6 * psnr(y) + psnr(cb) + psnr(cr)) / 8, 1e-6);
        EXPECT_NEAR(yuv_mse[frame], psnr((6 * y + cb + cr) / 8), 1e-6);
        EXPECT_LT(yuv_mse[frame], yuv[frame]);
    }
}

// The 6:1:1 metrics leave PSNR and SSIM as they were (XPSNR's own PSNR
// takes PSNR's place with XPSNR on), and chroma that matches counts as SSIM 1
// and as PSNR's 72 dB ceiling at 10 bits, in PSNR YUV (avg. MSE) as that
// ceiling's error.
TEST_F(BundledLibvmaf, YuvMetricsLeaveTheLumaScoresAsTheyWere) {
    const PairScores luma = score_yuv_pairs({"psnr", "ssim"}, true);
    const PairScores all = score_yuv_pairs({"psnr", "ssim", "xpsnr", "psnr_yuv", "psnr_yuv_mse", "ssim_yuv"}, true);
    const auto psnr = scores_of(luma, "psnr"), ssim = scores_of(luma, "ssim");
    EXPECT_EQ(scores_of(all, "psnr"), psnr);
    EXPECT_EQ(scores_of(all, "ssim"), ssim);
    const auto psnr_yuv = scores_of(all, "psnr_yuv"), ssim_yuv = scores_of(all, "ssim_yuv");
    const auto yuv_mse = scores_of(all, "psnr_yuv_mse");
    ASSERT_EQ(psnr_yuv.size(), psnr.size());
    for (std::size_t i = 0; i < psnr.size(); ++i) {
        EXPECT_NEAR(psnr_yuv[i], (6 * psnr[i] + 2 * 72.0) / 8, 1e-6);
        const auto error = [](double db) { return std::pow(10.0, -db / 10); };
        EXPECT_NEAR(yuv_mse[i], -10 * std::log10((6 * error(psnr[i]) + 2 * error(72.0)) / 8), 1e-6);
        EXPECT_NEAR(ssim_yuv[i], (6 * ssim[i] + 2.0) / 8, 1e-6);
    }
}

// A metric's planes (MetricDefinition::plane_of) are its own planes' scores,
// read in its pass: they leave the metric as it was, Y is the luma's score,
// and (6 Y + U + V) / 8 gives the 6:1:1 metric back. A plane is refused
// where its metric is.
TEST_F(BundledLibvmaf, PlanesAreTheirMetricsPlanes) {
    const PairScores alone = score_yuv_pairs({"psnr", "ssim", "psnr_yuv", "ssim_yuv", "psnr_hvs"}, false);
    const PairScores planes = score_yuv_pairs({"psnr", "ssim", "psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v",
                                               "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v", "psnr_hvs",
                                               "psnr_hvs_y", "psnr_hvs_u", "psnr_hvs_v"},
                                              false);
    for (const char* key : {"psnr", "ssim", "psnr_yuv", "ssim_yuv", "psnr_hvs"}) {
        EXPECT_EQ(scores_of(planes, key), scores_of(alone, key)) << key;
    }
    EXPECT_EQ(scores_of(planes, "psnr_yuv_y"), scores_of(alone, "psnr"));
    EXPECT_EQ(scores_of(planes, "ssim_yuv_y"), scores_of(alone, "ssim"));
    for (const std::string metric : {"psnr_yuv", "ssim_yuv"}) {
        const std::vector<double> y = scores_of(planes, metric + "_y"), u = scores_of(planes, metric + "_u"),
                                  v = scores_of(planes, metric + "_v"), yuv = scores_of(planes, metric);
        ASSERT_EQ(y.size(), yuv.size());
        for (std::size_t i = 0; i < yuv.size(); ++i) {
            // libvmaf gives each score to six decimals.
            EXPECT_NEAR(yuv[i], (6 * y[i] + u[i] + v[i]) / 8, 1e-6) << metric << " frame " << i;
            EXPECT_NE(u[i], y[i]) << metric << ": the chroma differs here, so its score must too";
        }
    }
    EXPECT_EQ(scores_of(planes, "psnr_hvs_v").size(), 2U);
    EXPECT_EQ(cpu_metrics_unfit({"ms_ssim_yuv", "ms_ssim_yuv_u"}, 320, 240, 8, {}).size(), 2U);
}

// VMAF YUV's U and V are the run's VMAF model applied to each chroma plane:
// with only the test's U changed, V scores as identical planes do and U lower.
// Chroma below VMAF's 32 x 32 is refused.
TEST_F(BundledLibvmaf, VmafOfEachChromaPlaneReadsThatPlane) {
    constexpr int width = 128, height = 96, frames = 2;
    constexpr std::size_t luma = width * height, chroma = luma / 4;
    const auto picture = [](std::size_t index, bool change_u) {
        return picture10(width, height, [=](std::size_t i) {
            if (change_u && i >= luma && i < luma + chroma) return std::size_t{512};  // flat U
            return 64 + (i * 7 + index * 13 + (i / width) * 3) % 800;
        });
    };
    const auto scored = [&](bool change_u) {
        CpuScorer scorer(width, height, 10, {"vmaf_yuv_u", "vmaf_yuv_v"}, 1,
                         {.threads = 1, .vmaf_model = "version=vmaf_v0.6.1"});
        for (std::size_t index = 0; index < frames; ++index) {
            scorer.add(picture(index, false), picture(index, change_u));
        }
        return scorer.finish();
    };
    const PairScores same = scored(false), u_changed = scored(true);
    const auto flat = scores_of(u_changed, "vmaf_yuv_u"), original = scores_of(same, "vmaf_yuv_u");
    ASSERT_EQ(flat.size(), static_cast<std::size_t>(frames));
    ASSERT_EQ(original.size(), flat.size());
    EXPECT_EQ(scores_of(u_changed, "vmaf_yuv_v"), scores_of(same, "vmaf_yuv_v"));
    for (std::size_t i = 0; i < frames; ++i) {
        EXPECT_LT(flat[i], original[i]) << "frame " << i;
    }
    EXPECT_EQ(cpu_metrics_unfit({"vmaf_yuv_u", "vmaf_yuv_v"}, 62, 96, 8, {}).size(), 2U);
    EXPECT_TRUE(cpu_metrics_unfit({"vmaf_yuv_u", "vmaf_yuv_v"}, 64, 64, 8, {}).empty());
}

// VMAF and NEG scored by one scorer keep each model's own scores (libvmaf
// keeps them by the model's name), as each alone gives them: of a test
// picture with its contrast raised, NEG's gain limits score lower.
TEST_F(BundledLibvmaf, VmafModelsScoredTogetherKeepTheirOwnScores) {
    constexpr int width = 128, height = 96, frames = 2;
    const PackedFrame packed(width, height, 8);
    const auto picture = [&](int index, double contrast) {
        std::vector<std::uint8_t> bytes(packed.bytes(), 128);  // grey chroma
        for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i) {
            const double detail = 60 * std::sin(0.37 * static_cast<double>(i) + index) *
                                  std::cos(0.21 * static_cast<double>(i / width));
            bytes[i] = static_cast<std::uint8_t>(std::clamp(128 + contrast * detail, 0.0, 255.0));
        }
        return bytes;
    };
    const std::vector<std::pair<std::string, std::string>> models{{"vmaf", "version=vmaf_v0.6.1"},
                                                                  {"vmaf_neg", "version=vmaf_v0.6.1neg"}};
    const auto scored = [&](const std::vector<std::string>& keys) {
        CpuScorer scorer(width, height, 8, keys, 1, {.threads = 1}, models);
        for (int index = 0; index < frames; ++index) {
            scorer.add(picture(index, 1.0), picture(index, 1.3));
        }
        return scorer.finish();
    };
    const PairScores both = scored({"vmaf", "vmaf_neg"});
    const std::vector<double> vmaf = scores_of(both, "vmaf"), neg = scores_of(both, "vmaf_neg");
    ASSERT_EQ(vmaf.size(), static_cast<std::size_t>(frames));
    EXPECT_EQ(vmaf, scores_of(scored({"vmaf"}), "vmaf"));
    EXPECT_EQ(neg, scores_of(scored({"vmaf_neg"}), "vmaf_neg"));
    for (std::size_t i = 0; i < frames; ++i) {
        EXPECT_LT(neg[i], vmaf[i]) << "frame " << i;
    }
}

// The app's metrics a comparison cannot score are refused up front, each with
// its reason, so they fail alone: libvmaf would fail every metric scored with
// them. 160x90 is below MS-SSIM's 176 and CAMBI's 216; DCI 4K is past CAMBI's
// largest window; 14 bits is past PSNR-HVS-M's 12 and not one of CIEDE2000's.
TEST(Libvmaf, MetricsThatCannotScoreAComparisonAreRefusedAlone) {
    const std::vector<std::string> all{"psnr", "ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi", "ciede2000"};
    const auto refused = [&](int width, int height, int bit_depth, CambiInput cambi = {}) {
        std::vector<std::string> keys;
        for (const auto& [key, reason] : cpu_metrics_unfit(all, width, height, bit_depth, cambi)) {
            EXPECT_FALSE(reason.empty()) << key;
            keys.push_back(key);
        }
        return keys;
    };
    EXPECT_EQ(refused(160, 90, 8), (std::vector<std::string>{"cambi", "ms_ssim", "ms_ssim_yuv"}));
    EXPECT_EQ(refused(320, 240, 8), (std::vector<std::string>{"ms_ssim_yuv"}));  // chroma 160x120
    EXPECT_TRUE(refused(1920, 1080, 10).empty());
    EXPECT_EQ(refused(4096, 2160, 10), (std::vector<std::string>{"cambi"}));
    EXPECT_EQ(refused(1920, 1080, 14), (std::vector<std::string>{"ciede2000", "psnr_hvs"}));
}

// CAMBI's score is found under the name libvmaf gives it for its options (an
// 8-bit test video of a smaller size, PQ), so a wrong name fails the scoring;
// and CIEDE2000 of identical pictures (libvmaf's +inf) is a difference of 0.
TEST_F(BundledLibvmaf, CambiWithItsOptionsAndCiedeOfIdenticalPicturesAreScored) {
    constexpr int width = 320, height = 240;
    const auto picture = picture10(width, height, [](std::size_t i) { return 64 + (i / 7) % 512; });  // bands
    for (const CambiInput& cambi : {CambiInput{256, 192, 8, true}, CambiInput{width, height, 10, true}}) {
        CpuScorer scorer(width, height, 10, {"cambi", "ciede2000"}, 1, {.threads = 1, .cambi = cambi});
        scorer.add(picture, picture);
        const PairScores scores = scorer.finish();
        ASSERT_EQ(scores_of(scores, "cambi").size(), 1U) << cambi.width;
        EXPECT_GE(scores_of(scores, "cambi")[0], 0.0);
        EXPECT_EQ(scores_of(scores, "ciede2000"), std::vector<double>{0.0});
    }
}

// CIEDE2000, MS-SSIM and MS-SSIM YUV go to the GPU, CAMBI unless its test
// video is scored at another size or bit depth (options the GPU does not
// take); PQ goes.
TEST(Libvmaf, OnlyTheCpuMetricsTheGpuCalculatesAsLibvmafGoToIt) {
    using Options = std::vector<std::pair<std::string, std::string>>;
    using Keys = std::vector<std::string>;
    const Keys metrics{"psnr", "ciede2000", "ms_ssim", "cambi"};
    EXPECT_EQ(gpu_metrics_of(metrics, Options{{"eotf", "pq"}}), (Keys{"psnr", "ciede2000", "cambi", "ms_ssim"}));
    EXPECT_EQ(gpu_metrics_of(metrics, Options{{"enc_bitdepth", "8"}}), (Keys{"psnr", "ciede2000", "ms_ssim"}));
    EXPECT_EQ(gpu_metrics_of(metrics, Options{{"enc_height", "1080"}, {"enc_width", "1920"}}),
              (Keys{"psnr", "ciede2000", "ms_ssim"}));
    const Keys yuv{"psnr", "ms_ssim", "ms_ssim_yuv", "ms_ssim_yuv_u"};
    EXPECT_EQ(gpu_metrics_of(yuv, {}), (Keys{"psnr", "ms_ssim", "ms_ssim_yuv", "ms_ssim_yuv_u"}));
    EXPECT_EQ(gpu_metrics_of({"psnr", "ssim", "xpsnr", "psnr_hvs"}, {}),
              (Keys{"psnr", "ssim", "xpsnr", "psnr_hvs"}));
    // Those set to the CPU stay there, MS-SSIM's keys together (kept_on_cpu_of).
    VmafOptions options;
    test::put(options.devices, "cambi", MetricDevice::cpu);
    EXPECT_EQ(gpu_metrics_of(metrics, {}, kept_on_cpu_of(metrics, options)), (Keys{"psnr", "ciede2000", "ms_ssim"}));
    test::put(options.devices, "ms_ssim", MetricDevice::cpu);
    test::put(options.devices, "psnr", MetricDevice::cpu);
    EXPECT_EQ(kept_on_cpu_of(yuv, options), (Keys{"psnr", "ms_ssim", "ms_ssim_yuv", "ms_ssim_yuv_u"}));
    EXPECT_TRUE(gpu_metrics_of(yuv, {}, kept_on_cpu_of(yuv, options)).empty());
}

TEST(Libvmaf, TheGpuScoresChromaVmafOfUpToTenBitsWithABuiltInModel) {
    EXPECT_TRUE(chroma_vmaf_fits_gpu(8, "version=vmaf_v0.6.1"));
    EXPECT_TRUE(chroma_vmaf_fits_gpu(10, "version=vmaf_4k_v0.6.1"));
    EXPECT_FALSE(chroma_vmaf_fits_gpu(12, "version=vmaf_v0.6.1"));
    EXPECT_FALSE(chroma_vmaf_fits_gpu(8, "path=vmaf_v0.6.1.json"));
}

// The pool holds a pair per busy libvmaf thread plus one: 8 threads for light
// metrics, 12 for PSNR-HVS-M, every thread for a heavy metric beside it; and
// 4K 10-bit pictures with chroma come to as many pairs as their memory allows.
TEST(Libvmaf, ThePicturePoolFollowsTheSlowestMetric) {
    EXPECT_EQ(cpu_metrics_cost({"psnr", "ssim"}), CpuMetricsCost::light);
    EXPECT_EQ(cpu_metrics_cost({"psnr", "psnr_hvs"}), CpuMetricsCost::medium);
    EXPECT_EQ(cpu_metrics_cost({"psnr_hvs", "ms_ssim_yuv_u"}), CpuMetricsCost::heavy);
    EXPECT_EQ(cpu_metrics_cost({"psnr", "vmaf_neg"}), CpuMetricsCost::heavy);
    EXPECT_TRUE(cpu_metrics_read_chroma({"vmaf", "vmaf_v1"}));
    EXPECT_FALSE(cpu_metrics_read_chroma({"vmaf", "vmaf_neg", "psnr"}));
    EXPECT_EQ(cpu_pairs(1920, 1080, 8, 24, false, true, CpuMetricsCost::light), 9);
    EXPECT_EQ(cpu_pairs(1920, 1080, 8, 24, false, true, CpuMetricsCost::medium), 13);
    EXPECT_EQ(cpu_pairs(1920, 1080, 8, 24, false, true, CpuMetricsCost::heavy), 25);
    EXPECT_EQ(cpu_pairs(1920, 1080, 8, 4, false, true, CpuMetricsCost::medium), 5);
    EXPECT_EQ(cpu_pairs(3840, 2160, 10, 24, false, true, CpuMetricsCost::medium), 13);
    EXPECT_EQ(cpu_pairs(3840, 2160, 10, 24, false, true, CpuMetricsCost::light), 6);
}

// MS-SSIM alone gets a frame thread for every three threads and the rest as
// helpers; beside other metrics, only the threads that the pictures' memory
// leaves without a pair (8K 10-bit pictures leave 6 pairs of 24 threads);
// other metrics get no helpers.
TEST(Libvmaf, MsSsimSharesEachPairWithTwoHelpers) {
    const auto split = [](int width, int height, const std::vector<std::string>& metrics, int threads = 24) {
        const CpuThreads t = cpu_threads(width, height, 10, threads, metrics, false);
        return std::array<int, 3>{t.pairs, static_cast<int>(t.frame_threads), static_cast<int>(t.helpers)};
    };
    EXPECT_EQ(split(3840, 2160, {"ms_ssim"}), (std::array<int, 3>{9, 8, 16}));
    EXPECT_EQ(split(3840, 2160, {"ms_ssim", "ms_ssim_yuv_u"}), (std::array<int, 3>{9, 8, 16}));
    EXPECT_EQ(split(3840, 2160, {"ms_ssim"}, 1), (std::array<int, 3>{2, 1, 0}));
    EXPECT_EQ(split(3840, 2160, {"ms_ssim"}, 2), (std::array<int, 3>{2, 1, 1}));
    EXPECT_EQ(split(3840, 2160, {"ms_ssim"}, 4), (std::array<int, 3>{3, 2, 2}));
    EXPECT_EQ(split(3840, 2160, {"cambi", "ms_ssim"}), (std::array<int, 3>{25, 24, 0}));
    EXPECT_EQ(split(7680, 4320, {"ms_ssim"}), (std::array<int, 3>{6, 6, 18}));
    EXPECT_EQ(split(7680, 4320, {"psnr", "ms_ssim_yuv_u"}), (std::array<int, 3>{6, 6, 18}));
    EXPECT_EQ(split(7680, 4320, {"cambi"}), (std::array<int, 3>{6, 6, 0}));
    EXPECT_EQ(split(3840, 2160, {}), (std::array<int, 3>{2, 2, 0}));
}

// "Auto" threads: all of them, but three quarters for MS-SSIM alone where 8 or more cores run two threads each.
TEST(Libvmaf, MsSsimAloneLeavesAQuarterOfTheThreadsOfCoresThatRunTwo) {
    const std::vector<std::string> ms_ssim{"ms_ssim", "ms_ssim_yuv_u"};
    EXPECT_EQ(automatic_cpu_threads(ms_ssim, 16, 8), 12);
    EXPECT_EQ(automatic_cpu_threads(ms_ssim, 12, 6), 12);
    EXPECT_EQ(automatic_cpu_threads(ms_ssim, 20, 14), 20);  // 6 cores with two threads, 8 with one
    EXPECT_EQ(automatic_cpu_threads(ms_ssim, 24, 24), 24);
    EXPECT_EQ(automatic_cpu_threads(ms_ssim, 16, 0), 16);  // cores unknown
    EXPECT_EQ(automatic_cpu_threads({"vmaf", "ms_ssim"}, 16, 8), 16);
    EXPECT_LE(platform::physical_cores(), platform::logical_cores());
}

// Two pictures taken from libvmaf's pool go back to it when the work on them fails, and once scored are libvmaf's. This
// pool holds two pairs, as libvmaf keeps the last source picture scored until the next: one pair never given back would
// leave a later one, and libvmaf's end, waiting for ever (the test then runs into its time limit).
TEST_F(BundledLibvmaf, APairOfThePoolGoesBackWhenItsWorkFails) {
    const Libvmaf& library = libvmaf();
    LibvmafHandles handles(library);
    handles.start(0, 1);
    check_libvmaf(library.use_feature(handles.context, "psnr", nullptr), "Starting psnr");
    check_libvmaf(library.preallocate_pictures(handles.context, {{64, 64, 8, VMAF_PIX_FMT_YUV400P}, 4}), "The pool");
    for (int failure = 0; failure < 3; ++failure) {
        EXPECT_THROW(
            {
                const PooledPair pair(library, handles.context);
                throw LibvmafError("its pictures could not be filled");
            },
            LibvmafError);
    }
    for (unsigned frame = 0; frame < 3; ++frame) {
        PooledPair pair(library, handles.context);
        std::memset(pair.reference.data[0], 100, static_cast<std::size_t>(pair.reference.stride[0]) * 64);
        std::memset(pair.distorted.data[0], 110, static_cast<std::size_t>(pair.distorted.stride[0]) * 64);
        pair.score(frame);
    }
    check_libvmaf(library.read_pictures(handles.context, nullptr, nullptr, 0), "Finishing");
    double psnr = 0;
    check_libvmaf(library.feature_score_at_index(handles.context, "psnr_y", &psnr, 2), "Reading psnr");
    EXPECT_NEAR(psnr, 20 * std::log10(255.0 / 10), 1e-6);  // every sample 10 apart
}

// A model libvmaf does not have is an error that says what failed.
TEST_F(BundledLibvmaf, AnUnknownModelIsAnError) {
    const auto message = test::rejection<LibvmafError>([] { predict_scores("vmaf_no_such_model", {0}, {}); });
    EXPECT_TRUE(message.starts_with("Loading the vmaf_no_such_model model failed (libvmaf error ")) << message;
}

}  // namespace
}  // namespace vml

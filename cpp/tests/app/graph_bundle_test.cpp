// Graph archive names, bitrate sources and deferred rendering.
#include "graph_bundle.h"
#include "series_colors.h"
#include "window_helpers.h"

#include "vml/platform/system.h"

#include <QColor>
#include <QImage>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vml::app {
namespace {

BundleVideo video(const char* path, const char* label = "") {
    return BundleVideo{nullptr, QString::fromUtf8(label), std::filesystem::path(path)};
}

TEST(GraphBundle, EachVideosFilesAreNamedAfterItAndNamesAreNotShared) {
    EXPECT_EQ(bundle_names({video("a/Film CRF18.mkv", "Film CRF18"), video("a/Film CRF20.mkv")}),
              (std::vector<QString>{"Film CRF18", "Film CRF20"}));
    EXPECT_EQ(bundle_names({video("x264/Film.mkv"), video("x265/Film.mkv"), video("x265/Other.mkv")}),
              (std::vector<QString>{"Film (x264)", "Film (x265)", "Other"}));
    EXPECT_EQ(bundle_names({video("enc/Film.mkv"), video("enc/Film.mkv")}),
              (std::vector<QString>{"Film (enc)", "Film (enc) 2"}));
    // Case-only differences collide on Windows (issue #131).
    const std::vector<QString> cased = bundle_names({video("x264/Film.mkv"), video("x265/film.mkv")});
    ASSERT_EQ(cased.size(), 2U);
    EXPECT_NE(platform::name_as_compared(cased[0].toStdString()), platform::name_as_compared(cased[1].toStdString()));
#ifdef _WIN32
    EXPECT_EQ(cased, (std::vector<QString>{"Film (x264)", "film (x265)"}));
    EXPECT_EQ(bundle_names({video("enc/Film.mkv"), video("ENC/film.mkv")}),
              (std::vector<QString>{"Film (enc)", "film (ENC) 2"}));
#endif
    // Sanitising "a?b" and "a_b" produces the same stem.
    EXPECT_EQ(bundle_names({video("x/a.mkv", "a?b"), video("y/a_b.mkv")}),
              (std::vector<QString>{"a?b (x)", "a_b (y)"}));
    EXPECT_EQ(file_safe("VMAF: a/b <c>?"), "VMAF_ a_b _c__");
}

TEST(GraphBundle, BitrateIsReadFromTheFilesWhereTheyAreNow) {
    // Keep the probed rates after a move. The resolution test adds no physical file.
    const auto saved = [](const char* distorted, bool resample = false) {
        auto result = std::make_shared<ComparisonResult>();
        result->source_info.path = "old/ref.mkv";
        result->source_info.fps = 24.0;
        result->distorted_info.path = distorted;
        result->distorted_info.fps = 25.0;
        if (resample) result->resample_target = ResampleTarget{};
        return result;
    };
    const std::vector<BundleVideo> videos{
        {saved("old/crf20.mkv"), "crf20", "new/crf20.mkv"},
        {saved("old/ref.mkv", true), "720p", "new/ref.mkv"},
        {saved("old/crf24.mkv"), "crf24", "new/crf24.mkv"},
    };
    const std::vector<VideoInfo> files = bitrate_files("new/ref.mkv", videos);
    ASSERT_EQ(files.size(), 3u);
    EXPECT_EQ(files[0].path, std::filesystem::path("new/ref.mkv"));
    EXPECT_EQ(files[0].fps, 24.0);
    EXPECT_EQ(files[1].path, std::filesystem::path("new/crf20.mkv"));
    EXPECT_EQ(files[1].fps, 25.0);
    EXPECT_EQ(files[2].path, std::filesystem::path("new/crf24.mkv"));
    EXPECT_TRUE(bitrate_files("new/ref.mkv", {}).empty());
}

// An older saved encode and its replacement share a name but need separate bitrate keys (issue #134).
TEST(GraphBundle, ComparisonsOfOneFileNameEachDrawTheirOwnBitrate) {
    auto result = std::make_shared<ComparisonResult>();
    result->source_info.path = "ref.mkv";
    result->distorted_info.path = "enc.mkv";
    const auto own = [](const std::filesystem::path& folder, bool, const std::filesystem::path&) {
        return folder == "cache/newer";
    };
    const auto load = [](const std::filesystem::path& folder, bool reference, const std::filesystem::path& file) {
        SavedBitrate saved;
        saved.info.path = file;
        saved.info.codec_name = folder.filename().string() + (reference ? " reference" : "");
        return std::optional(saved);
    };
    const auto check = [&](const char* order, std::vector<BundleVideo> videos, bool newer_first) {
        SCOPED_TRACE(order);
        const SavedBitrates saved = saved_bitrates(videos, "ref.mkv", own, load);
        const auto& newer = videos[newer_first ? 0 : 1];
        const auto& older = videos[newer_first ? 1 : 0];
        EXPECT_EQ(newer.bitrate_path(), std::filesystem::path("enc.mkv"));
        EXPECT_NE(older.bitrate_path(), newer.bitrate_path());
        EXPECT_EQ(older.path, std::filesystem::path("enc.mkv"));
        EXPECT_FALSE(saved.contains(newer.bitrate_path()));
        ASSERT_TRUE(saved.contains(older.bitrate_path()));
        ASSERT_TRUE(saved.at(older.bitrate_path()));
        EXPECT_EQ(saved.at(older.bitrate_path())->info.codec_name, "older");
        // The first comparison supplies the reference.
        EXPECT_EQ(saved.contains("ref.mkv"), !newer_first);
        EXPECT_EQ(saved.size(), newer_first ? 1U : 2U);
        const auto files = bitrate_files("ref.mkv", videos, saved);
        ASSERT_EQ(files.size(), newer_first ? 2U : 1U);
        EXPECT_EQ(files.front().path, std::filesystem::path(newer_first ? "ref.mkv" : "enc.mkv"));
        EXPECT_EQ(files.back().path, std::filesystem::path("enc.mkv"));
    };
    BundleVideo current{result, "enc", "enc.mkv"}, old = current;
    current.saved_folder = "cache/newer";
    old.saved_folder = "cache/older";
    check("newer first", {current, old}, true);
    check("older first", {old, current}, false);
    old.label = "old";
    check("live first", {{result, "live", "enc.mkv"}, old}, true);
}

// A video's frames scored by each of `metrics`.
BundleVideo scored(const char* path, const std::vector<std::string>& metrics) {
    auto result = std::make_shared<ComparisonResult>();
    result->distorted = path;
    for (const std::string& metric : metrics) {
        result->metric_results.add(
            FrameMetricResult{metric, {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {40.0F, 30.0F, 40.0F}, {}});
    }
    return {result, {}, path};
}

TEST(GraphBundle, GraphsShowTheirOwnVideosInTheColoursAtTheStart) {
    const QColor magenta(255, 0, 255), green(0, 200, 0), later(0, 0, 255);
    VideoColors colors;
    colors.pick("a.mkv", magenta, std::nullopt);
    colors.pick("b.mkv", green, std::nullopt);
    const std::vector<BundlePicture> graphs =
        metric_graphs({scored("a.mkv", {"psnr"}), scored("b.mkv", {"psnr", "ssim"})},
                      {&colors, theme::chart_colours(false), {200, 120}}, true);
    // Change both colours before drawing any of the deferred pictures.
    colors.pick("a.mkv", later, std::nullopt);
    colors.pick("b.mkv", later, std::nullopt);
    struct Picture { const char* name; bool a; bool b; };
    const std::vector<Picture> expected{
        {"a - PSNR.png", true, false}, {"b - PSNR.png", false, true}, {"b - SSIM.png", false, true},
        {"All test videos - PSNR.png", true, true}, {"All test videos - SSIM.png", false, true}};
    ASSERT_EQ(graphs.size(), expected.size());
    for (std::size_t i = 0; i < graphs.size(); ++i) {
        const auto& [name, a, b] = expected[i];
        SCOPED_TRACE(name);
        EXPECT_EQ(graphs[i].name, name);
        const auto png = QByteArray::fromStdString(graphs[i].draw());
        const auto image = QImage::fromData(png, "PNG").convertToFormat(QImage::Format_RGB32);
        if (image.isNull()) {
            ADD_FAILURE() << "Invalid PNG";
            continue;
        }
        const auto* pixels = reinterpret_cast<const QRgb*>(image.constBits());
        const auto* end = pixels + static_cast<std::ptrdiff_t>(image.width()) * image.height();
        const auto shows = [&](QColor colour) { return std::find(pixels, end, colour.rgb()) != end; };
        EXPECT_EQ(shows(magenta), a);
        EXPECT_EQ(shows(green), b);
        EXPECT_FALSE(shows(later));
    }
}

}  // namespace
}  // namespace vml::app

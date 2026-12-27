// The names a graph export gives its videos' files (graph_bundle.h): each
// video's own, made unique by its folder, then by a number, and fit for a
// file name; the files whose bitrate it reads; and the graphs it draws.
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
    // Different names: each its label, or its file's name without one.
    EXPECT_EQ(bundle_names({video("a/Film CRF18.mkv", "Film CRF18"), video("a/Film CRF20.mkv")}),
              (std::vector<QString>{"Film CRF18", "Film CRF20"}));
    // The same name in two folders: each with its folder's.
    EXPECT_EQ(bundle_names({video("x264/Film.mkv"), video("x265/Film.mkv"), video("x265/Other.mkv")}),
              (std::vector<QString>{"Film (x264)", "Film (x265)", "Other"}));
    // The same name in the same folder (two rows of one file): numbered.
    EXPECT_EQ(bundle_names({video("enc/Film.mkv"), video("enc/Film.mkv")}),
              (std::vector<QString>{"Film (enc)", "Film (enc) 2"}));
    // Names of one file as the system compares them (issue #131): on Windows
    // "Film" and "film" are one file, or one folder, so they are told apart
    // as the same name is.
    const std::vector<QString> cased = bundle_names({video("x264/Film.mkv"), video("x265/film.mkv")});
    EXPECT_NE(platform::name_as_compared(cased[0].toStdString()), platform::name_as_compared(cased[1].toStdString()));
#ifdef _WIN32
    EXPECT_EQ(cased, (std::vector<QString>{"Film (x264)", "film (x265)"}));
    EXPECT_EQ(bundle_names({video("enc/Film.mkv"), video("ENC/film.mkv")}),
              (std::vector<QString>{"Film (enc)", "film (ENC) 2"}));
#endif
    // Or once fit for a file name: "a?b" and "a_b" are both a_b.
    EXPECT_EQ(bundle_names({video("x/a.mkv", "a?b"), video("y/a_b.mkv")}),
              (std::vector<QString>{"a?b (x)", "a_b (y)"}));
    EXPECT_EQ(file_safe("VMAF: a/b <c>?"), "VMAF_ a_b _c__");
}

TEST(GraphBundle, BitrateIsReadFromTheFilesWhereTheyAreNow) {
    // Saved scores found for files moved since: their result names the old
    // paths. The bitrate is read where the export looks it up, the files'
    // paths now, with the rest of what was probed kept; a resolution test,
    // which has no file of its own, adds none.
    const auto saved = [](const char* source, const char* distorted, bool resample) {
        auto result = std::make_shared<ComparisonResult>();
        result->source_info.path = source;
        result->source_info.fps = 24.0;
        result->distorted_info.path = distorted;
        result->distorted_info.fps = 25.0;
        if (resample) {
            result->resample_target = ResampleTarget{};
        }
        return std::shared_ptr<const ComparisonResult>(std::move(result));
    };
    const std::vector<BundleVideo> videos{
        {saved("old/ref.mkv", "old/crf20.mkv", false), "crf20", "new/crf20.mkv"},
        {saved("old/ref.mkv", "old/ref.mkv", true), "720p", "new/ref.mkv"},
        {saved("old/ref.mkv", "old/crf24.mkv", false), "crf24", "new/crf24.mkv"},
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

// Issue #134: two saved comparisons of one file name, an older encode
// replaced since by the newer, exported together: each draws its own
// bitrate, whichever comes first. The newer's is read from the file; the
// older's, as saved, under a key of its own, with which no file is read.
// (Keyed by path, the older's saved bitrate was drawn for both.)
TEST(GraphBundle, ComparisonsOfOneFileNameEachDrawTheirOwnBitrate) {
    auto result = std::make_shared<ComparisonResult>();
    result->source_info.path = "ref.mkv";
    result->distorted_info.path = "enc.mkv";
    const std::shared_ptr<const ComparisonResult> scored = result;
    const auto own = [](const std::filesystem::path& folder, bool, const std::filesystem::path&) {
        return folder == "cache/newer";
    };
    const auto load = [](const std::filesystem::path& folder, bool reference, const std::filesystem::path& file) {
        SavedBitrate saved;
        saved.info.path = file;
        saved.info.codec_name = folder.filename().string() + (reference ? " reference" : "");
        return std::optional(saved);
    };
    for (const bool newer_first : {true, false}) {
        std::vector<BundleVideo> videos{{scored, "enc", "enc.mkv"}, {scored, "enc", "enc.mkv"}};
        videos[0].saved_folder = "cache/newer";
        videos[1].saved_folder = "cache/older";
        if (!newer_first) std::swap(videos[0], videos[1]);
        const SavedBitrates saved = saved_bitrates(videos, "ref.mkv", own, load);
        const BundleVideo& newer = videos[newer_first ? 0 : 1];
        const BundleVideo& older = videos[newer_first ? 1 : 0];
        EXPECT_EQ(newer.bitrate_path(), std::filesystem::path("enc.mkv"));
        EXPECT_NE(older.bitrate_path(), newer.bitrate_path());
        EXPECT_EQ(older.path, std::filesystem::path("enc.mkv"));  // its name and folder in the export
        ASSERT_TRUE(saved.contains(older.bitrate_path()));
        EXPECT_EQ(saved.at(older.bitrate_path())->info.codec_name, "older");
        EXPECT_FALSE(saved.contains(newer.bitrate_path()));
        // The reference, the first's: read from the file where it is its own.
        EXPECT_EQ(saved.contains("ref.mkv"), !newer_first);
        const std::vector<VideoInfo> files = bitrate_files("ref.mkv", videos, saved);
        ASSERT_EQ(files.size(), newer_first ? 2u : 1u);
        EXPECT_EQ(files.front().path, std::filesystem::path(newer_first ? "ref.mkv" : "enc.mkv"));
        EXPECT_EQ(files.back().path, std::filesystem::path("enc.mkv"));  // the newer's: read from the file
    }
    std::vector<BundleVideo> mixed{{scored, "live", "enc.mkv"}, {scored, "old", "enc.mkv"}};
    mixed[1].saved_folder = "cache/older";
    const auto saved = saved_bitrates(mixed, "ref.mkv", own, load);
    ASSERT_EQ(saved.size(), 1u);
    EXPECT_FALSE(saved.contains(mixed.front().bitrate_path()));
    EXPECT_EQ(saved.at(mixed.back().bitrate_path())->info.codec_name, "older");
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

QImage image_of(const std::string& png) {
    return QImage::fromData(QByteArray::fromStdString(png), "PNG").convertToFormat(QImage::Format_RGB32);
}

// Whether `color` is drawn in `image` (image_of).
bool shows(const QImage& image, const QColor& color) {
    const auto* const pixels = reinterpret_cast<const QRgb*>(image.constBits());
    return std::count(pixels, pixels + static_cast<std::ptrdiff_t>(image.width()) * image.height(), color.rgb()) > 0;
}

// A graph for each metric a video has, then the videos together: each with
// its own lines alone, in the colours they had when the export started,
// whatever is picked while it is drawn.
TEST(GraphBundle, GraphsShowTheirOwnVideosInTheColoursAtTheStart) {
    const QColor magenta(255, 0, 255), green(0, 200, 0), later(0, 0, 255);
    VideoColors colors;
    colors.pick("a.mkv", magenta, std::nullopt);
    colors.pick("b.mkv", green, std::nullopt);
    const std::vector<BundlePicture> graphs =
        metric_graphs({scored("a.mkv", {"psnr"}), scored("b.mkv", {"psnr", "ssim"})},
                      {&colors, theme::chart_colours(false), {200, 120}}, true);
    std::vector<std::string> names;
    for (const BundlePicture& graph : graphs) {
        names.push_back(graph.name);
    }
    const std::string psnr = file_safe(qt_text(find_metric("psnr")->label)).toStdString() + ".png";
    const std::string ssim = file_safe(qt_text(find_metric("ssim")->label)).toStdString() + ".png";
    ASSERT_EQ(names, (std::vector<std::string>{"a - " + psnr, "b - " + psnr, "b - " + ssim, "All test videos - " + psnr,
                                               "All test videos - " + ssim}));
    colors.pick("a.mkv", later, std::nullopt);
    colors.pick("b.mkv", later, std::nullopt);
    const QImage of_b = image_of(graphs[1].draw());
    EXPECT_TRUE(shows(of_b, green));
    EXPECT_FALSE(shows(of_b, magenta));
    EXPECT_FALSE(shows(of_b, later));
    const QImage together = image_of(graphs[3].draw());
    EXPECT_TRUE(shows(together, green));
    EXPECT_TRUE(shows(together, magenta));
    EXPECT_FALSE(shows(together, later));
}

}  // namespace
}  // namespace vml::app

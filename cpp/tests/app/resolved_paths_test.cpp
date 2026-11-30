// A video's path is resolved once (resolved_paths.h): the keys Metric Graphs
// and Bitrate Viewer ask for on the window's thread, as each metric's scores
// arrive, no longer wait on a busy share each time.
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "resolved_paths.h"

namespace vml::app {
namespace {

TEST(ResolvedPaths, EachPathIsResolvedOnce) {
    int resolves = 0;
    ResolvedPaths paths([&resolves](const std::filesystem::path& path) {
        ++resolves;
        return std::filesystem::path("resolved") / path.filename();
    });
    const std::filesystem::path video = "share/video.mkv";
    EXPECT_EQ(paths.resolved(video), std::filesystem::path("resolved") / "video.mkv");
    EXPECT_EQ(paths.resolved(video), std::filesystem::path("resolved") / "video.mkv");
    EXPECT_EQ(resolves, 1);
    paths.resolved("share/other.mkv");
    EXPECT_EQ(resolves, 2);

    // Past the most kept, the kept ones are forgotten, and resolved again.
    for (std::size_t i = 0; i < ResolvedPaths::most_kept; ++i) {
        paths.resolved("share/" + std::to_string(i) + ".mkv");
    }
    paths.resolved(video);
    EXPECT_EQ(resolves, 3 + static_cast<int>(ResolvedPaths::most_kept));
}

}  // namespace
}  // namespace vml::app

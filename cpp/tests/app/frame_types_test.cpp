#include "frame_types.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "ffmpeg_runtime.h"

namespace vml::app {
namespace {

TEST(FrameTypes, GoInPresentationOrderOnlyIfEveryFrameMatches) {
    // Decode order I P B, shown I B P, as ffprobe's packets are sorted.
    const std::vector<ReadFrame> frames{
        {0.0, 0, 100, frame_type_i}, {2.0, 100, 50, frame_type_p}, {1.0, 150, 20, frame_type_b}};
    const std::vector<long long> shown{100, 20, 50};
    EXPECT_EQ(types_matching_frames(frames, false, shown),
              (std::vector<std::uint8_t>{frame_type_i, frame_type_b, frame_type_p}));
    // A raw stream's order is what it was read in: these sizes then do not match.
    EXPECT_TRUE(types_matching_frames(frames, true, shown).empty());
    const std::vector<long long> other_size{100, 21, 50};
    EXPECT_TRUE(types_matching_frames(frames, false, other_size).empty());
    const std::vector<long long> fewer{100, 20};
    EXPECT_TRUE(types_matching_frames(frames, false, fewer).empty());
}

// Parse the VVC packets without invoking the decoder that crashes on this stream.
// #205: the Bitrate tab can save an empty answer for a complete mismatch, but
// must leave incomplete reads eligible for retry.
TEST(FrameTypes, OnlyCompleteVvcReadsGiveAnAnswer) {
    if (load_ffmpeg_libraries().has_value()) {
        GTEST_SKIP() << "the bundled FFmpeg libraries are not there";
    }
    const std::filesystem::path path = std::string(VML_TEST_MEDIA_DIR) + "/vvc_gray_afgs1_chroma.266";
    const auto bytes = static_cast<long long>(std::filesystem::file_size(path));
    const BitrateData data = bitrate_data(path, {0.0}, {1.0 / 24}, {bytes}, {true});
    const BitrateData other = bitrate_data(path, {0.0}, {1.0 / 24}, {bytes + 1}, {true});
    const auto read = [](const std::filesystem::path& input, const BitrateData& expected, bool cancelled = false) {
        VideoInfo info;
        info.path = input;
        CancelToken cancel;
        if (cancelled) cancel.cancel();
        FrameTypeReader reader(info, cancel);
        return reader.types_of(expected);
    };
    EXPECT_EQ(read(path, data), std::vector<std::uint8_t>{frame_type_i});
    EXPECT_EQ(read(path.parent_path() / "no such file.266", data), std::nullopt);
    EXPECT_EQ(read(path, other), std::vector<std::uint8_t>{});
    EXPECT_EQ(read(path, data, true), std::nullopt) << "cancelled before reading";
}

}  // namespace
}  // namespace vml::app

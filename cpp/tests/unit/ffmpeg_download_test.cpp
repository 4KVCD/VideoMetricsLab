#include "vml/ffmpeg_download.h"

#include <miniz.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "test_scopes.h"

namespace vml {
namespace {

std::string release(std::string tag, std::string archive, std::string digest) {
    return R"({"tag_name":")" + tag + R"(","assets":[{"name":")" + archive +
           R"(","size":264268459,"digest":")" + digest +
           R"(","browser_download_url":"https://github.com/GyanD/codexffmpeg/releases/download/)" + tag + "/" +
           archive + R"("}]})";
}

TEST(FfmpegDownload, SelectsOnlyTheMatchingFullRelease) {
    const std::string digest = "sha256:" + std::string(64, 'A');
    for (const std::string tag : {"9.1", "9.0.2", "10.0"}) {
        const auto build = choose_ffmpeg_build(release(tag, "ffmpeg-" + tag + "-full_build.zip", digest));
        ASSERT_TRUE(build);
        EXPECT_EQ(build->version, tag);
        EXPECT_EQ(build->size, 264268459);
        EXPECT_EQ(build->sha256, std::string(64, 'a'));
    }
    for (const std::string tag : {"8.1", "2026-12-03-git-979c397ce7", "99999999999.0", "9.1-rc1"}) {
        EXPECT_FALSE(choose_ffmpeg_build(release(tag, "ffmpeg-" + tag + "-full_build.zip", digest)));
    }
    for (const char* name : {"ffmpeg-9.1-essentials_build.zip", "ffmpeg-9.1-full_build-shared.zip",
                             "ffmpeg-9.0-full_build.zip", "ffmpeg-9.1-full_build.7z"}) {
        EXPECT_FALSE(choose_ffmpeg_build(release("9.1", name, digest)));
    }
    for (const char* invalid : {"", "md5:0123", "sha256:abc"}) {
        const auto build = choose_ffmpeg_build(release("9.1", "ffmpeg-9.1-full_build.zip", invalid));
        ASSERT_TRUE(build);
        EXPECT_TRUE(build->sha256.empty());
    }
    for (const char* answer : {"", "not json", "{}", R"({"assets": 3})", R"({"message": "API rate limit exceeded"})"}) {
        EXPECT_FALSE(choose_ffmpeg_build(answer)) << answer;
    }
}

// A build's zip with these entries, written to `file`.
void write_zip(const std::filesystem::path& file, const std::vector<std::pair<std::string, std::string>>& entries) {
    mz_zip_archive zip{};
    ASSERT_TRUE(mz_zip_writer_init_heap(&zip, 0, 0));
    for (const auto& [name, data] : entries) {
        ASSERT_TRUE(mz_zip_writer_add_mem(&zip, name.c_str(), data.data(), data.size(), MZ_DEFAULT_LEVEL));
    }
    void* archive = nullptr;
    size_t size = 0;
    ASSERT_TRUE(mz_zip_writer_finalize_heap_archive(&zip, &archive, &size));
    const std::unique_ptr<void, decltype(&mz_free)> bytes(archive, mz_free);
    mz_zip_writer_end(&zip);
    test::write_fixture(file, {static_cast<const char*>(bytes.get()), size});
}

std::string contents(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

// Only ffmpeg.exe and ffprobe.exe come out of the zip's bin folder,
// replacing older ones; a zip without one, or a Cancel, leaves the folder
// as it was.
TEST(FfmpegDownload, UnpacksOnlyTheTwoPrograms) {
    const test::Folder folder;
    const std::filesystem::path out = folder / "ffmpeg folder";
    std::filesystem::create_directories(out);
    test::write_fixture(out / "ffmpeg.exe", "old");
    write_zip(folder / "build.zip", {{"ffmpeg-9.1-full_build/bin/ffmpeg.exe", std::string(70'000, 'f')},
                                     {"ffmpeg-9.1-full_build/bin/ffprobe.exe", "probe"},
                                     {"ffmpeg-9.1-full_build/bin/ffplay.exe", "play"},
                                     {"ffmpeg-9.1-full_build/doc/ffmpeg.html", "doc"}});
    unpack_ffmpeg(folder / "build.zip", out, CancelToken());
    EXPECT_EQ(contents(out / "ffmpeg.exe"), std::string(70'000, 'f'));
    EXPECT_EQ(contents(out / "ffprobe.exe"), "probe");
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(out)) {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    EXPECT_EQ(names, (std::vector<std::string>{"ffmpeg.exe", "ffprobe.exe"}));

    // Not "<top>/bin/": not taken, so the zip lacks ffprobe.exe.
    test::write_fixture(out / "ffmpeg.exe", "old");
    write_zip(folder / "bad.zip", {{"top/bin/ffmpeg.exe", "new"}, {"../bin/ffprobe.exe", "x"}, {"a/b/bin/ffprobe.exe", "x"}});
    EXPECT_THROW(unpack_ffmpeg(folder / "bad.zip", out, CancelToken()), FfmpegUnpackError);
    EXPECT_EQ(contents(out / "ffmpeg.exe"), "old");
    EXPECT_FALSE(std::filesystem::exists(out / "ffmpeg.exe.part"));

    CancelToken cancelled;
    cancelled.cancel();
    EXPECT_THROW(unpack_ffmpeg(folder / "build.zip", out, cancelled), Cancelled);
    EXPECT_EQ(contents(out / "ffmpeg.exe"), "old");
    EXPECT_FALSE(std::filesystem::exists(out / "ffmpeg.exe.part"));

    test::write_verified_fixture(folder / "not.zip", "not a zip");
    EXPECT_THROW(unpack_ffmpeg(folder / "not.zip", out, CancelToken()), FfmpegUnpackError);
}

}  // namespace
}  // namespace vml

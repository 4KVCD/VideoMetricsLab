// Video Compare's file checks (file_checks.h): a file is read from the disk
// once, then given from what was read, and read again off the window's thread
// once that is old, so that switching tabs does not wait on a busy share.
#include <gtest/gtest.h>

#include <filesystem>
#include <map>
#include <vector>

#include "file_checks.h"

namespace vml::app {
namespace {

struct FakeDisk {
    std::map<std::filesystem::path, FileChecks::Facts> files;
    int reads = 0;
    std::vector<std::filesystem::path> rereads;
    double now = 100.0;

    FileChecks checks() {
        return FileChecks([this](const std::filesystem::path& path) { rereads.push_back(path); },
                          [this](const std::filesystem::path& path) {
                              ++reads;
                              const auto found = files.find(path);
                              return found == files.end() ? FileChecks::Facts{false, path.string()} : found->second;
                          },
                          [this] { return now; });
    }
};

TEST(FileChecks, AFileFoundIsReadOnceThenRereadOffTheWindowsThread) {
    FakeDisk disk;
    const std::filesystem::path video = "share/video.mkv";
    disk.files[video] = {true, "share/video.mkv|100|1"};
    FileChecks checks = disk.checks();

    EXPECT_EQ(checks.facts(video), disk.files[video]);
    EXPECT_EQ(disk.reads, 1);
    disk.now += 1.0;
    EXPECT_EQ(checks.facts(video), disk.files[video]);
    EXPECT_EQ(disk.reads, 1);
    EXPECT_TRUE(disk.rereads.empty());

    // Old: given as it was, and read again elsewhere, once until done.
    disk.now += FileChecks::refresh_seconds;
    disk.files[video] = {true, "share/video.mkv|200|2"};
    EXPECT_EQ(checks.facts(video).identity, "share/video.mkv|100|1");
    EXPECT_EQ(checks.facts(video).identity, "share/video.mkv|100|1");
    EXPECT_EQ(disk.reads, 1);
    ASSERT_EQ(disk.rereads.size(), 1U);
    checks.read_done(video, disk.files[video]);
    EXPECT_EQ(checks.facts(video).identity, "share/video.mkv|200|2");

    // A reread not done (cancelled) is asked for again at the next ask.
    disk.now += FileChecks::refresh_seconds;
    checks.facts(video);
    checks.read_done(video, std::nullopt);
    checks.facts(video);
    EXPECT_EQ(disk.rereads.size(), 3U);

    // Found gone: forgotten, so the next ask looks on the disk at once.
    disk.files.erase(video);
    checks.read_done(video, FileChecks::Facts{false, video.string()});
    EXPECT_FALSE(checks.facts(video).found);
    EXPECT_EQ(disk.reads, 2);
    EXPECT_FALSE(checks.facts(video).found);
    EXPECT_EQ(disk.reads, 3);
}

// KI-3: a missing file put back was seen only at the next ask, and nothing
// asked while Video Compare sat showing it missing. Looked for again, it is
// read off the window's thread, once at a time, and given found from then.
TEST(FileChecks, AMissingFileLookedForAgainIsFoundOffTheWindowsThread) {
    FakeDisk disk;
    const std::filesystem::path video = "share/video.mkv";
    FileChecks checks = disk.checks();

    EXPECT_FALSE(checks.facts(video).found);
    EXPECT_FALSE(checks.known_found(video));
    EXPECT_EQ(disk.reads, 1);

    checks.look_again(video);
    checks.look_again(video);  // one look until it is done
    ASSERT_EQ(disk.rereads.size(), 1U);
    checks.read_done(video, FileChecks::Facts{false, video.string()});  // still gone
    checks.look_again(video);
    ASSERT_EQ(disk.rereads.size(), 2U);

    disk.files[video] = {true, "share/video.mkv|100|1"};
    checks.read_done(video, disk.files[video]);
    EXPECT_TRUE(checks.known_found(video));
    EXPECT_TRUE(checks.facts(video).found);
    EXPECT_EQ(disk.reads, 1);  // nothing read on the window's thread since

    checks.look_again(video);  // known to be there: left as it is
    EXPECT_EQ(disk.rereads.size(), 2U);
}

}  // namespace
}  // namespace vml::app

// What runs left in the temporary folder (temp_files.h).
#include "vml/temp_files.h"
#include "temp_files_parts.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "test_scopes.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {
namespace {

int a_process_id_not_running() {
    int pid = 4'000'000;
    while (platform::process_running(pid)) {
        pid += 4;
    }
    return pid;
}

// A program ended outright (End task, a crash) cannot remove its temporary
// files, and one CPU SSIMULACRA2 run's pictures alone can take more than a
// gigabyte. The next run removes what processes that no longer run left,
// and what earlier versions left without a process id once nothing has
// changed it for a week: nothing of a running process's, and nothing that is
// not the app's.
TEST(TempFiles, WhatRunsEndedOutrightLeftIsRemovedAndNothingElse) {
    const test::Folder folder;
    const std::filesystem::path temp = folder / "temp";
    std::filesystem::create_directory(temp);
    const std::string gone = std::to_string(a_process_id_not_running());
    const std::string running = std::to_string(platform::process_id());
    const std::filesystem::path pictures = temp / ("videometricslab-perceptual-" + gone + "-k2x9");
    std::filesystem::create_directory(pictures);
    std::ofstream(pictures / "reference-00000001.png") << "png";
    std::filesystem::create_directory(temp / ("vml-isolated-" + gone + "-a1b2"));
    std::filesystem::create_directory(temp / ("vmaf_gpu_run_" + gone + "-c3d4"));
    std::ofstream(temp / ("vml-vship-pts-" + gone + "-e5f6.txt")) << "1 1/1000\n";
    std::ofstream(temp / "vml-vmaf-v1-99999999999-i9j0.json") << "{}";  // an id too large for any process
    std::filesystem::create_directory(temp / ("vml-isolated-" + running + "-g7h8"));  // this process's, running
    const std::filesystem::path old = temp / "vml-vship-pts-oldname1.txt";  // an earlier version's
    std::ofstream(old) << "1 1/1000\n";
    std::filesystem::last_write_time(old, std::filesystem::file_time_type::clock::now() - std::chrono::hours(8 * 24));
    std::filesystem::create_directory(temp / "vmaf_run_recent99");  // an earlier version's, changed today
    std::filesystem::create_directory(temp / ("other-program-" + gone + "-x"));  // not the app's

    EXPECT_EQ(remove_leftovers(temp), 6);
    std::vector<std::string> left;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(temp)) {
        left.push_back(entry.path().filename().string());
    }
    std::sort(left.begin(), left.end());
    EXPECT_EQ(left, (std::vector<std::string>{"other-program-" + gone + "-x", "vmaf_run_recent99",
                                              "vml-isolated-" + running + "-g7h8"}));
}

// #205: a save replaced its files by renaming a whole copy over them, which
// Windows refuses while anything has the file open for reading (std::ifstream
// does not share deletion): a lookup or the Saved Results tab reading
// context.json while a run saved into its folder lost the whole save
// ("[WinError 5] Access is denied"). The rename is tried again once the
// reader is done.
TEST(TempFiles, AFileBeingReadIsReplacedOnceItIsClosed) {
    const test::Folder folder;
    const std::filesystem::path path = folder / "context.json";
    write_file_whole(path, [](std::ostream& out) { out << "old"; });
    const auto text = [&path] {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    const auto leftovers = [&path] {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(path.parent_path())) {
            count += entry.path().extension() == ".tmp" ? 1 : 0;
        }
        return count;
    };
    std::vector<int> waits;
    auto reading = std::make_unique<std::ifstream>(path, std::ios::binary);
    const auto reader_done = [&](int attempt) {
        waits.push_back(attempt);
        reading.reset();
    };
    EXPECT_NO_THROW(write_file_whole(path, [](std::ostream& out) { out << "new"; }, reader_done));
    EXPECT_EQ(text(), "new");
#ifdef _WIN32
    EXPECT_EQ(waits, std::vector<int>{0});
#endif

    // Still open after every try: the save fails, saying why, and leaves the
    // file as it was and no temporary file.
    waits.clear();
    std::ifstream held(path, std::ios::binary);
    const auto count_waits = [&waits](int attempt) { waits.push_back(attempt); };
#ifdef _WIN32
    EXPECT_THROW(write_file_whole(path, [](std::ostream& out) { out << "newer"; }, count_waits), std::runtime_error);
    EXPECT_EQ(waits.size(), 11U);
    held.close();
    EXPECT_EQ(text(), "new");
#else
    EXPECT_NO_THROW(write_file_whole(path, [](std::ostream& out) { out << "newer"; }, count_waits));
#endif
    EXPECT_EQ(leftovers(), 0);

    // Read-only, it is refused for good: no waiting (#221's review: about 3
    // seconds were waited for nothing). Its file stays as it was.
    held.close();
    waits.clear();
    const std::filesystem::path locked = folder / "read-only.json";
    write_file_whole(locked, [](std::ostream& out) { out << "kept"; });
    std::filesystem::permissions(locked, std::filesystem::perms::owner_write | std::filesystem::perms::group_write |
                                             std::filesystem::perms::others_write,
                                 std::filesystem::perm_options::remove);
#ifdef _WIN32
    EXPECT_THROW(write_file_whole(locked, [](std::ostream& out) { out << "lost"; }, count_waits), std::runtime_error);
    EXPECT_TRUE(waits.empty());
#endif
    std::filesystem::permissions(locked, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    EXPECT_EQ(leftovers(), 0);
}

// A folder moves once the file read in it is closed, as a file is replaced:
// Windows refuses to rename a folder while a file in it is open for reading.
TEST(TempFiles, AFolderBeingReadIsRenamedOnceItsFileIsClosed) {
    const test::Folder folder;
    const std::filesystem::path from = folder / "from";
    const std::filesystem::path to = folder / "to";
    std::filesystem::create_directory(from);
    std::ofstream(from / "context.json") << "read";
    auto reading = std::make_unique<std::ifstream>(from / "context.json");
    std::vector<int> waits;
    const auto still_reading = [&waits](int attempt) { waits.push_back(attempt); };
#ifdef _WIN32
    EXPECT_TRUE(rename_when_closed(from, to, still_reading));
    EXPECT_EQ(waits.size(), 11U);
    EXPECT_TRUE(std::filesystem::exists(from / "context.json"));
#endif
    EXPECT_FALSE(rename_when_closed(from, to, [&reading](int) { reading.reset(); }));
    EXPECT_TRUE(std::filesystem::exists(to / "context.json"));
    EXPECT_FALSE(std::filesystem::exists(from));
    // Not there: refused for good, not waited for.
    waits.clear();
    EXPECT_TRUE(rename_when_closed(from, to, still_reading));
    EXPECT_TRUE(waits.empty());
}

// A file another program holds is waited for as long as a rename is, and no
// longer than it is held; one free, or not there, not at all.
TEST(TempFiles, AFileHeldElsewhereIsWaitedFor) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "context.json";
    int waits = 0;
    EXPECT_TRUE(wait_until_closed(file, [&waits](int) { ++waits; }));
    std::ofstream(file) << "read";
    EXPECT_TRUE(wait_until_closed(file, [&waits](int) { ++waits; }));
    EXPECT_EQ(waits, 0);
#ifdef _WIN32
    auto reading = std::make_unique<std::ifstream>(file);
    EXPECT_FALSE(wait_until_closed(file, [&waits](int) { ++waits; }));
    EXPECT_EQ(waits, 11);
    EXPECT_TRUE(wait_until_closed(file, [&](int) {
        ++waits;
        reading.reset();
    }));
    EXPECT_EQ(waits, 12);
#endif
}

// Every file the app and the command line write goes through write_file_whole
// (step 8b): the command line's --json into a folder not made yet, and NUL, a
// link or a pipe, which a rename over them would break or replace.
TEST(TempFiles, AFileIsReplacedByARenameOnlyWhereThatKeepsWhatItIs) {
    using std::filesystem::file_type;
    const std::error_code none;
    const std::error_code failed = std::make_error_code(std::errc::invalid_argument);
    EXPECT_FALSE(written_in_place(file_type::not_found, none, 0));
    EXPECT_FALSE(written_in_place(file_type::not_found, std::make_error_code(std::errc::no_such_file_or_directory), 0));
    EXPECT_FALSE(written_in_place(file_type::regular, none, 1));
    EXPECT_TRUE(written_in_place(file_type::regular, none, 2));  // a hard link would be cut
    EXPECT_TRUE(written_in_place(file_type::symlink, none, 1));
    EXPECT_TRUE(written_in_place(file_type::character, none, 1));  // /dev/null
    EXPECT_TRUE(written_in_place(file_type::fifo, none, 1));
    EXPECT_TRUE(written_in_place(file_type::none, failed, 1));  // MSVC's answer for NUL

    const test::Folder folder;
    const std::filesystem::path deep = folder / "new" / "folders" / "a.json";
    write_file_whole(deep, std::string_view("{}\n"));
    EXPECT_EQ(platform::read_file(deep).value(), "{}\n");
    std::filesystem::remove_all(folder / "new");  // gone since: made again
    write_file_whole(deep, std::string_view("[]\n"));
    EXPECT_EQ(platform::read_file(deep).value(), "[]\n");

    // One that cannot be made, a file having its name, is what the failure names.
    const std::filesystem::path taken = folder.write("taken", "x");
    std::error_code why;
    std::filesystem::create_directories(taken / "folder", why);
    ASSERT_TRUE(why);
    try {
        write_file_whole(taken / "folder" / "a.json", std::string_view("{}\n"));
        FAIL() << "written where no folder can be";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), python_os_error(why, taken / "folder"));
    }
}

// A saved score's file (write_file_durably) keeps what it held where the disk
// could not take the new bytes, and why is said; a drive that does not flush
// when asked is written to all the same, as before it was asked.
TEST(TempFiles, AFullDiskKeepsTheOldFileADriveThatDoesNotFlushIsWrittenTo) {
#ifdef _WIN32
    const std::error_code full(112, std::system_category());    // ERROR_DISK_FULL
    const std::error_code refused(5, std::system_category());  // ERROR_ACCESS_DENIED
#else
    const std::error_code full(ENOSPC, std::generic_category());
    const std::error_code refused(EINVAL, std::generic_category());
#endif
    const test::Folder folder;
    const std::filesystem::path path = folder.write("context.json", "good");
    const auto held = [](const std::filesystem::path& file) { return platform::read_file(file).value(); };
    try {
        write_file_durably(path, "lost", [&](const std::filesystem::path&) { return full; });
        FAIL() << "a full disk was not said";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), python_os_error(full, path));
    }
    EXPECT_EQ(held(path), "good");
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(folder.path()), {}), 1);  // no temporary file left

    write_file_durably(path, "new", [&](const std::filesystem::path&) { return refused; });
    EXPECT_EQ(held(path), "new");

    // Written in place, a file of two names is flushed itself.
    const std::filesystem::path link = folder / "link.json";
    std::filesystem::create_hard_link(path, link);
    std::filesystem::path flushed;
    write_file_durably(link, "both", [&](const std::filesystem::path& file) {
        flushed = file;
        return std::error_code();
    });
    EXPECT_EQ(flushed, link);
    EXPECT_EQ(held(path), "both");
}

// settings.json is never written in place, where a full disk or a crash would
// leave it empty: one with another name is replaced, the other name keeping
// what it held.
TEST(TempFiles, APrivateFileWithAnotherNameIsReplaced) {
    const test::Folder folder;
    const std::filesystem::path file = folder.write("settings.json", "old");
    const std::filesystem::path other = folder / "other.json";
    std::filesystem::create_hard_link(file, other);
    replace_private_file(file, [] { return "new"; });
    EXPECT_EQ(platform::read_file(file), "new");
    EXPECT_EQ(platform::read_file(other), "old");
}

// Nor through a symbolic link, which then leads to the new file: the old
// one's other name keeps what it held.
TEST(TempFiles, APrivateFileALinkLeadsToIsReplaced) {
    const test::Folder folder;
    const std::filesystem::path other = folder.write("other.json", "old");
    const auto held = [](const std::filesystem::path& path) { return platform::read_file(path).value(); };
    const auto saved = [](const std::filesystem::path& path, const std::string& text) {
        replace_private_file(path, [&text] { return text; });
    };
    std::filesystem::create_directory(folder / "linked");
    const std::filesystem::path link = folder / "linked" / "settings.json";
    std::error_code no_link;  // Windows makes them only with Developer Mode or as admin
    std::filesystem::create_symlink(std::filesystem::path("..") / "other.json", link, no_link);
    if (no_link) {
        GTEST_SKIP() << "no symbolic links here";
    }
    const std::filesystem::path third = folder / "third.json";
    std::filesystem::create_hard_link(other, third);
    saved(link, "newer");
    EXPECT_TRUE(std::filesystem::is_symlink(link));
    EXPECT_EQ(held(other), "newer");
    EXPECT_EQ(held(third), "old");
    std::filesystem::remove(other);
    saved(link, "made");  // it led nowhere
    EXPECT_EQ(held(other), "made");
}

#ifdef _WIN32
// Held open elsewhere, the file is replaced once it is closed, by what
// `contents` gives then: another program may have written it meanwhile.
TEST(TempFiles, APrivateFilesContentsAreMadeAgainAfterAWait) {
    const test::Folder folder;
    const std::filesystem::path file = folder.write("settings.json", "old");
    std::ifstream holder(file, std::ios::binary);
    std::string now = "first";
    replace_private_file(
        file, [&now] { return now; }, [](const std::filesystem::path&) { return std::error_code(); },
        [&](int) {
            holder.close();
            now = "second";
        });
    EXPECT_EQ(platform::read_file(file), "second");
}
#endif

}  // namespace
}  // namespace vml

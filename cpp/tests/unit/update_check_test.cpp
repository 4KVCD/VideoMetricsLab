// The update check held to reference/update_check.json: versions compared as numbers, and GitHub's answers read into
// releases, or refused; and what is offered to whom.
#include "vml/update_check.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "reference.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

TEST(UpdateCheck, ReadsVersionsAndGitHubsAnswers) {
    const nlohmann::json reference = test::load_reference("update_check.json");
    EXPECT_EQ(releases_url, reference.at("url").get<std::string>());
    EXPECT_EQ(update_check_timeout_seconds, reference.at("timeout").get<double>());

    const nlohmann::json& versions = reference.at("versions");
    ASSERT_FALSE(versions.empty());
    for (const nlohmann::json& item : versions) {
        const std::string candidate = item.at("candidate");
        const std::string current = item.at("current");
        SCOPED_TRACE("'" + candidate + "' against '" + current + "'");
        EXPECT_EQ(is_newer(candidate, current), item.at("newer").get<bool>());
        const auto tuple = version_tuple(candidate);
        EXPECT_EQ(tuple.has_value(), !item.at("tuple").is_null());
        if (tuple && !item.at("tuple").is_null()) {
            EXPECT_EQ(*tuple, item.at("tuple").get<std::vector<long long>>());
        }
    }

    const nlohmann::json& answers = reference.at("answers");
    ASSERT_FALSE(answers.empty());
    for (const nlohmann::json& item : answers) {
        const std::string body = item.at("body");
        SCOPED_TRACE(body);
        const nlohmann::json& expected = item.at("releases");
        if (expected.is_null()) {
            EXPECT_THROW(releases_from_answer(body), UpdateCheckError);
            continue;
        }
        const std::vector<Release> releases = releases_from_answer(body);
        ASSERT_EQ(releases.size(), expected.size());
        for (std::size_t i = 0; i < releases.size(); ++i) {
            EXPECT_EQ(releases[i].version, expected[i].at("version").get<std::string>());
            EXPECT_EQ(releases[i].page_url, expected[i].at("page_url").get<std::string>());
            EXPECT_EQ(releases[i].notes, expected[i].at("notes").get<std::string>());
        }
    }
}

// A release's package for this system is the file the release scripts name
// for it, uploaded whole; a release without it is not offered here (where a
// package is published at all).
TEST(UpdateCheck, OffersThisSystemsPackage) {
    const auto answer = [](const nlohmann::json& assets) {
        const nlohmann::json release{{"tag_name", "v9.1"}, {"assets", assets}};
        return releases_from_answer(nlohmann::json::array({release}).dump()).front();
    };
    const std::string base = "https://github.com/4KVCD/VideoMetricsLab/releases/download/v9.1/";
    const nlohmann::json windows{{"name", "VideoMetricsLab-windows.zip"},
                                 {"browser_download_url", base + "VideoMetricsLab-windows.zip"},
                                 {"state", "uploaded"}};
    const nlohmann::json mac{{"name", "VideoMetricsLab-macos-arm64.zip"},
                             {"browser_download_url", base + "VideoMetricsLab-macos-arm64.zip"},
                             {"state", "uploaded"}};
    const nlohmann::json mac_checksum{{"name", "VideoMetricsLab-macos-arm64.zip.sha256"},
                                      {"browser_download_url", base + "VideoMetricsLab-macos-arm64.zip.sha256"}};
    nlohmann::json mac_unfinished = mac;
    mac_unfinished["state"] = "open";
    nlohmann::json windows_unfinished = windows;
    windows_unfinished["state"] = "open";

    const Release both = answer({mac_checksum, windows, mac});
    const Release windows_only = answer({windows, mac_unfinished});
    const Release mac_only = answer({mac, windows_unfinished});
    const Release none = releases_from_answer(R"([{"tag_name": "v9.1"}])").front();
    const Release odd = answer({"text", {{"name", 3}}, {{"name", "VideoMetricsLab-windows.zip"}}});
    EXPECT_FALSE(none.download_url);
    EXPECT_FALSE(odd.download_url);
    const std::optional<std::string_view> here = package_name_here();
    if (!here) {  // no package published here: every release, as before
        for (const Release* release : {&both, &windows_only, &mac_only, &none}) {
            EXPECT_FALSE(release->download_url);
            EXPECT_TRUE(offers_package_here(*release));
        }
        return;
    }
    EXPECT_EQ(both.download_url, base + std::string(*here));
    EXPECT_FALSE(offers_package_here(none));
#ifdef _WIN32
    EXPECT_EQ(*here, "VideoMetricsLab-windows.zip");
    EXPECT_TRUE(offers_package_here(windows_only));
    EXPECT_FALSE(offers_package_here(mac_only));
#else
    EXPECT_EQ(*here, "VideoMetricsLab-macos-arm64.zip");
    EXPECT_FALSE(offers_package_here(windows_only));
    EXPECT_TRUE(offers_package_here(mac_only));
#endif
}

// The newest release is offered, with every one missed since: up to 3 as any update, from 4 on as one recommended; and
// as an important one, however many, where the version it is offered to has a point release of its own (the oldest
// fixed the bug), never for another version's.
TEST(UpdateCheck, OffersAnUpdateByWhatWasMissed) {
    const auto release_of = [](const std::string& version) {
        return Release{version, "https://example.org", "", "https://example.org/package.zip"};
    };
    struct Case {
        std::string current;
        std::vector<std::string> released;  // the newest first
        std::optional<UpdateKind> kind;
        std::size_t missed = 0;
        std::string fixed_in = {};
    };
    const std::vector<Case> cases{
        {"2.5", {"3.2", "3.0", "2.6", "2.5"}, UpdateKind::normal, 3},
        {"2.5", {"3.2", "3.1", "3.0", "2.6", "2.5"}, UpdateKind::recommended, 4},
        {"2.5", {"3.2", "3.1", "3.0", "2.6", "2.5.1", "2.5"}, UpdateKind::important, 5, "2.5.1"},
        {"3.1", {"3.1.1", "3.1"}, UpdateKind::important, 1, "3.1.1"},
        {"3.1.1", {"3.1.2", "3.1.1"}, UpdateKind::important, 1, "3.1.2"},
        {"3.1", {"3.2", "3.1.2", "3.1.1", "3.1"}, UpdateKind::important, 3, "3.1.1"},
        {"3.0", {"3.0.1", "3.0"}, UpdateKind::important, 1, "3.0.1"},
        {"3.0", {"3.1.1", "3.0"}, UpdateKind::normal, 1},
        {"3.1.1", {"3.1.1", "3.1"}, std::nullopt},
        {"3.2", {"3.1.1", "3.1"}, std::nullopt},       // a development build
        {"3.2-dev", {"4.0", "3.1.1"}, std::nullopt}};  // no version to compare
    for (const Case& expected : cases) {
        SCOPED_TRACE(expected.current + ", the newest " + expected.released.front());
        std::vector<Release> releases;
        for (const std::string& version : expected.released) {
            releases.push_back(release_of(version));
        }
        const std::optional<UpdateAdvice> advice = update_advice(releases, expected.current);
        ASSERT_EQ(advice.has_value(), expected.kind.has_value());
        if (advice) {
            EXPECT_EQ(advice->kind, *expected.kind);
            EXPECT_EQ(advice->current, expected.current);
            EXPECT_EQ(advice->missed.size(), expected.missed);
            EXPECT_EQ(advice->offered().version, expected.released.front());
            EXPECT_EQ(advice->fixed_in, expected.fixed_in);
        }
    }
    // A release without this system's package counts for nothing: neither the newest, nor one that fixes a bug.
    if (package_name_here()) {
        const auto without_package = [](const std::string& version) {
            return Release{version, "https://example.org", ""};
        };
        const std::optional<UpdateAdvice> advice =
            update_advice({without_package("3.3"), release_of("3.2"), without_package("3.1.1")}, "3.1");
        ASSERT_TRUE(advice);
        EXPECT_EQ(advice->offered().version, "3.2");
        EXPECT_EQ(advice->kind, UpdateKind::normal);
        EXPECT_FALSE(update_advice({without_package("3.1.1")}, "3.1"));
    }
}

// The notes as the releases have them: below headings or not, wrapped by hand, with either line break.
TEST(UpdateCheck, TakesTheNotesFirstParagraphAsPlainText) {
    EXPECT_EQ(first_paragraph("## v3.0\r\n\r\nv3.0 adds **27x** speed,\r\nand `diff`.\r\n\r\n### New\r\n\r\n- One\r\n"),
              "v3.0 adds 27x speed, and diff.");
    EXPECT_EQ(first_paragraph("Smaller. [The C++\nport](https://example.org/a.md) has more.\n- One\n"),
              "Smaller. The C++ port has more.");
    EXPECT_EQ(first_paragraph("# New\n\n- Only a list\n\nMore."), "");
    EXPECT_EQ(first_paragraph(""), "");
}

// The packages the release scripts make are the files the update check looks
// for: renamed, no user of that system would be told of a release.
TEST(UpdateCheck, TheReleaseScriptsMakeThePackagesItLooksFor) {
    const std::filesystem::path scripts = std::filesystem::path(VML_REFERENCE_DIR) / ".." / ".." / ".." / "scripts";
    const std::optional<std::string> windows = platform::read_file(scripts / "build_release.ps1");
    const std::optional<std::string> mac = platform::read_file(scripts / "build_release_macos.sh");
    ASSERT_TRUE(windows && mac);
    EXPECT_NE(windows->find("'VideoMetricsLab-windows.zip'"), std::string::npos);
    EXPECT_NE(mac->find("/VideoMetricsLab-macos-arm64.zip\""), std::string::npos);
}

}  // namespace
}  // namespace vml

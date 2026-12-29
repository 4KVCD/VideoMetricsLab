#include "cli_guide.h"

#include <gtest/gtest.h>

#include <algorithm>

namespace vml::cli {
namespace {

TEST(CliGuide, FileOperandsAndNamedPresetsUseTheCompareParser) {
    const auto parsed = parse_arguments({"a.mkv", "b.mkv", "-m", "fast", "--plan"});
    EXPECT_EQ(parsed.command, Command::compare);
    EXPECT_EQ(parsed.compare.reference, "a.mkv");
    EXPECT_EQ(parsed.compare.tests, std::vector<std::string>{"b.mkv"});
    EXPECT_EQ(parsed.compare.metrics, (std::vector<std::string>{"psnr", "ssim", "xpsnr"}));
    EXPECT_TRUE(parsed.compare.plan && parsed.compare.profile.no_save);
    EXPECT_TRUE(parse_arguments({"compare", "a", "b", "-m", "select"}).compare.interactive);
    EXPECT_THROW(parse_arguments({"a.mkv", "b.mkv", "--plan", "--save-list", "list.json"}), UsageError);
    EXPECT_THROW(parse_arguments({"a.mkv", "b.mkv", "--controls", "--cancel-on-stdin-eof"}), UsageError);
    EXPECT_THROW(parse_arguments({"a.mkv", "b.mkv", "-m", "select", "--json", "-"}), UsageError);
    EXPECT_TRUE(parse_arguments({"devices", "--diagnose"}).devices.diagnose);
}

TEST(CliGuide, TopicsDirectoryAndCompletionsExposeActualChoices) {
    const auto brief = parse_arguments({"compare", "-h"}).print_and_exit;
    ASSERT_TRUE(brief);
    EXPECT_NE(brief->find("--help metrics"), std::string::npos);
    EXPECT_EQ(parse_arguments({"compare", "--help", "all"}).print_and_exit, command_facts("compare").help);
    EXPECT_THROW(parse_arguments({"compare", "--help", "missing"}), UsageError);
    EXPECT_NE(metric_directory("butteraugli").find("lower is better"), std::string::npos);
    EXPECT_NE(metric_directory("vmaf_hdr").find("PQ HDR10"), std::string::npos);
    for (const auto* shell : {"powershell", "bash", "zsh"}) {
        const auto script = shell_completion(parse_arguments({"completion", shell}).shell);
        EXPECT_NE(script.find("--vmaf-on"), std::string::npos);
        EXPECT_NE(script.find("jsonl"), std::string::npos);
        EXPECT_NE(script.find("ssimulacra2"), std::string::npos);
        EXPECT_EQ(script.find("--parallel"), std::string::npos);
    }
}

TEST(CliGuide, SuggestionsAreOnlyAddedToHumanErrors) {
    const std::vector<std::string> args{"r.mkv", "t.mkv", "--metrcis", "vmaf", "--progress", "jsonl"};
    try {
        parse_arguments(args);
        FAIL() << "accepted a misspelled flag";
    } catch (const UsageError& error) {
        EXPECT_TRUE(error.progress_jsonl);
        EXPECT_EQ(error.error().find("Did you mean"), std::string::npos);
        EXPECT_NE(concise_error(error.error(), args).find("Did you mean --metrics?"), std::string::npos);
    }
}

}  // namespace
}  // namespace vml::cli

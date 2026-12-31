#include "cli_guide.h"
#include "comparison_preview.h"
#include "reference.h"
#include "vml/job_runner.h"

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
    EXPECT_TRUE(parse_arguments({"a.mkv", "b.mkv", "--controls"}).compare.controls);
    EXPECT_TRUE(parse_arguments({"devices", "--diagnose"}).devices.diagnose);
}

TEST(CliGuide, MetricGroupsMixWithKeysInRegistryOrder) {
    const auto mixed = parse_arguments({"compare", "a", "b", "--metrics=psnr, FAST, vmaf,fast"});
    EXPECT_EQ(mixed.compare.metrics, (std::vector<std::string>{"vmaf", "psnr", "ssim", "xpsnr"}));
    const auto audit = parse_arguments({"saved", "audit", "-m", "fast,perceptual,psnr"});
    EXPECT_EQ(audit.saved.metrics,
              (std::vector<std::string>{"vmaf", "psnr", "ssim", "xpsnr", "ssimulacra2", "butteraugli"}));
    const auto unknown = test::rejection<UsageError>([] { parse_arguments({"compare", "a", "b", "-m", "fast,select"}); });
    EXPECT_NE(unknown.find("unknown metric select"), std::string::npos) << unknown;
}

TEST(CliGuide, PreviewKeyboardAndTextReportConflictsRespectTheOutputDestination) {
    const auto conflict = [](const std::vector<std::string>& args, const char* option, const char* other) {
        try {
            parse_arguments(args);
            FAIL() << "accepted conflicting " << option;
        } catch (const UsageError& error) {
            EXPECT_NE(error.error().find(option), std::string::npos) << error.error();
            EXPECT_NE(error.error().find(other), std::string::npos) << error.error();
        }
    };
    conflict({"a.mkv", "b.mkv", "--plan", "--save-list", "list.json"}, "--plan", "--save-list");
    conflict({"a.mkv", "b.mkv", "--controls", "--cancel-on-stdin-eof"}, "--controls", "--cancel-on-stdin-eof");
    conflict({"a.mkv", "b.mkv", "-m", " SELECT ", "--json", "-"}, "--interactive", "--json -");
    conflict({"a.mkv", "b.mkv", "-q", "--interactive"}, "--interactive", "--quiet");
    conflict({"a.mkv", "b.mkv", "--progress=jsonl", "--controls"}, "--controls", "--progress jsonl");
    conflict({"a.mkv", "b.mkv", "--rank", "--json=-"}, "--rank", "--json -");
    EXPECT_NO_THROW(parse_arguments({"a.mkv", "b.mkv", "--controls", "--rank", "--progress", "jsonl",
                                     "--progress", "text", "--json", "-", "--json", "scores.json"}));
}

TEST(CliGuide, ComparisonPlanShowsPostCropDimensionsAndTheResolutionTestRoundTrip) {
    VmafJob job;
    job.source_info.width = 1920;
    job.source_info.height = 1080;
    job.distorted_info.width = 1280;
    job.distorted_info.height = 720;
    auto& options = job.options;
    options.gpu_decode = false;
    options.crop_mode = CropMode::manual;
    options.manual_source_crop = {60, 120, 40, 80};
    options.manual_test_crop = {40, 80, 20, 60};
    options.scale_algorithm = "bicubic";
    const auto show = [&] {
        const auto crops = job_crops(job, "", CancelToken{});
        return preview_geometry(job.source_info, job.distorted_info, options, crops, false);
    };
    const std::string manual = "  Crop  manual  reference crop=1800:900:40:60  test crop=1200:600:20:40\n";
    EXPECT_EQ(show(), manual + "  Scale  reference 1800x900 -> 1200x600 with bicubic\n");
    EXPECT_EQ(preview_decode(job, ""), "  Decode  reference CPU  test CPU\n");
    options.scale_direction = ScaleDirection::distorted_to_source;
    EXPECT_EQ(show(), manual + "  Scale  test 1200x600 -> 1800x900 with bicubic\n");

    const CropPair saved{CropBox{1200, 600, 360, 240}, CropBox{1200, 600, 20, 40}};
    EXPECT_EQ(preview_geometry(job.source_info, job.distorted_info, options, saved, true),
              "  Crop  saved  reference crop=1200:600:360:240  test crop=1200:600:20:40\n"
              "  Scale  none  compare at 1200x600\n");

    job.distorted_info = job.source_info;
    options.resample_test = ResampleTarget{900, "half", "lanczos"};
    EXPECT_EQ(show(), "  Crop  manual  reference crop=1800:900:40:60  test crop=1800:900:40:60\n"
                      "  Scale  1800x900 -> 900x450 -> 1800x900 with lanczos\n");
    EXPECT_EQ(preview_decode(job, ""), "  Decode  reference CPU\n");
    options.resample_test->width = 1800;  // Equal to the cropped width, still below the original.
    EXPECT_EQ(test::rejection<DirectRunError>(show), resample_not_smaller);
}

TEST(CliGuide, TopicsDirectoryAndCompletionsExposeActualChoices) {
    const auto brief = parse_arguments({"compare", "-h"}).print_and_exit;
    ASSERT_TRUE(brief);
    EXPECT_NE(brief->find("--help metrics"), std::string::npos);
    EXPECT_EQ(parse_arguments({"compare", "--help", "all"}).print_and_exit, command_facts("compare").help);
    const auto unknown = test::rejection<UsageError>([] { parse_arguments({"compare", "--help", "missing"}); });
    EXPECT_NE(unknown.find("help topic"), std::string::npos) << unknown;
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

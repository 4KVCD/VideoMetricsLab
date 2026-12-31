// The command line reads its arguments and finds its test videos (reference/cli.json), and says where each metric is
// calculated (devices.json). What --help says is describe_test's.
#include "arguments.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "align.h"
#include "batch_file.h"
#include "bdrate.h"
#include "bitrate.h"
#include "codes.h"
#include "common.h"
#include "compare.h"
#include "compare_parts.h"
#include "compare_run.h"
#include "devices.h"
#include "file_names.h"
#include "reference.h"
#include "report.h"
#include "saved.h"
#include "saved_scores.h"
#include "settings_command.h"
#include "test_data.h"
#include "test_scopes.h"
#include "../device_groups.h"
#include "vml/metric_cache.h"
#include "watch.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/deadlines.h"
#include "vml/ffprobe.h"
#include "vml/file_fingerprint.h"
#include "vml/film_grain_detect.h"
#include "vml/model_select.h"
#include "vml/option_values.h"
#include "vml/platform/system.h"
#include "vml/run_file.h"
#include "weak_report.h"

namespace vml::cli {
namespace {

using Json = nlohmann::json;
using Words = std::vector<std::string>;
using Path = std::filesystem::path;
using platform::path_text;
using test::rejection;

const Json& cli_reference() {
    static const auto reference = test::load_reference("cli.json");
    return reference;
}

Words compare_command(const Words& options) {
    Words args{"compare", "ref.mkv", "a.mkv"};
    args.insert(args.end(), options.begin(), options.end());
    return args;
}

CompareArguments compare_args(const Words& options = {}) {
    return parse_arguments(compare_command(options)).compare;
}

std::string error_of(const Words& args, bool jsonl = false) {
    SCOPED_TRACE(Json(args).dump());
    try {
        parse_arguments(args);
    } catch (const UsageError& error) {
        EXPECT_EQ(error.progress_jsonl, jsonl);
        const std::string text = error.what();
        EXPECT_TRUE(text.ends_with(error.error())) << text;
        if (!args.empty() && args.front() == "compare" &&
            !error.error().starts_with("VideoMetricsLab-cli: error: unrecognized")) {
            EXPECT_TRUE(text.starts_with("usage: VideoMetricsLab-cli compare"));
            EXPECT_TRUE(error.error().starts_with("VideoMetricsLab-cli compare: error: "));
        }
        return text.substr(text.find("error: "));
    }
    ADD_FAILURE() << "accepted invalid arguments";
    return {};
}

// The original CLI reference stores times in seconds and paths in the host's spelling.
Json values_of(const Arguments& parsed) {
    if (parsed.command == Command::devices) {
        return Json{{"command", "devices"}};
    }
    const CompareArguments& a = parsed.compare;
    const auto either = [](const auto& value) { return value ? Json(*value) : Json(nullptr); };
    // A time as the reference holds it: whole seconds, else seconds with their fraction.
    const auto seconds = [](long long ms) { return ms % 1000 == 0 ? Json(ms / 1000) : Json(ms / 1000.0); };
    const auto path = [](const std::optional<std::string>& text) {
        return text ? Json(path_text(python_path(*text))) : Json(nullptr);
    };
    Json values{
        {"command", "compare"}, {"reference", path_text(python_path(a.reference.value_or("")))},
        {"tests", a.tests}, {"metrics", either(a.metrics)}, {"model", a.model}, {"model_v1", a.model_v1},
        {"black_bars", choice_of(crop_mode_choices, a.black_bars)->word},
        {"scale_to", a.scale_to}, {"scaler", a.scaler},
        {"duration", a.duration_ms ? seconds(*a.duration_ms) : Json(nullptr)},
        {"range", a.range_ms ? Json::array({seconds(a.range_ms->first), seconds(a.range_ms->second)}) : Json(nullptr)},
        {"colour", either(a.colour)}, {"film_grain", either(a.film_grain)}, {"fps", either(a.fps)},
        {"size", either(a.size)}, {"pix_fmt", either(a.pix_fmt)},
        {"cvvdp_displays", a.cvvdp_displays.empty() ? Json(nullptr) : Json(a.cvvdp_displays)},
        {"cvvdp_fill", a.cvvdp_fill}, {"subsample", a.subsample}, {"threads", either(a.threads)},
        {"vmaf_on", nullptr}, {"vship", either(a.vship)}, {"vship_pass", a.vship_one_pass ? Json("one") : Json(nullptr)},
        {"cpu", a.cpu}, {"no_gpu_decode", a.no_gpu_decode}, {"gpu_decode", either(a.gpu_decode)},
        {"vvc_decoder", either(a.vvc_decoder)}, {"parallel", either(a.parallel)},
        {"recalculate", a.recalculate}, {"difference", a.difference},
        {"csv", path(a.csv)}, {"json_path", path(a.json_path)}, {"quiet", a.quiet}, {"verbose", a.verbose},
    };
    for (const auto& [metric, device] : a.metrics_on) {
        values[std::string(metric) + "_on"] = Json(metric_device_word(device));
    }
    if (!a.resolution_tests.empty()) values["resolution_tests"] = a.resolution_tests;
    if (a.more_gpu_at_once) values["more_gpu_at_once"] = *a.more_gpu_at_once ? "on" : "off";
    return values;
}

std::string text_printed(const std::string& what) {
    if (what == "version") return std::string("VideoMetricsLab ") + VML_VERSION + "\n";
    return what == "help" ? top_help() : command_facts(what).help;
}

TEST(CommandLine, ReadsItsArguments) {
    const auto& reference = cli_reference();
    test::check_rows(reference, "arguments", 144, [&](const Json& expected) {
        SCOPED_TRACE(expected.at("argv").dump());
        const auto argv = expected.at("argv").get<Words>();
        if (expected.contains("error")) {
            EXPECT_EQ(error_of(argv), expected.at("error").get<std::string>());
            return;
        }
        const auto parsed = parse_arguments(argv);
        if (expected.contains("prints")) {
            EXPECT_EQ(parsed.print_and_exit.value_or("nothing"), text_printed(expected.at("prints").get<std::string>()));
            return;
        }
        EXPECT_FALSE(parsed.print_and_exit);
        if (argv.empty()) {  // main prints the top help, with exit code 2
            EXPECT_EQ(parsed.command, Command::none);
            return;
        }
        Json values = parsed.command == Command::compare ? reference.at("compare_defaults") : Json::object();
        values.update(expected.at("values"));
        if (parsed.command == Command::compare) {
            const std::optional<double> fps = test::optional_number(values.at("fps"));
            values["fps"] = fps ? Json(*fps) : Json(nullptr);
        }
        EXPECT_EQ(values_of(parsed), values);
    });
}

TEST(CommandLine, CompareOptionsAndLegacySpellings) {
    const auto defaults = compare_args();
    const auto inherited = options_from_settings(defaults, false);
    EXPECT_EQ(std::ranges::count(inherited, "--vship-pass"), 0);
    // Omitted is distinct from off. Check both the value and its reported source.
    using Switch = std::optional<bool> CompareArguments::*;
    const std::pair<const char*, Switch> switches[] = {
        {"--align", &CompareArguments::align}, {"--align-whole-video", &CompareArguments::align_whole_video},
        {"--more-gpu-at-once", &CompareArguments::more_gpu_at_once}, {"--frame-counts", &CompareArguments::frame_counts},
        {"--test-remuxes", &CompareArguments::test_remuxes},
    };
    for (const auto& [option, field] : switches) {
        SCOPED_TRACE(option);
        EXPECT_EQ(defaults.*field, std::nullopt);
        EXPECT_EQ(std::ranges::count(inherited, option), 1);
        for (bool on : {true, false}) {
            const auto given = compare_args({option, on ? "on" : "off"});
            EXPECT_EQ(given.*field, on);
            EXPECT_EQ(std::ranges::count(options_from_settings(given, false), option), 0);
        }
    }
    EXPECT_EQ(compare_args({"--align", "auto"}).align, true);
    EXPECT_EQ(compare_args({"--frame-counts", "check"}).frame_counts, true);
    EXPECT_EQ(compare_args({"--frame-counts", "skip"}).frame_counts, false);

    // cli.json checks the complete -m all list. HDR VMAF requires explicit selection.
    const auto hdr = compare_args({"-m", "vmaf_hdr", "--model-hdr", "hdr_vmaf_5d0h"});
    EXPECT_EQ(hdr.metrics, Words{"vmaf_hdr"});
    EXPECT_EQ(hdr.model_hdr, "hdr_vmaf_5d0h");
    EXPECT_EQ(compare_args({"--threads", "0"}).threads, 0);
    const CompareArguments odd = compare_args({"--source-crop", "1:0:3:0"});
    EXPECT_EQ(odd.source_crop, (CropEdges{2, 0, 4, 0}));
    ASSERT_EQ(odd.notes.size(), 1U);
    EXPECT_NE(odd.notes.front().find("1:0:3:0 is cut as 2:0:4:0"), std::string::npos) << odd.notes.front();
    EXPECT_TRUE(compare_args({"--test-crop", "2:0:4:0"}).notes.empty());
    // Given twice, the last holds, and so does what is said of it; the other video's note stays.
    const CompareArguments twice =
        compare_args({"--source-crop", "1:0:3:0", "--test-crop", "5:0:0:0", "--source-crop", "2:0:2:0"});
    EXPECT_EQ(twice.source_crop, (CropEdges{2, 0, 2, 0}));
    ASSERT_EQ(twice.notes.size(), 1U);
    EXPECT_TRUE(twice.notes.front().starts_with("note: --test-crop 5:0:0:0")) << twice.notes.front();

    // Inherit the final --scaler before removing duplicates. cli.json covers default and invalid scalers.
    const auto scaled = compare_args({"--resolution-test", "1280", "--resolution-test", "1280:spline",
                                      "--resolution-test", "960:bilinear", "--scaler", "spline"});
    using Resolutions = std::vector<std::pair<int, std::string>>;
    EXPECT_EQ(scaled.resolution_tests, (Resolutions{{1280, "spline"}, {960, "bilinear"}}));
}

// ComparisonPlanner borrows its inputs. Keep them alive and stable for the whole command,
// including later writes after other references have been added to the batch.
struct ComparisonCase {
    CompareArguments args;
    Settings settings;
    std::vector<CvvdpDisplayChoice> displays;
    StreamReads reads;
    Progress quiet{true};
    ComparisonEntry defaults;
    CompareOutcome outcome;
    Comparisons groups;
    Comparison& group = *groups.emplace_back(std::make_unique<Comparison>());

    explicit ComparisonCase(CompareArguments options = {}) : args(std::move(options)) {
        args.cpu = true;
        args.no_gpu_decode = true;
        args.profile.no_settings = true;
        group.reference = "ref.mkv";
        VideoInfo& source = group.source;
        source = test::video(640, 360, group.reference);
        source.fps = source.nominal_fps = source.average_fps = 24;
        source.duration = 2;
        source.pix_fmt = "yuv420p";
        source.codec_name = "h264";
    }

    ComparisonPlanner& reset_plan(Words metrics = {"vmaf"},
                                  const SavedScoresUse& saved = {.folder = {}, .read = false, .save = false}) {
        defaults.metrics = std::move(metrics);
        defaults.options = row_options(args, settings, defaults.metrics);
        return group.planner.emplace(args, settings, group.source, displays, defaults, true, saved, reads);
    }

    void write_outputs(const NameFields& fields = {}) {
        StillsFfmpeg stills(settings);
        outcome = {};
        outcome.written = write_results(args, settings, groups, outcome, RunRecord{}, {}, fields, stills, quiet);
    }

    Json write(const test::Folder& files, const NameFields& fields = {}) {
        args.json_path = path_text(files / "results.json");
        write_outputs(fields);
        EXPECT_TRUE(outcome.written);
        return test::read_json(files / "results.json");
    }
};

TestVideo scored_video(bool with_psnr) {
    TestVideo scored;
    scored.path = "a.mkv";
    scored.metrics = with_psnr ? Words{"vmaf", "psnr", "cvvdp"} : Words{"vmaf", "cvvdp"};
    auto& result = scored.result.emplace();
    result.source = "ref.mkv";
    result.distorted = scored.path;
    result.compared_frame_count = 3;
    result.fps = 2;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2}, {0.0, 0.5, 1.0}, {90, 80, 70}, {}});
    if (with_psnr) {
        result.metric_results.add(FrameMetricResult{"psnr", {0, 1, 2}, {0.0, 0.5, 1.0}, {40, 41, 42}, {}});
    }
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.5, {}, {0, 2}, {0.0, 1.0}, {8.0f, 9.0f}});
    return scored;
}

TEST(CommandLine, ListSuppliesVideosAndMetricsIncludingVmafForVmafYuv) {
    const CompareArguments listed = parse_arguments({"compare", "--list", "a.json", "--threads", "4"}).compare;
    EXPECT_EQ(listed.list, "a.json");
    EXPECT_EQ(listed.threads, 4);

    ComparisonCase creating;
    creating.args.scale_to = "both";
    creating.args.film_grain = "both";
    VideoInfo tested = creating.group.source;
    tested.path = "test.mkv";
    tested.width = 320;
    tested.height = 180;
    tested.codec_name = "av1";
    tested.film_grain = film_grain_av1;
    // Each scale direction gets its own grain twin, all from a single probe on replay.
    const Words metrics{"vmaf_yuv"};
    auto& initial = creating.reset_plan(metrics);
    initial.list.reference = creating.group.reference;
    initial.plan(tested.path, [&] { return CommandRead{tested, {}}; }, "no ffmpeg");
    const ComparisonList list = std::move(initial.list);
    ComparisonCase run(listed);
    // An Auto model must follow the comparison size of each replayed variant.
    run.group.source.width = 3840;
    run.group.source.height = 2160;
    tested.with_film_grain.reset();  // A list provides the choice for each saved variant.
    auto& planner = run.reset_plan(metrics);
    std::vector<std::size_t> probes;
    planner.plan_list(list, [&](std::size_t index) {
        probes.push_back(index);
        return CommandRead{tested, {}};
    }, "no ffmpeg");
    EXPECT_EQ(probes, std::vector<std::size_t>{0});
    ASSERT_EQ(planner.videos.size(), 4U);
    ASSERT_EQ(planner.jobs.size(), 4U) << planner.videos.front().error;
    ASSERT_EQ(planner.list.entries.size(), 4U);
    std::vector<TestVideo*> targets;
    for (std::size_t i = 0; i < planner.jobs.size(); ++i) targets.push_back(&planner.job_target(i));
    ASSERT_EQ(targets, (std::vector<TestVideo*>{&planner.videos[0], &planner.videos[1],
                                                 &planner.videos[2], &planner.videos[3]}));
    for (std::size_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(i);
        const auto& job = planner.jobs[i];
        EXPECT_EQ(planner.list.entries[i].metrics, metrics) << "--save-list preserves the request";
        EXPECT_EQ(job.metric_keys, (Words{"vmaf", "vmaf_yuv"}));
        EXPECT_EQ(job.distorted_info.path, tested.path);
        EXPECT_EQ(job.distorted_info.with_film_grain, i % 2 == 0);
        EXPECT_EQ(job.options.scale_direction, i < 2 ? ScaleDirection::source_to_distorted
                                                     : ScaleDirection::distorted_to_source);
        EXPECT_EQ(job.options.model, i < 2 ? "version=vmaf_v0.6.1" : "version=vmaf_4k_v0.6.1");
        EXPECT_EQ(targets[i]->variant.ends_with(" [without film grain]"), i % 2 == 1);
    }
    RunRequest request;
    request.fake = FakeRun::failing;
    request.jobs.push_back({std::move(planner.jobs.front()), std::nullopt});
    Session session;
    EXPECT_EQ(cli::run(session, std::move(request), {targets.front()}, {}, run.quiet, CancelToken{}, std::nullopt),
              std::vector<bool>{false});
    EXPECT_EQ(targets.front()->error_code, codes::run_failed);
    EXPECT_FALSE(targets.front()->result);

    auto& failed = run.reset_plan(metrics);
    auto replay = list;
    auto& last = replay.entries.emplace_back(list.entries.front());
    last.path = "second.mkv";
    probes.clear();
    failed.plan_list(std::move(replay), [&](std::size_t index) -> CommandRead {
        probes.push_back(index);
        if (index == 0) throw ProbeError("cannot open");
        auto other = tested;
        other.path = "second.mkv";
        return {other, {}};
    }, "no ffmpeg");
    EXPECT_EQ(probes, (std::vector<std::size_t>{0, 1}));
    ASSERT_EQ(failed.videos.size(), 2U);
    EXPECT_EQ(failed.videos.front().error_code, "unreadable");
    EXPECT_EQ(failed.list.entries.size(), 5U);
    ASSERT_EQ(failed.jobs.size(), 1U);
    EXPECT_EQ(failed.jobs.front().distorted_info.path, "second.mkv");
}

TEST(CommandLine, RejectedInputsStayInTheListAndOnlyBadOptionsStopTheCommand) {
    const auto check = [](const Path& path, const char* code, const char* usage, int probes) {
        SCOPED_TRACE(path_text(path));
        ComparisonCase run;
        if (path == "small.mkv") {
            run.args.test_crop = CropEdges{180, 180, 0, 0};
        }
        auto& plan = run.reset_plan();
        int reads = 0;
        plan.plan(path, [&]() -> CommandRead {
            ++reads;
            if (path == "missing.mkv") throw ProbeError("cannot open");
            if (path == "input.yuv") return {std::nullopt, "--size is required"};
            VideoInfo info = run.group.source;
            info.path = path;
            return {info, {}};
        }, "no ffmpeg");
        EXPECT_EQ(reads, probes);
        ASSERT_EQ(plan.videos.size(), 1U);
        EXPECT_EQ(plan.videos.front().error_code, code);
        if (usage) {
            EXPECT_EQ(plan.command_wrong, usage);
        } else {
            EXPECT_FALSE(plan.command_wrong);
        }
        EXPECT_TRUE(plan.jobs.empty());
        ASSERT_EQ(plan.list.entries.size(), 1U);
        EXPECT_EQ(plan.list.entries.front().path, path);
    };
    check("not-a-directory.mkv/*.mkv", "no_match", nullptr, 0);
    check("missing.mkv", "unreadable", nullptr, 1);
    check("input.yuv", "", "--size is required", 1);
    check("small.mkv", "", "The crop entered for small.mkv (top:bottom:left:right 180:180:0:0) leaves less than "
                           "16x16 of its 640x360 picture.", 1);
}

TEST(CommandLine, DurationHintsKeepTheRequestedStartAndUseTheShorterEnd) {
    const auto check = [](const Words& flags, const char* correction) {
        SCOPED_TRACE(correction);
        ComparisonCase run(compare_args(flags));
        run.args.align = false;
        VideoInfo shorter = run.group.source;
        shorter.path = "short.mkv";
        shorter.duration = 1;
        auto& plan = run.reset_plan({"psnr"});
        plan.plan(shorter.path, [&] { return CommandRead{shorter, {}}; }, "no ffmpeg");
        ASSERT_EQ(plan.videos.size(), 1U);
        const auto& video = plan.videos.front();
        EXPECT_EQ(video.error_code, "not_comparable");
        EXPECT_NE(video.error.find(correction), std::string::npos) << video.error;
        EXPECT_FALSE(plan.command_wrong);
        EXPECT_TRUE(plan.jobs.empty());
    };
    check({}, "--duration 1 ");
    check({"--range", "0.250-"}, "--range 0.25-1 ");
    check({"--frames", "6-"}, "--frames 6-23 ");
}

TEST(CommandLine, SavedAlignmentChangesTheQueuedFramesButKeepsTheRequestedList) {
    const test::Folder files;
    const auto reference = files.write("ref.mkv", "reference");
    const auto cut = files.write("cut.mkv", "without the first second");
    const auto key = alignment_key(sampled_file_hash(reference).value(), sampled_file_hash(cut).value(),
                                   CropChoice(CropMode::none), {});
    Alignment alignment;
    alignment.outcome = Alignment::Outcome::offset;
    alignment.offset = -24;
    alignment.fps = 24;
    alignment.reference_frames = 240;
    alignment.test_frames = alignment.common_frames = 216;
    save_alignment(files.path(), key, alignment);

    const std::pair<ComparedRange, std::optional<ComparedRange>> cases[] = {
        {{}, ComparedRange{24, 240, RangeUnit::frames}},
        {{24, 48, RangeUnit::frames}, ComparedRange{24, 48, RangeUnit::frames}},
        {{23, 48, RangeUnit::frames}, std::nullopt},
    };
    for (const auto& [requested, queued] : cases) {
        SCOPED_TRACE(requested.start);
        ComparisonCase run(compare_args({"--align", "on", "--black-bars", "none"}));
        if (!requested.whole()) run.args.frames.emplace(requested.start, requested.end);
        run.group.source.path = run.group.reference = reference;
        run.group.source.duration = 10;
        VideoInfo tested = run.group.source;
        tested.path = cut;
        tested.duration = 9;
        auto& planner = run.reset_plan({"psnr"}, {.folder = files.path(), .read = true, .save = false});
        planner.use_for_alignment("no ffprobe", &run.quiet, {}, {});
        planner.plan(cut, [&] { return CommandRead{tested, {}}; }, "no ffmpeg");

        ASSERT_EQ(planner.videos.size(), 1U);
        const auto& video = planner.videos.front();
        ASSERT_TRUE(video.alignment.is_object()) << video.error;
        EXPECT_EQ(video.alignment.at("from_saved"), true);
        ASSERT_EQ(planner.list.entries.size(), 1U);
        const auto& saved = planner.list.entries.front().options;
        EXPECT_EQ(saved.compared_range(), requested);
        EXPECT_FALSE(saved.leads.any());
        if (queued) {
            ASSERT_EQ(planner.jobs.size(), 1U) << video.error;
            EXPECT_EQ(planner.jobs.front().options.leads, (Leads{24, 0}));
            EXPECT_EQ(planner.jobs.front().options.compared_range(), *queued);
        } else {
            EXPECT_EQ(video.error_code, codes::not_comparable);
            EXPECT_TRUE(planner.jobs.empty());
        }
    }
}

TEST(CommandLine, StructuralMetricNotesIdentifyWhichSideBorrowedColourTags) {
    for (int tagged = 0; tagged < 4; ++tagged) {
        SCOPED_TRACE(tagged);
        ComparisonCase context;
        auto& planner = context.reset_plan({"3ssim"});
        auto& source = context.group.source;
        auto copy = source;
        copy.path = "copy.mkv";
        const auto tag = [](VideoInfo& info) {
            info.color_transfer = "bt709";
            info.color_primaries = "bt709";
        };
        if (tagged & 1) tag(source);
        if (tagged & 2) tag(copy);
        planner.plan(copy.path, [&] { return CommandRead{copy, {}}; }, "");
        ASSERT_EQ(planner.videos.size(), 1u);
        const auto& video = planner.videos.front();
        ASSERT_EQ(planner.jobs.size(), 1u) << video.error;
        const auto& codes = video.note_codes;
        EXPECT_EQ(std::count(codes.begin(), codes.end(), "colours_guessed"), tagged == 0 ? 2 : 0);
        EXPECT_EQ(std::count(codes.begin(), codes.end(), "colours_taken"), tagged == 1 || tagged == 2 ? 1 : 0);
        if (tagged == 1) { EXPECT_EQ(video.colours_taken, "the test video"); }
        if (tagged == 2) { EXPECT_EQ(video.colours_taken, "the reference"); }
        ASSERT_TRUE(video.info);
        EXPECT_EQ(video.info->color_transfer, copy.color_transfer);
        EXPECT_EQ(video.source.color_transfer, source.color_transfer);
    }
}

TEST(CommandLine, LongCpuWarningUsesTheRequestedRange) {
    for (bool restricted : {false, true}) {
        SCOPED_TRACE(restricted);
        ComparisonCase run;
        if (restricted) run.args.duration_ms = 60'000;
        run.group.source.duration = 900;
        run.group.source.nb_frames = 21600;
        auto copy = run.group.source;
        copy.path = "copy.mkv";
        auto& planner = run.reset_plan({"ssimulacra2", "butteraugli"});
        planner.plan(copy.path, [&] { return CommandRead{copy, {}}; }, "");
        ASSERT_EQ(planner.jobs.size(), 1u);
        const auto& notes = planner.videos.at(0).note_codes;
        EXPECT_EQ(std::count(notes.begin(), notes.end(), "long_cpu_run"), restricted ? 0 : 1);
    }
}

TEST(CommandLine, ResolutionTestsCollapseClampedWidthsAndKeepApplicableMetrics) {
    ComparisonCase run(compare_args({"--resolution-test", "1280", "--resolution-test", "1920", "--fps", "24"}));
    VideoInfo sdr = with_assumed_colour(run.group.source, "bt709");
    sdr.path = "test.mkv";
    run.group.source = with_assumed_colour(run.group.source, "pq-bt2020");
    auto& planner = run.reset_plan({"vmaf", "vmaf_hdr"});
    planner.plan(sdr.path, [&] { return CommandRead{sdr, {}}; }, "no ffmpeg");
    planner.plan_resolution_tests("no ffmpeg");
    ASSERT_EQ(planner.videos.size(), 2U);
    ASSERT_EQ(planner.jobs.size(), 2U);
    ASSERT_EQ(planner.list.entries.size(), 2U);
    for (const auto& video : planner.videos) {
        EXPECT_EQ(video.metrics, Words{"vmaf"});
        EXPECT_TRUE(video.failures.empty());
        ASSERT_EQ(video.not_applicable.size(), 1U);
        EXPECT_EQ(video.not_applicable.front().first, "vmaf_hdr");
        EXPECT_EQ(video.not_applicable.front().second.code,
                  video.resample_test ? codes::hdr_vmaf_resolution_test : codes::hdr_vmaf_colours);
    }
    const auto& scaled = planner.videos.back();
    ASSERT_TRUE(scaled.resample_test);
    EXPECT_EQ(scaled.resample_test->width, 638);
    EXPECT_EQ(scaled.saved_path(), run.group.reference);
    EXPECT_EQ(std::ranges::count(scaled.note_codes, codes::resolution_test_width), 1);
    const auto notes = unused_argument_notes(run.groups);
    ASSERT_EQ(notes.size(), 1U);
    EXPECT_TRUE(notes.front().starts_with("--fps is not used"));
}

TEST(CommandLine, ExplicitAndSavedWeakSegmentsInTablesAndReports) {
    const auto read = compare_args({"--worst", "5", "--segments", " VMAF<90, butteraugli>2.5", "--segments-all",
                                    "--segment-min-frames", "2", "--segment-merge-frames", "0", "--segments-dir",
                                    "out"});
    EXPECT_EQ(read.worst, 5);
    EXPECT_EQ(read.segments_dir, "out");
    EXPECT_EQ(read.segment_min_frames, 2);
    EXPECT_EQ(read.segment_merge_frames, 0);
    std::vector<TestVideo> videos(2);
    videos[0].path = "a.mkv";
    videos[0].result = test::comparison("ref.mkv", videos[0].path,
                                        {test::scores("butteraugli", {1, 2.75F, 3, 1}),
                                         test::scores("vmaf", {96, 70, 60, 96})});
    videos[1].path = "b.mkv";  // No result, omitted from both reports.
    const auto text = segments_text(videos, segment_rules(read), 10);
    for (const auto* label : {"a.mkv: 1 segment where vmaf<90 and butteraugli>2.5: 2 frames",
                              "Butteraugli max", "VMAF v0.6.1 min", "3.0000"}) {
        EXPECT_NE(text.find(label), std::string::npos) << label << text;
    }
    EXPECT_EQ(text.find("Butteraugli min"), std::string::npos) << text;

    auto args = compare_args({"--segments", " Saved", "--segment-merge-frames", "1", "--segments-report", "r.csv"});
    EXPECT_TRUE(args.segments_saved);
    EXPECT_TRUE(args.segments.empty());
    EXPECT_EQ(args.segments_report, "r.csv");
    Settings settings;
    settings.weak_segment_conditions = {"vmaf<80", "ssimulacra2<60"};
    settings.weak_segments_all = true;
    settings.weak_segment_min_frames = 2;
    settings.weak_segment_merge_frames = 5;
    EXPECT_EQ(take_saved_segments(args, settings, {"vmaf", "psnr"}), Words{"ssimulacra2<60"});

    const test::Folder files;
    const std::vector<std::pair<TestVideo*, Path>> report{{&videos[0], "ref.mkv"}, {&videos[1], "ref.mkv"}};
    const auto rules = segment_rules(args);
    for (const auto& file : {files / "r.json", files / "r.CSV"}) {
        SCOPED_TRACE(path_text(file));
        Words said;
        const auto say = [&](const std::string& message) { said.push_back(message); };
        EXPECT_TRUE(write_segments_report(report, rules, file, "every video", {say, say}));
        EXPECT_EQ(said, Words{"Weak segments of every video in " + path_text(file)});
    }
    EXPECT_EQ(read_whole_file(files / "r.CSV"),
              "\xEF\xBB\xBF"
              "video,reference,first_frame,last_frame,start_time,end_time,frames,vmaf_min,vmaf_max,vmaf_mean\r\n"
              "a.mkv,ref.mkv,1,2,0.03333333333333333,0.1,2,60.0,70.0,65.0\r\n");
    const auto json = test::read_json(files / "r.json");
    const auto& entries = json.at("videos");
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries.at(0).at("name"), "a.mkv");
    EXPECT_EQ(entries.at(0).at("segment_count"), 1);
    EXPECT_EQ(json.at("conditions"), Json::array({"vmaf<80"}));
    EXPECT_EQ(json.at("combine"), "all");
    EXPECT_EQ(json.at("min_frames"), 2);
    EXPECT_EQ(json.at("merge_frames"), 1);  // CLI override.
}

TEST(CommandLine, NamedProfilesPresetsAndExplicitSegmentOverrides) {
    Settings settings;
    const Words both{"vmaf", "ssimulacra2"};
    const Words saved{"vmaf<80", "ssimulacra2<60"};
    settings.weak_segment_conditions = saved;
    settings.weak_segments_all = true;
    settings.weak_segment_profiles_json = R"([{"name": "Anime", "conditions": ["vmaf<93", "psnr<38"]}])";
    const auto resolve = [&](const Words& flags, const Words& metrics, const Words& expected,
                             const Words& omitted = {}, const std::string& fallback = {}) {
        SCOPED_TRACE(Json(flags).dump() + " for " + Json(metrics).dump());
        auto args = compare_args(flags);
        EXPECT_TRUE(args.segments_saved);
        std::optional<WeakCondition> taken;
        EXPECT_EQ(take_saved_segments(args, settings, metrics, &taken), omitted);
        EXPECT_EQ(condition_texts(args.segments), expected);
        EXPECT_EQ(taken ? taken->text() : std::string{}, fallback);
        return args;
    };
    const auto named = resolve({"--segments", "profile: anime"}, {"vmaf"}, {"vmaf<93"}, {"psnr<38"});
    EXPECT_EQ(named.segments_profile, "anime");
    const auto preset = resolve({"--segments", "preset:Grainy-Film"}, {"vmaf"}, {"vmaf<85"}, {"ssimulacra2<55"});
    EXPECT_EQ(preset.segments_preset, "Grainy-Film");
    EXPECT_EQ(preset.segment_min_frames, 6);
    const std::pair<const char*, const char*> refused[] = {
        {"preset:anime",
         "no weak segment preset has that name; choose from: animation, cgi, digital, grainy-film, hdr, preview"},
        {"preset:hdr", "none of the preset's conditions (cvvdp<9) is on a metric compared (-m)"},
        {"profile:CGI", "no weak segment profile has that name; the app's: Default, Anime"},
    };
    for (const auto& [name, reason] : refused) {
        SCOPED_TRACE(name);
        auto args = compare_args({"--segments", name});
        EXPECT_EQ(rejection<std::invalid_argument>([&] { take_saved_segments(args, settings, {"vmaf"}); }),
                  std::string("--segments ") + name + ": " + reason);
    }

    // Replace in place, keeping both overrides on one metric (#135).
    const auto changed = resolve({"--segments", " preset:grainy-film, vmaf<80 ,psnr<30"},
                                 {"vmaf", "psnr", "ssimulacra2"}, {"vmaf<80", "ssimulacra2<55", "psnr<30"});
    EXPECT_EQ(changed.segments_preset, "grainy-film");
    EXPECT_EQ(changed.segment_min_frames, 6);
    resolve({"--segments", "preset:grainy-film,vmaf<85,vmaf>20"}, both, {"vmaf<85", "vmaf>20", "ssimulacra2<55"});
    resolve({"--segments", "saved,vmaf<85"}, {"vmaf"}, {"vmaf<85"}, {"ssimulacra2<60"});
    const auto explicit_rule =
        resolve({"--segments", "saved,ssimulacra2<50"}, {"vmaf"}, {"vmaf<80", "ssimulacra2<50"});
    EXPECT_EQ(segments_refusal(explicit_rule.segments, {"vmaf"}),
              "--segments: ssimulacra2 is not one of the metrics compared (-m)");
    settings.weak_segment_profiles_json = R"([{"name": "Empty", "conditions": []}])";
    resolve({"--segments", "profile:empty,vmaf<90"}, {"vmaf"}, {"vmaf<90"});
    EXPECT_TRUE(resolve({"--segments", "saved"}, both, saved).segments_all);
    EXPECT_FALSE(resolve({"--segments", "saved", "--segments-any"}, both, saved).segments_all);
    const auto cgi = resolve({"--segments", "preset:cgi", "--segments-all"}, both, {"vmaf<92", "ssimulacra2<70"});
    EXPECT_TRUE(cgi.segments_all);

    // Without an applicable rule, prefer the graph metric, then the first one scored.
    settings.graph_metric = "vmaf";
    resolve({"--segments", "saved"}, {"psnr"}, {"psnr<35"}, saved, "psnr<35");
    settings.weak_segment_conditions.clear();
    resolve({"--segments", "saved"}, {"psnr", "vmaf"}, {"vmaf<85"}, {}, "vmaf<85");
    resolve({"--segments", "saved"}, {"psnr", "ssim"}, {"psnr<35"}, {}, "psnr<35");
}

void refused(const Words& argv, const std::string& reason) {
    EXPECT_EQ(error_of(argv), "error: " + reason) << Json(argv).dump();
}

void error_starts(const Words& argv, bool jsonl, const std::string& prefix) {
    const auto error = error_of(argv, jsonl);
    EXPECT_TRUE(error.starts_with("error: " + prefix)) << Json(argv).dump() << error;
}

TEST(CommandLine, ArgumentRulesNameConflictingOptionsAndUseTheLastValue) {
    const auto exclusive = [](const Words& argv, const std::string& later, const std::string& earlier) {
        refused(argv, "argument " + later + ": not allowed with argument " + earlier);
    };
    exclusive({"compare", "--list", "a.json", "-m", "psnr"}, "-m/--metrics", "--list");
    exclusive({"compare", "--source-lead", "1", "--list", "a.json"}, "--list", "--source-offset/--source-lead");
    exclusive({"compare", "--batch", "b.csv", "--save-list", "a.json"}, "--save-list", "--batch");
    exclusive({"compare", "--batch", "b.csv", "--difference"}, "--difference", "--batch");
    exclusive(compare_command({"--no-cache", "--cache-dir", "x"}), "--cache-dir", "--no-cache");
    exclusive(compare_command({"--settings", "s.json", "--no-settings"}), "--no-settings", "--settings");
    exclusive(compare_command({"--segments", "vmaf<90", "--segments-all", "--segments-any"}),
              "--segments-any", "--segments-all");
    const std::string videos = ": not allowed with REFERENCE and TEST: its list gives the videos";
    refused(compare_command({"--list", "a.json"}), "argument --list" + videos);
    refused({"compare", "--batch", "list.csv", "ref.mkv", "a.mkv"}, "argument --batch" + videos);
    refused({"compare", "a", "b", "--stills", "d", "--stills-from", "segments"},
            "argument --stills-from: segments only with --segments, whose segments it takes");
    EXPECT_EQ(compare_args({"--stills", "d", "--stills-from", "segments", "--stills-from", "worst"}).stills_from,
              "worst");
    refused({"compare", "a", "b", "--black-bars", "none", "--test-crop", "2:2:0:0"},
            "--black-bars cannot be given with --source-crop or --test-crop: the crops given are cut, and no "
            "black bars are detected.");

    const std::string another =
        "A start offset given as a time cannot go with another start offset: it says where the test "
        "video starts, and lining them up finds both offsets.";
    const auto offsets = [&](const char* source, const char* test, const char* first, const char* second) {
        SCOPED_TRACE(source);
        refused({"compare", "a", "b", source, "3", test, "0:08"}, another);
        const auto both = compare_args({source, "3", test, "4"});
        EXPECT_EQ(both.source_lead, 3);
        EXPECT_EQ(both.test_lead, 4);
        refused({"align", "a", "b", source, first, test, second},
                "--source-offset and --test-offset cannot both be given: each says where the other video starts.");
    };
    offsets("--source-offset", "--test-offset", "0", "0");
    offsets("--source-lead", "--test-lead", "3", "4");
    refused({"compare", "a", "b", "--source-lead", "8.0", "--test-lead", "3"}, another);
    refused({"compare", "a", "b", "--test-offset", "8.0", "--frames", "0-9"},
            "A start offset given as a time cannot go with a range: it says where the test video starts, and lining "
            "them up sets the range. Give the offset in frames to score a range of your own.");
    const auto last = compare_args({"--test-lead", "8.0", "--test-lead", "3", "--frames", "0-9"});
    EXPECT_EQ(last.test_lead, 3);
    EXPECT_FALSE(last.test_lead_near);
    EXPECT_EQ(last.frames, std::make_pair(0LL, 10LL));
    refused({"compare", "a", "--resolution-test", "1280", "--source-lead", "0"},
            "--source-offset and --test-offset cannot be given with --resolution-test: a resolution test has one "
            "video, the reference.");
}

TEST(CommandLine, UsageErrorsExplainTheCorrection) {
    const std::string missing = "the following arguments are required: ";
    refused({"compare", "--resolution-test", "1280"}, missing + "REFERENCE");
    refused({"bitrate"}, missing + "VIDEO");
    refused({"bdrate", "--anchor", "a.csv"}, missing + "--test");
    refused({"stills", "a", "b", "--at", "1"}, missing + "--out");
    refused({"stills", "a", "--at", "1", "--out", "x"}, missing + "TEST");
    refused({"stills", "a", "b", "--out", "x"}, "one of the arguments --at --at-file is required");
    refused({"bitrate", "a.mkv", "--no-adjust-start"}, "argument --no-adjust-start: only with --csv, whose times it sets");
    refused({"bitrate", "a.mkv", "--metrics", "vmaf"}, "unrecognized arguments: --metrics vmaf");
    refused({"report", "a.metrics.json", "--cache-dir", "x"}, "unrecognized arguments: --cache-dir x");
    refused({"saved", "list", "--no-cache"}, "unrecognized arguments: --no-cache");
    refused({"bdrate", "--anchor", "a", "--test", "b", "--weights", "vmaf=1"},
            "unrecognized arguments: --weights vmaf=1");
    refused({"saved", "relocate", "a"}, "relocate needs two ITEMs: the folder FROM and the folder TO");
    refused({"saved", "delete"}, "delete needs at least one ITEM: a saved comparison's ID (saved list gives them)");
    refused({"saved", "audit", "--worst", "3"}, "audit takes --report, --metrics, --filter, --json and --csv only");
    refused({"saved", "list", "--report", "card"}, "arguments --report and --metrics: only with audit");
    refused({"saved", "audit", "abcdef"}, "audit takes no ITEM: it reads every saved comparison");
    refused({"settings", "import", "a", "b"}, "import takes one FILE");
    refused({"settings", "import", "a", "--no-settings"},
            "argument --no-settings: not with import, which writes the settings");
    refused({"stills", "a", "b", "--at", "1", "--out", "x", "--size", "huge"},
            "argument --size: invalid choice: 'huge' (choose from compared, native)");
    refused({"stills", "a", "b", "--at", "1", "--out", "x", "--source-lead", "-1"},
            "argument --source-offset/--source-lead: invalid start offset: '-1' "
            "(the frames passed over at the video's start, from 0)");

    const auto invalid = [](const Words& flags, const std::string& reason) {
        refused(compare_command(flags), "argument " + flags.front() + ": " + reason);
    };
    invalid({"--more-gpu-at-once", "yes"}, "invalid choice: 'yes' (choose from on, off)");
    invalid({"--align-whole-video", "auto"}, "invalid choice: 'auto' (choose from on, off)");
    invalid({"--threads", "129"}, "must be from 0 to 128");
    invalid({"--timeout", "0"}, "must be above 0");
    invalid({"--fail-on-segments"}, "only with --segments, whose conditions find the weak segments");
    invalid({"--require-evaluated"}, "only with --require or --fail-on-segments");
    const Words dependent[] = {{"--segments-dir", "out"}, {"--segments-report", "r.json"}, {"--segments-any"}};
    for (const auto& flags : dependent) invalid(flags, "only with --segments, whose segments it shapes");
    invalid({"--segments", "vmaf=90"},
            "invalid condition 'vmaf=90': write METRIC<VALUE or METRIC>VALUE, such as vmaf<90");
    invalid({"--segments", "preset:hdr,profile:Film"},
            "give one of saved, profile:NAME and preset:KEY, not preset:hdr and profile:Film");
    invalid({"--name", "{tset}"},
            "{tset} is not a field: use {test}, {reference}, {version}, {date}, {time} or {sequence}");
    invalid({"--name", "{test"}, "a { with no } after it (write {{ for a brace)");
    invalid({"--name", "{sequence}"}, "{sequence} is a --batch row's sequence: only with --batch");
    const auto invalid_prefix = [](const Words& flags, const std::string& prefix) {
        error_starts(compare_command(flags), false, "argument " + prefix);
    };
    invalid_prefix({"--segments", "vmav<90"}, "--segments: unknown metric vmav; choose from: ");
    invalid_prefix({"--segments", "saved,vmaf=80"}, "--segments: invalid condition 'vmaf=80'");
    invalid_prefix({"--name", "runs/{test}"}, "--name: it names files, not folders");
    invalid_prefix({"--model-hdr", "vmaf_v1_3d0h"}, "--model-hdr: invalid choice:");
    invalid_prefix({"--source-crop", "16385:0:0:0"}, "--source-crop: invalid crop:");
    invalid_prefix({"--source-lead", "0:00"}, "--source-offset/--source-lead: invalid start offset:");
    const std::pair<const char*, const char*> gates[] = {
        {"vmaf=90", "invalid rule"}, {"vmaf.mean>=90", "unknown statistic mean"}, {"foo>1", "unknown metric foo"},
        {"vmaf>=x", "invalid rule"}, {"", "no rule given"}};
    for (const auto& [rule, reason] : gates) invalid_prefix({"--require", rule}, std::string("--require: ") + reason);
}

TEST(CommandLine, UsageErrorsRespectProgressJsonl) {
    // Match the reason too: missing inputs can mask a conflicting option.
    const std::string subsample = "argument --subsample: invalid parse value: 'x'";
    error_starts(compare_command({"--subsample", "x", "--progress", "jsonl"}), true, subsample);
    EXPECT_EQ(error_of(compare_command({"--progress", "jsonl", "--subsample", "x"}), true), "error: " + subsample);
    error_starts(compare_command({"--nothing", "--progress", "jsonl"}), true, "unrecognized arguments: --nothing");
    error_starts(compare_command({"--name", "{nothing}", "--progress", "jsonl"}), true, "argument --name: {nothing}");
    error_starts(compare_command({"--prog=jsonl", "--frames", "banana"}), true, "argument --frames: invalid frame");
    const Words conflict{"--progr", "jsonl", "--source-lead", "0:10", "--frames", "0-5"};
    error_starts(compare_command(conflict), true, "A start offset given as a time cannot go with a range");
    error_starts({"compare", "--progr", "jsonl", "--source-lead", "0:10", "--frames", "0-5"}, true,
                 "the following arguments are required: REFERENCE, TEST");
    error_starts({"compare", "a.mkv", "--threads", "x", "--progress", "jsonl", "--progress", "text"}, false,
                 "argument --threads: invalid int value");
    error_starts(compare_command({"--progress", "json"}), false, "argument --progress: invalid choice");
    error_starts({"compare", "a.mkv", "--progress", "--frames", "1-2"}, false,
                 "argument --progress: expected one argument");
    error_starts(compare_command({"--threads", "x", "--", "--progress", "jsonl"}), false,
                 "argument --threads: invalid int value");
    error_starts({"bitrate", "a.mkv", "--progress", "jsonl"}, false, "unrecognized arguments: --progress");
}

TEST(CommandLine, VideoPatternsRespectUnicodeAndProduceAbsolutePaths) {
    const auto& reference = cli_reference().at("patterns");
    const test::Folder files;
    const auto expand = [](const Path& folder, Words tests) {
        for (auto& name : tests) name = path_text(folder / platform::path_from_text(name));
        Words matches;
        for (const auto& path : expand_tests(tests, folder / "ref.mkv")) {
            auto relative = path_text(path.lexically_relative(folder));
#ifdef _WIN32
            std::ranges::replace(relative, '\\', '/');
#endif
            matches.push_back(relative);
        }
        return matches;
    };
    for (const Json& file : test::rows(reference, "files", 11)) {
        const std::string name = file.get<std::string>();
        const Path path = files.path() / platform::path_from_text(name);
        std::filesystem::create_directories(name.ends_with("/") ? path : path.parent_path());
        if (!name.ends_with("/")) {
            test::write_fixture(path, {});
        }
    }
    for (const Json& expected : test::rows(reference, "cases", 16)) {
        SCOPED_TRACE(expected.at("tests").dump());
#ifndef _WIN32
        if (expected.value("windows", false)) {
            continue;  // names ignore case on Windows only
        }
#endif
        EXPECT_EQ(expand(files.path(), expected.at("tests").get<Words>()), expected.at("found").get<Words>());
    }
    EXPECT_EQ(found_nothing(files / "nothing*.mkv"), "no file matches it");
    EXPECT_EQ(found_nothing(files / "missing.mkv"), std::nullopt);

    // One wildcard consumes one character, even in multibyte UTF-8.
    const auto unicode = files / "videos";
    std::filesystem::create_directory(unicode);
    for (const char* file : {"\xC3\xA9t\xC3\xA9.mkv", "\xE6\x97\xA5.mkv", "ab.mkv", "ref.mkv"}) {
        test::write_fixture(unicode / platform::path_from_text(file), {});
    }
    EXPECT_EQ(expand(unicode, {"?.mkv"}), Words{"\xE6\x97\xA5.mkv"});
    EXPECT_EQ(expand(unicode, {"?t?.mkv"}), Words{"\xC3\xA9t\xC3\xA9.mkv"});
    EXPECT_EQ(expand(unicode, {"[\xC3\xA0-\xC3\xAF]t*"}), Words{"\xC3\xA9t\xC3\xA9.mkv"});
    EXPECT_EQ(expand(unicode, {"[!a\xC3\xA9r]*.mkv"}), Words{"\xE6\x97\xA5.mkv"});
#ifdef _WIN32
    EXPECT_EQ(expand(unicode, {"\xC3\x89T*"}), Words{"\xC3\xA9t\xC3\xA9.mkv"});  // names ignore case in every language
#endif

    // Saved results must reopen from a different working folder.
    const Path here = std::filesystem::current_path();
    EXPECT_EQ(absolute_path(python_path("../clips/reference.mkv")), here / ".." / "clips" / "reference.mkv");
    EXPECT_EQ(absolute_path(here / "a.mkv"), here / "a.mkv");
    const std::vector<Path> found = expand_tests({"swap.mkv", "missing*.mkv"}, "reference.mkv");
    ASSERT_EQ(found.size(), 2U);
    EXPECT_EQ(found[0], here / "swap.mkv");
    EXPECT_EQ(found[1], here / "missing*.mkv");
    EXPECT_EQ(found_nothing(found[1]), "no file matches it");
}

TEST(CommandLine, BatchGroupsReferencesAndReportsInvalidRows) {
    const Path folder = Path("C:") / "clips";
    const std::vector<BatchGroup> groups = read_batch_file("\xEF\xBB\xBFReference,Test,Sequence,Class\r\n"
                                                           "a/ref.mkv,a/crf20.mkv,A,\"film, dark\"\r\n"
                                                           "b/ref.mkv,b/*.mkv,,game\r\n"
                                                           "./a/ref.mkv,a/crf30.mkv,A,\"film, dark\"\r\n",
                                                           folder, "list.csv");
    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[0].reference, folder / "a" / "ref.mkv");
    ASSERT_EQ(groups[0].rows.size(), 2u);
    EXPECT_EQ(groups[0].rows[0].test, path_text(folder / "a" / "crf20.mkv"));
    EXPECT_EQ(groups[0].rows[1].test, path_text(folder / "a" / "crf30.mkv"));
    EXPECT_EQ(groups[0].rows[1].line, 4u);
    EXPECT_EQ(groups[0].rows[0].sequence, "A");
    EXPECT_EQ(groups[0].rows[0].text.at("class"), "film, dark");
    ASSERT_EQ(groups[1].rows.size(), 1u);
    EXPECT_EQ(groups[1].rows[0].test, path_text(folder / "b" / "*.mkv"));
    EXPECT_EQ(groups[1].rows[0].sequence, "");
    const auto missing_test = [&] { read_batch_file("reference,video\nref.mkv,a.mkv\n", folder, "list.csv"); };
    EXPECT_EQ(rejection<std::runtime_error>(missing_test), "list.csv: no test column");
    const auto refused = [&](const char* csv) {
        return rejection<std::runtime_error>([&] { read_batch_file(csv, folder, "list.csv"); });
    };
    const auto blank = refused("reference,test\nref.mkv,\n");
    EXPECT_NE(blank.find("line 2"), std::string::npos) << blank;
    EXPECT_NE(blank.find("test"), std::string::npos) << blank;
    const auto header_only = refused("reference,test\n");
    EXPECT_NE(header_only.find("no rows"), std::string::npos) << header_only;
}

TEST(CommandLine, BatchExportsOnlyRequestedScoresAndNamesEachVariant) {
    const auto parsed = parse_arguments({"compare", "--batch", "list.csv", "--scores-csv", "scores.csv",
                                         "--name", "{sequence}-{test}"});
    EXPECT_EQ(parsed.compare.batch, "list.csv");
    EXPECT_EQ(parsed.compare.scores_csv, "scores.csv");
    EXPECT_FALSE(parsed.compare.reference);

    // Extra batch columns must never supply a missing score or bitrate.
    const auto groups = read_batch_file("reference,test,sequence,class,kbps,vmaf,psnr\r\n"
                                        "ref.mkv,a.mkv,A,\"film, dark\",999,999,999\r\n"
                                        "ref.mkv,b.mkv,,game,999,999,999\r\n"
                                        "ref.mkv,c.mkv,C,animation,999,999,999\r\n",
                                        {}, "list.csv");
    ASSERT_EQ(groups.size(), 1U);
    const auto& rows = groups.front().rows;
    ASSERT_EQ(rows.size(), 3U);
    for (const auto& row : rows) {
        for (const auto* key : {"kbps", "vmaf", "psnr"}) EXPECT_EQ(row.text.at(key), "999") << key;
    }

    const test::Folder files;
    ComparisonCase run(parsed.compare);
    run.args.scores_csv = path_text(files / "scores.csv");
    auto& videos = run.reset_plan().videos;
    auto scored = scored_video(true);
    scored.batch_row = &rows[0];
    scored.result->distorted_info.bit_rate = 2000000;
    scored.metrics = {"vmaf"};
    videos = {scored, scored, scored_video(false)};
    videos[1].variant = " [without film grain]";
    videos[2].path = videos[2].result->distorted = "b.mkv";
    videos[2].batch_row = &rows[1];  // no sequence, no bitrate
    auto& resized = videos.emplace_back(scored_video(false));
    resized.path = "ref [downscale-160w-upscale].mkv";  // no batch row
    resized.result->resample_target = ResampleTarget{160, "160w"};
    auto& partial = videos.emplace_back();
    partial.metrics = {"vmaf"};
    partial.path = "part.mkv";
    auto ranged = test::scores("vmaf", {80, 70});
    ranged.provenance.parameters["range_frames"] = "[1,3]";
    partial.result = test::comparison(run.group.reference, partial.path, {ranged});
    partial.result->distorted_info.bit_rate = 2000000;
    auto& failed = videos.emplace_back();
    failed.path = "unreadable.mkv";
    failed.error = "failed to open the file";
    failed.error_code = codes::unreadable;

    auto& last = videos.emplace_back(scored_video(true));
    last.path = last.result->distorted = "c.mkv";
    last.batch_row = &rows[2];
    last.metrics = {"psnr"};
    last.result->distorted_info.bit_rate = 1500000;

    auto& missing = *run.groups.emplace_back(std::make_unique<Comparison>());
    missing.reference = "gone.mkv";
    missing.error = "not found";
    missing.error_code = codes::unreadable;
    const auto batch = run.write(files).at("batch");
    ASSERT_EQ(batch.size(), 2U);
    EXPECT_EQ(batch.at(1).at("error_code"), codes::unreadable);
    const auto& twin = batch.at(0).at("videos").at(1);
    EXPECT_EQ(twin.at("label"), "a [without film grain].mkv");
    EXPECT_EQ(twin.at("variant_of"), "a.mkv");
    EXPECT_EQ(videos[0].file_name, "A-a");
    EXPECT_EQ(videos[1].file_stem(), "A-a [without film grain]");
    EXPECT_EQ(videos[2].file_name, "ref-b");
    EXPECT_EQ(videos[3].file_name, "ref-ref [downscale-160w-upscale]");
    EXPECT_FALSE(not_in_scores_file(videos[0].name(), scored_rate(*videos[0].result).refusal));
    EXPECT_EQ(another_take_left_out(videos[1]),
              "a [without film grain].mkv: not in the scores file: another take of a.mkv, one point per file");
    const auto omitted = [](const TestVideo& video, RateRefusal reason) {
        EXPECT_EQ(not_in_scores_file(video.name(), scored_rate(*video.result).refusal),
                  video.name() + ": not in the scores file: " + rate_refusal_reason(reason));
    };
    omitted(videos[2], RateRefusal::no_bitrate);
    omitted(videos[3], RateRefusal::resolution_test);
    omitted(videos[4], RateRefusal::range);
    EXPECT_EQ(read_whole_file(files / "scores.csv"),
              "sequence,kbps,vmaf,psnr,test,reference,class\r\n"
              "A,2000.0,80.0,,a.mkv,ref.mkv,\"film, dark\"\r\n"
              "C,1500.0,,41.0,c.mkv,ref.mkv,animation\r\n");
}

TEST(CommandLine, OneFailedWriteKeepsTheOtherOutputsAndFailsTheCommand) {
    const auto check = [](const std::string& blocked) {
        SCOPED_TRACE(blocked);
        const test::Folder files;
        const auto marker = files.write(blocked, "keep");
        ComparisonCase run;
        run.args.csv = path_text(files / "frames");
        run.args.scores_csv = path_text(files / "rates" / "scores.csv");
        run.args.json_path = path_text(files / "report" / "results.json");
        auto& video = run.reset_plan().videos.emplace_back();
        video.path = "a.mkv";
        video.metrics = {"vmaf"};
        video.result = test::comparison(run.group.reference, video.path, {test::scores("vmaf", {87})});
        video.result->distorted_info.bit_rate = 2000000;

        run.write_outputs();
        EXPECT_FALSE(run.outcome.written);
        EXPECT_EQ(run.outcome.exit_code(), exit_failed);
        EXPECT_EQ(read_whole_file(marker), "keep");
        if (blocked != "frames") {
            const auto frames = read_whole_file(files / "frames" / "a.csv");
            EXPECT_TRUE(frames.starts_with("frame,time_s,vmaf,"));
            EXPECT_NE(frames.find("\r\n0,0.000000,87.0,"), std::string::npos);
        }
        if (blocked != "rates") {
            EXPECT_EQ(read_whole_file(files / "rates" / "scores.csv"),
                      "sequence,kbps,vmaf,test,reference\r\nref,2000.0,87.0,a.mkv,ref.mkv\r\n");
        }
        if (blocked != "report") {
            const auto document = test::read_json(files / "report" / "results.json");
            const auto& entry = document.at("videos").at(0);
            EXPECT_EQ(entry.at("metrics").at("vmaf").at("score"), 87.0);
            if (blocked == "frames") {
                EXPECT_FALSE(entry.contains("csv"));
            } else {
                EXPECT_EQ(entry.at("csv"), path_text(files / "frames" / "a.csv"));
            }
        }
    };
    for (const auto* folder : {"frames", "rates", "report"}) check(folder);
}

TEST(CommandLine, AdditionalCvvdpDisplaysReuseTheComparedRangeAndFailIndependently) {
    VmafOptions asked;
    VmafOptions queued = asked;
    queued.set_compared_range({.start = 0, .end = 98, .unit = RangeUnit::frames});
    queued.leads.test = 12;
    const VmafOptions same = with_queued_part(asked, asked, queued);
    EXPECT_EQ(same.compared_range(), queued.compared_range());
    EXPECT_EQ(same.leads.test, 12);

    // Another part, or the same cut otherwise: as asked.
    std::vector<VmafOptions> others(3, asked);
    others[0].set_compared_range({.start = 24, .end = 48, .unit = RangeUnit::frames});
    others[1].leads.source = 5;
    others[2].crop_mode = CropMode::none;
    for (const VmafOptions& other : others) {
        EXPECT_TRUE(with_queued_part(other, asked, queued) == other);
    }

    // A time to look around: its video's is found with it, one of its own is refused.
    asked.source_lead_near = 8.0;
    EXPECT_EQ(with_queued_part(asked, asked, queued).compared_range(), queued.compared_range());
    const auto mismatch = rejection<std::runtime_error>([&] { with_queued_part(asked, VmafOptions(), queued); });
    EXPECT_NE(mismatch.find("lead"), std::string::npos) << mismatch;
    EXPECT_NE(mismatch.find("time"), std::string::npos) << mismatch;

    const test::Folder files;
    ComparisonCase run;
    run.args.csv = run.args.run_dir = path_text(files.path());
    run.args.log_file = path_text(files / "." / "{test}.csv");
    run.group.tests = {"a.mkv"};
    ASSERT_FALSE(name_paths(run.args, run.groups, {}));
    auto& video = run.reset_plan().videos.emplace_back();
    video.path = run.group.tests.front();
    video.metrics = {"cvvdp"};
    video.display = "standard_4k";
    // A saved display can belong to a comparison that also needs fresh work.
    video.facts.emplace().metrics.emplace_back("cvvdp", MetricOutcome{metric_saved, {}, {}});
    video.result.emplace().metric_results.add(SequenceMetricResult{"cvvdp", 9.5, {}, {0}, {0.0}, {9.5F}});
    EXPECT_EQ(video_status(video, false), "ok");
    TestVideo& other = video.other_displays.emplace_back();
    other.path = video.path;
    other.metrics = video.metrics;
    other.display = "standard_hdr_pq";
    other.for_display_only = true;
    other.error = "Durations do not match (10.426 vs 4.170 seconds).";
    other.error_code = codes::not_comparable;
    EXPECT_EQ(video_status(video, false), "partial");
    run.args.require = read_gate_rules("cvvdp>=9");
    const auto document = run.write(files);
    const auto& entry = document.at("videos").at(0);
    EXPECT_EQ(document.at("log_file"), path_text(files / "a.csv"));
    EXPECT_FALSE(std::filesystem::exists(files / "a.csv"));
    EXPECT_TRUE(std::filesystem::exists(files / "a_2.csv"));
    EXPECT_EQ(entry.at("csv"), path_text(files / "a_2.csv"));
    EXPECT_EQ(entry.at("run_file"), path_text(files / "a.metrics.json"));
    const auto& displays = entry.at("cvvdp_displays");
    ASSERT_EQ(displays.size(), 2U);
    EXPECT_EQ(displays.at(0).at("cvvdp").at("score"), 9.5);
    EXPECT_EQ(displays.at(0).at("from_saved_scores"), true);
    EXPECT_EQ(displays.at(1).at("error"), other.error);
    EXPECT_EQ(displays.at(1).at("error_code"), codes::not_comparable);
    const auto& gate = entry.at("gate");
    EXPECT_EQ(gate.at("passed"), false);
    ASSERT_EQ(gate.at("checks").size(), 2U);
    const auto& missing = gate.at("checks").at(1);
    EXPECT_EQ(missing.at("display"), "standard_hdr_pq");
    EXPECT_TRUE(missing.at("value").is_null());
    EXPECT_EQ(missing.at("passed"), false);
    EXPECT_EQ(missing.at("why"), other.error);
}

TEST(CommandLine, SeparateDisplayCsvPreservesEarlierReports) {
    const test::Folder temporary;
    const auto folder = temporary.path();
    std::vector<TestVideo> videos(1);
    TestVideo& video = videos.front();
    video.path = "a b.mkv";  // written as a_b
    video.result.emplace().metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {90.0F}, {}});
    TestVideo& other = video.other_displays.emplace_back();
    other.path = video.path;
    other.display = "standard_hdr_pq";
    other.for_display_only = true;
    other.notes = {"calculated on the CPU"};
    const CvvdpSettings hdr = cvvdp_preset_named(std::string(hdr_cvvdp_preset), "")->settings;
    MetricProvenance made_for_hdr;
    const auto hdr_parameters = hdr.parameters();
    for (const auto& [name, value] : hdr_parameters.items()) {
        made_for_hdr.parameters[name] = value.dump();
    }
    other.result.emplace().metric_results.add(SequenceMetricResult{"cvvdp", 8.5, made_for_hdr, {0}, {0.0}, {8.5F}});
    temporary.write("a_b.csv", "an earlier run's");
    Words said;
    const Reporter reporter{[](const auto&) {}, [&](const auto& text) { said.push_back(text); }};
    ASSERT_TRUE(write_csvs(videos, folder, reporter));
    EXPECT_EQ(said, Words{"note: a_b.csv is there already, so this is written as a_b_2.csv"});
    EXPECT_EQ(read_whole_file(folder / "a_b.csv"), "an earlier run's");
    EXPECT_TRUE(std::filesystem::exists(folder / "a_b_standard_hdr_pq.csv"));

    const auto entry = results_document(VideoInfo{}, videos, summarize(videos), false).at("videos").at(0);
    EXPECT_EQ(entry.at("csv"), path_text(folder / "a_b_2.csv"));
    ASSERT_EQ(entry.at("cvvdp_displays").size(), 2U);
    const auto& first = entry.at("cvvdp_displays").at(0);
    const auto& further = entry.at("cvvdp_displays").at(1);
    EXPECT_FALSE(first.contains("csv"));
    EXPECT_TRUE(first.at("display_parameters").is_null());  // no CVVDP score
    EXPECT_EQ(further.at("csv"), path_text(folder / "a_b_standard_hdr_pq.csv"));
    EXPECT_EQ(further.at("notes").at(0), "calculated on the CPU");
    EXPECT_EQ(further.at("display_parameters"), hdr_parameters);
    EXPECT_EQ(further.at("cvvdp").at("score"), 8.5);
    EXPECT_EQ(further.at("cvvdp").at("per_second").at("seconds"), 1);
}

TEST(CommandLine, NamedReportsPreservePriorRunsAndRejectInputCollisions) {
    const test::Folder temporary;
    ComparisonCase run(compare_args({"--name", "{test}-VML-{version}", "--run-dir", "runs", "--log-file", "run.log",
                                     "--segments", "vmaf<90"}));
    auto& args = run.args;
    ASSERT_EQ(args.name, "{test}-VML-{version}");
    EXPECT_EQ(args.run_dir, "runs");
    EXPECT_EQ(args.log_file, "run.log");

    std::tm started{};
    started.tm_year = 2026 - 1900;
    started.tm_mon = 10;
    started.tm_mday = 7;
    started.tm_hour = 9;
    started.tm_min = 5;
    started.tm_sec = 3;
    NameFields fields = run_fields(started);
    fields.test = "AB-2024-hdr";
    fields.reference = "AB-2024";
    EXPECT_EQ(expand_names("{test}-VML-{version}-{date}-{time}-{{x}}", fields),
              "AB-2024-hdr-VML-" VML_VERSION "-20261107-090503-{x}");
    // A path's braces that make no field stay; a field with no text stays too.
    EXPECT_EQ(expand_names("out{1}/{reference}-{sequence}.json", fields), "out{1}/AB-2024-{sequence}.json");
    EXPECT_EQ(video_field_in("{date}/{reference}.json"), "{reference}");
    EXPECT_EQ(video_field_in("{date}/{x}.json"), std::nullopt);

    args.run_dir.reset();  // Write separately to check the collision notice.
    args.csv = args.frames_json = args.score_summary = path_text(temporary / "scores");
    args.segments_dir = path_text(temporary / "segments");
    auto& videos = run.reset_plan().videos;
    auto& named = videos.emplace_back();
    named.path = "AB-2024-hdr.mkv";
    named.metrics = {"vmaf"};
    named.result = test::comparison(run.group.reference, named.path, {test::scores("vmaf", {96, 80})});
    const std::string stem = "AB-2024-hdr-VML-" VML_VERSION;
    const Path previous = temporary.write("runs/" + stem + ".metrics.json", "an earlier run's");
    // Keep the precise collision warning, then let write_results discover all the exported paths.
    Words said;
    const Reporter reporter{[](const auto&) {}, [&](const auto& text) { said.push_back(text); }};
    name_files(videos, run.group.reference, *args.name, fields);
    ASSERT_TRUE(write_run_files(videos, temporary / "runs", reporter));
    const auto entry = run.write(temporary, fields).at("videos").at(0);
    EXPECT_EQ(said, Words{"note: " + stem + ".metrics.json is there already, so this is written as " + stem +
                          "_2.metrics.json"});
    EXPECT_TRUE(std::filesystem::exists(temporary / "scores" / (stem + ".csv")));
    const Path run_file = temporary / "runs" / (stem + "_2.metrics.json");
    const auto bytes = read_whole_file(run_file);
    EXPECT_EQ(run_from_text(bytes).second, stem);
    const auto reopened = read_comparison(path_text(run_file), temporary / "empty", run.settings);
    const auto* vmaf = reopened.metric_results.frame("vmaf");
    ASSERT_NE(vmaf, nullptr);
    EXPECT_EQ(vmaf->values, (std::vector<float>{96.0F, 80.0F}));
    const auto unknown = rejection<std::runtime_error>(
        [&] { read_comparison("abcdef123456", temporary / "empty", run.settings); });
    EXPECT_NE(unknown.find("no saved comparison"), std::string::npos) << unknown;

    // A malformed run must not hide the other run's scores or let --json replace its input.
    const Path output = temporary / "report.json";
    auto request = parse_arguments({"report", path_text(previous), path_text(run_file), "--quiet", "--no-settings",
                                    "--json", path_text(output)}).saved;
    EXPECT_TRUE(request.profile.no_settings);
    EXPECT_EQ(report(request, Settings{}), exit_input);
    const Json reported = test::read_json(output);
    EXPECT_EQ(reported.at("read_from"), "run files");
    ASSERT_EQ(reported.at("videos").size(), 1U);
    EXPECT_EQ(reported.at("videos").at(0).at("metrics").at("vmaf").at("score"), 88.0);
    request.output.json_path = path_text(run_file);
    EXPECT_EQ(report(request, Settings{}), exit_usage);
    EXPECT_EQ(read_whole_file(run_file), bytes);

    EXPECT_EQ(entry.at("run_file"), path_text(run_file));
    const auto frames = temporary / "scores" / (stem + ".frames.json");
    EXPECT_EQ(entry.at("frames_json"), path_text(frames));
    EXPECT_EQ(test::read_json(frames).at("rows").at(1).at(2), 80.0);
    const auto segments = temporary / "segments" / (stem + ".vmaf.segments.json");
    EXPECT_EQ(entry.at("segment_files").at(0), path_text(segments));
    EXPECT_EQ(entry.at("segment_files").at(1), path_text(temporary / "segments" / (stem + ".vmaf.segments.csv")));
    EXPECT_EQ(test::read_json(segments).at("segment_count"), 1);
    const auto summary = test::read_json(temporary / "scores" / "ref.score-summary.json");
    EXPECT_EQ(summary.at("comparisons").at(0).at("scores").at(0).at("score"), 88.0);
}

TEST(CommandLine, SaysWhereEachMetricIsCalculatedAsThePythonApp) {
    const auto tool = [](const Json& status) {
        ToolStatus found{status.at("name"), status.at("path"), status.at("runnable"), {}, {}, status.at("error")};
        if (!status.at("version").is_null()) status.at("version").get_to(found.version.emplace());
        return found;
    };
    test::check_rows("devices.json", 5, [&](const Json& expected) {
        DeviceFindings found;
        found.tools = ToolsStatus{tool(expected.at("tools").at(0)), tool(expected.at("tools").at(1))};
        VshipFound& vship_found = found.vships[VshipBuild::fast];
        if (const Json& vship = expected.at("vship"); !vship.is_null()) {
            vship_found.first = VshipDevice{vship.at("backend").get<std::string>(), vship.at("name").get<std::string>(),
                                      vship.at("gpu_id").get<int>(), vship.at("version").get<std::string>(), std::nullopt};
        }
        vship_found.second = expected.at("no_vship").get<std::string>();
        // The fixture's "vulkan", "cuda", or "" for the CPU.
        const std::string api = expected.at("vmaf").at("backend").get<std::string>();
        found.vmaf.backend = api == "vulkan" ? GpuApi::vulkan : api == "cuda" ? GpuApi::cuda : GpuApi::none;
        ASSERT_TRUE(api.empty() || found.vmaf.backend != GpuApi::none) << api;
        const auto& device = expected.at("vmaf").at("device");
        if (!device.is_null()) device.get_to(found.vmaf.device.emplace());
        expected.at("vmaf").at("text").get_to(found.vmaf.text);
        found.v1 = V1Probe{expected.at("v1").at("available"), expected.at("v1").at("text")};
        expected.at("cpu_metrics_in_app").get_to(found.cpu_metrics_in_app);
        expected.at("libvmaf_fast_version").get_to(found.libvmaf_fast_version);
        // The reference was made on Windows, where FFmpeg is ffmpeg.exe.
        auto lines = expected.at("lines").get<Words>();
        ASSERT_EQ(lines.size(), 7U);
        for (auto& line : lines) {
            if (const std::size_t at = line.find("ffmpeg.exe"); at != std::string::npos) {
                line.replace(at, 10, platform::executable_name("ffmpeg"));
            }
        }
        // The historical lines precede the newer metrics. The structural group has its own route.
        const auto said = device_lines(found);
        ASSERT_GT(said.size(), lines.size());
        EXPECT_TRUE(std::equal(lines.begin(), lines.end(), said.begin())) << Json(said);
        const std::string route = api == "vulkan" ? "GPU (Vulkan, GPU 0)" : "CPU (built-in SIMD)";
        EXPECT_EQ(std::ranges::count(said, "3-SSIM, HDR PSNR, HDR SSIM, HDR MS-SSIM: " + route), 1) << Json(said);
    });
}

TEST(CommandLine, DecoderAndMetricOptionsOverrideTheirOwnSettings) {
    Settings settings;
    settings.default_gpu_decode = false;
    settings.vvc_decode_on_gpu = false;
    settings.film_grain_default = "without";
    EXPECT_FALSE(row_options({}, settings, {"vmaf"}).gpu_decode);
    EXPECT_EQ(film_grain_choice({}, settings), false);
    const auto arguments = compare_args({"--vvc-decoder", "gpu", "--gpu-decode", "intel", "--film-grain", "with",
                                         "--model-v1", "vmaf_v1_3d0h_2160", "--cvvdp-fill",
                                         "--cvvdp-display", "6-inch phone"});
    const auto options = row_options(arguments, settings, {"vmaf_v1"});
    EXPECT_TRUE(options.gpu_decode);
    EXPECT_TRUE(options.vvc_on_gpu);
    EXPECT_EQ(options.gpu_vendor, GpuVendor::intel);
    EXPECT_EQ(options.model_choice_v1, builtin_choice("vmaf_v1_3d0h_2160"));
    EXPECT_EQ(film_grain_choice(arguments, settings), true);
    settings.film_grain_default = "ask";
    EXPECT_EQ(film_grain_choice({}, settings), std::nullopt);
    const auto displays = cvvdp_displays(arguments, settings);
    ASSERT_EQ(displays.size(), 1U);
    EXPECT_TRUE(displays.front().second.resize_to_display);
    EXPECT_TRUE(display_for({}, VideoInfo{}, true).second.resize_to_display);
    EXPECT_FALSE(display_for({}, VideoInfo{}, false).second.resize_to_display);

    // A metric's own flag wins over group choices and --cpu. Test both saved defaults.
    struct RouteCase {
        Words flags;
        std::vector<std::pair<const char*, bool>> expected;
    };
    const RouteCase routes[] = {
        {{"--vmaf-on", "gpu"}, {{"vmaf", true}}},
        {{"--vmaf-on", "cpu"}, {{"vmaf", false}, {"vmaf_v1", false}, {"3ssim", true}}},
        {{"--cpu"}, {{"cambi", false}}},
        {{"--cpu", "--cambi-on", "gpu"}, {{"cambi", true}}},
        {{"--vmaf-on", "gpu", "--cambi-on", "cpu"}, {{"cambi", false}}},
        {{"--vmaf-on", "cpu", "--vmaf-v1-on", "gpu"}, {{"vmaf", false}, {"vmaf_v1", true}, {"vmaf_neg", false}}},
        {{"--3ssim-on", "cpu"}, {{"3ssim", false}, {"hdr_psnr", true}}},
        {{"--cpu", "--3ssim-on", "gpu"}, {{"3ssim", true}}},
    };
    for (bool setting : {true, false}) {
        SCOPED_TRACE(setting);
        Settings defaults;
        defaults.vvc_decode_on_gpu = setting;
        test::put(defaults.default_devices, "vmaf", setting ? MetricDevice::gpu : MetricDevice::cpu);
        const auto from = [&](const Words& flags) { return row_options(compare_args(flags), defaults, {"vmaf"}); };
        const auto inherited = from({});
        EXPECT_EQ(inherited.devices.on_gpu("vmaf"), setting);
        EXPECT_EQ(inherited.vvc_on_gpu, setting);
        EXPECT_TRUE(from({"--vvc-decoder", "gpu"}).vvc_on_gpu);
        EXPECT_FALSE(from({"--vvc-decoder", "cpu"}).vvc_on_gpu);
        for (const auto& [flags, expected] : routes) {
            SCOPED_TRACE(Json(flags).dump());
            const auto devices = from(flags).devices;
            for (const auto& [key, gpu] : expected) {
                EXPECT_EQ(devices.on_gpu(key), gpu) << key;
            }
        }
        const DeviceChoices vships = from({"--vship", "vship", "--cvvdp-on", "gpu"}).devices;
        EXPECT_EQ(vships.of("ssimulacra2"), MetricDevice::vship);
        EXPECT_EQ(vships.of("cvvdp"), MetricDevice::gpu);
    }
}

TEST(CommandLine, GpuNamesAndMakersAreCheckedAgainstTheAvailableAdapters) {
    const std::vector<GpuVendor> found{GpuVendor::nvidia, GpuVendor::intel};
    EXPECT_EQ(missing_gpu_maker("amd", found, true), "--gpu-decode amd: this PC has no AMD GPU (it has NVIDIA, Intel).");
    EXPECT_EQ(missing_gpu_maker("intel", found, true), std::nullopt);
    EXPECT_EQ(missing_gpu_maker("auto", {}, true), std::nullopt);
    EXPECT_EQ(missing_gpu_maker(std::nullopt, {}, true), std::nullopt);
    EXPECT_EQ(missing_gpu_maker("amd", {}, false), std::nullopt);
#ifdef __APPLE__
    EXPECT_EQ(mac_gpu_decode_refusal("nvidia"),
              "--gpu-decode nvidia: a Mac decodes with its own GPU (VideoToolbox); use --gpu-decode auto.");
    EXPECT_TRUE(mac_gpu_decode_refusal("intel"));
    EXPECT_TRUE(mac_gpu_decode_refusal("amd"));
    EXPECT_FALSE(mac_gpu_decode_refusal("auto"));
    EXPECT_FALSE(mac_gpu_decode_refusal(std::nullopt));
#endif
    EXPECT_EQ(compare_args({"--gpu", "radeon"}).gpu, "radeon");
    const std::vector<platform::GpuAdapter> adapters{{0, 0x10DE, "NVIDIA GeForce RTX 5090"},
                                                     {1, 0x1002, "AMD Radeon(TM) Graphics"}};
    EXPECT_EQ(gpu_refusal("radeon", adapters), std::nullopt);
    EXPECT_EQ(gpu_refusal("auto", adapters), std::nullopt);
    EXPECT_EQ(gpu_refusal(std::nullopt, adapters), std::nullopt);
    EXPECT_EQ(gpu_refusal("titan", {}), std::nullopt);
    EXPECT_EQ(gpu_refusal("titan", adapters),
              "--gpu titan: no GPU here has that name. The GPUs here: NVIDIA GeForce RTX 5090, AMD Radeon(TM) "
              "Graphics; or auto.");
    const std::vector<platform::GpuAdapter> radeons{{0, 0x1002, "AMD Radeon RX 7900 XTX"},
                                                    {1, 0x1002, "AMD Radeon(TM) Graphics"}};
    EXPECT_EQ(gpu_refusal("radeon", radeons),
              "--gpu radeon: more than one GPU here has that in its name: AMD Radeon RX 7900 XTX, AMD Radeon(TM) "
              "Graphics. Give more of the name.");
    EXPECT_EQ(gpu_refusal("radeon(tm)", radeons), std::nullopt);
    // Chosen by the settings or VML_GPU, one not here is said, not refused.
    EXPECT_EQ(chosen_gpu_problem("titan", true, adapters),
              "The GPU the settings choose, titan: no GPU here has that name. The GPUs here: NVIDIA GeForce RTX 5090, "
              "AMD Radeon(TM) Graphics; or auto. No GPU is used for the GPU metrics: choose one with --gpu.");
    EXPECT_NE(chosen_gpu_problem("radeon", false, radeons), std::nullopt);
    EXPECT_EQ(chosen_gpu_problem("AMD Radeon(TM) Graphics", true, adapters), std::nullopt);
    EXPECT_EQ(chosen_gpu_problem(std::nullopt, true, adapters), std::nullopt);
}

TEST(CommandLine, SettingsCommandsLeaveTheProfileIntactOnCollisionOrConflict) {
    const test::Folder temporary;
    const auto original = app_data_folder();
    {
        const auto home = temporary.path();
        const test::ScopedVariable profile_folder("VML_HOME", path_text(home));
        EXPECT_EQ(Settings::file(), home / "settings.json");
        EXPECT_EQ(default_cache_dir(), home / "results_cache");
        ProfileArguments profile;
        std::vector<InputFile> inputs;
        add_settings_input(inputs, profile);
        EXPECT_TRUE(inputs.empty());  // none there, none read
        ASSERT_FALSE(Settings::defaults().save_to(home / "settings.json"));
        const std::string named = path_text(home / "settings.json");
        add_settings_input(inputs, profile);
        EXPECT_EQ(output_files_refusal({{"FILE", named}}, inputs), "FILE names the profile's settings.json: " + named);
        profile.no_settings = true;
        inputs.clear();
        add_settings_input(inputs, profile);
        EXPECT_TRUE(inputs.empty());

        const auto exported = parse_arguments({"settings", "export", named}).settings;
        const auto before = read_whole_file(home / "settings.json");
        EXPECT_EQ(settings_command(exported, choose_settings(exported.profile)), exit_usage);
        EXPECT_EQ(read_whole_file(home / "settings.json"), before);

        // An unresolved conflict must leave even unrelated new profiles out.
        const auto incoming = temporary.write("profiles.json", R"({"format":"segment-profiles-1","profiles":[
            {"name":"Film","min_frames":3},{"name":"Default","min_frames":7}]})");
        const auto request = parse_arguments({"settings", "import", path_text(incoming)}).settings;
        const auto why = rejection<UsageError>([&] { settings_command(request, choose_settings(request.profile)); });
        EXPECT_NE(why.find("Default"), std::string::npos) << why;
        EXPECT_NE(why.find("--on-conflict"), std::string::npos) << why;
        EXPECT_EQ(read_whole_file(home / "settings.json"), before);
    }
    EXPECT_EQ(app_data_folder(), original);
}

TEST(CommandLine, SettingsAndSavedScoresUseTheSelectedProfile) {
    const test::Folder temporary;
    Settings mine = Settings::defaults();
    mine.weak_segment_min_frames = 7;
    mine.set_default_compute("cvvdp", false);
    mine.cache_dir = path_text(temporary / "theirs");
    ASSERT_FALSE(mine.save_to(temporary / "mine.json"));
    const auto file = path_text(temporary / "mine.json");
    const auto parsed = compare_args({"--settings", file, "--no-save"});
    const ChosenSettings chosen = choose_settings(parsed.profile);
    EXPECT_EQ(chosen.settings.weak_segment_min_frames, 7);
    EXPECT_FALSE(chosen.settings.computes_by_default("cvvdp"));
    const auto saved = saved_scores_use(parsed.profile, chosen.settings);
    const Json json = profile_json(chosen, saved, options_from_settings(parsed, false));
    EXPECT_EQ(json.at("settings"), "file");
    EXPECT_EQ(json.at("settings_file"), file);
    EXPECT_EQ(json.at("saved_scores"),
              (Json{{"folder", path_text(temporary / "theirs")}, {"read", true}, {"save", false}}));
    const auto taken = json.at("options_from_settings").get<Words>();
    EXPECT_EQ(std::ranges::count(taken, "--metrics"), 1);
    EXPECT_EQ(std::ranges::count(taken, "--cache-dir"), 1);
    EXPECT_EQ(std::ranges::count(taken, "--gpu"), 0);

    const auto defaults = compare_args({"--no-settings", "--no-cache"});
    const auto none = choose_settings(defaults.profile);
    EXPECT_TRUE(none.settings.computes_by_default("cvvdp"));
    const auto unused = saved_scores_use(defaults.profile, none.settings);
    const Json no_cache = profile_json(none, unused, {});
    EXPECT_EQ(no_cache.at("settings"), "defaults");
    EXPECT_TRUE(no_cache.at("settings_file").is_null());
    EXPECT_EQ(no_cache.at("saved_scores"), (Json{{"folder", nullptr}, {"read", false}, {"save", false}}));

    test::write_verified_fixture(temporary / "broken.json", "{\"weak_segment_min_frames\": ");
    ASSERT_FALSE(std::filesystem::exists(temporary / "missing.json"));
    for (const char* name : {"missing.json", "broken.json"}) {
        ProfileArguments missing;
        missing.settings_file = path_text(temporary / name);
        const auto failure = rejection<SettingsUnreadable>([&] { choose_settings(missing); });
        EXPECT_NE(failure.find(name), std::string::npos) << failure;
        const auto reason = std::string_view(name) == "broken.json" ? "JSON" : "no such file";
        EXPECT_NE(failure.find(reason), std::string::npos) << failure;
    }
    EXPECT_FALSE(std::filesystem::exists(temporary / "broken.json.unreadable"));

    // diff and saved must look up IDs in the same override folder.
    for (Words command : {Words{"saved", "list"}, Words{"diff", "abc123", "def456"}}) {
        SCOPED_TRACE(command.front());
        command.insert(command.end(), {"--settings", file, "--cache-dir", "x"});
        const auto profile = parse_arguments(command).saved.profile;
        EXPECT_EQ(profile.settings_file, file);
        EXPECT_EQ(saved_scores_use(profile, chosen.settings).folder, std::filesystem::absolute("x"));
    }
    EXPECT_TRUE(parse_arguments({"diff", "abc123", "def456", "--no-settings"}).saved.profile.no_settings);
}

TEST(CommandLine, SavedDeleteChecksAllPrefixesBeforeDeleting) {
    const test::SavedScores scores;
    const test::ScopedVariable profile_folder("VML_HOME", path_text(scores.folder.path()));
    const Path first = scores.save("clip.mkv");
    const auto unique = path_text(first.filename()).substr(0, 12);
    // Two other saves share a 12-digit prefix, distinct from the first.
    const std::string ambiguous(12, unique.starts_with('a') ? 'b' : 'a');
    std::vector<Path> directories{first};
    for (char suffix : {'1', '2'}) {
        directories.push_back(first.parent_path() / (ambiguous + std::string(52, suffix)));
        std::filesystem::copy(first, directories.back());
    }
    test::remove_index(scores.cache);
    std::ranges::sort(directories);
    const auto listed = [&] {
        std::vector<Path> folders;
        for (const auto& row : list_saved_comparisons(scores.cache)) folders.push_back(row.folder);
        std::ranges::sort(folders);
        return folders;
    };
    ASSERT_EQ(listed(), directories);
    const auto request = parse_arguments({"saved", "delete", unique, ambiguous,
                                          "--cache-dir", path_text(scores.cache), "--no-settings"}).saved;
    EXPECT_EQ(rejection<UsageError>([&] { saved(request, Settings{}); }),
              ambiguous + ": more than one saved comparison's ID begins with it; give more of it");
    for (const auto& directory : directories) {
        EXPECT_TRUE(std::filesystem::is_regular_file(directory / "context.json")) << directory;
    }
    EXPECT_EQ(listed(), directories);
}

TEST(CommandLine, GivesTheDifferenceOfTwoVideos) {
    EXPECT_EQ(difference_refusal(3), "argument --difference: needs exactly two test videos, got 3");
    EXPECT_TRUE(difference_refusal(1));
    EXPECT_FALSE(difference_refusal(2));
    // Two files, but a file compared twice or a resolution test makes more videos: refused before the run,
    // naming what made them (it said "a video has no result" after scoring them all).
    CompareArguments arguments;
    EXPECT_FALSE(difference_videos_refusal(2, arguments));
    arguments.scale_to = "both";
    EXPECT_FALSE(difference_videos_refusal(2, arguments));  // two files the reference's size: each once
    EXPECT_EQ(difference_videos_refusal(4, arguments),
              "argument --difference: needs exactly two videos, and with --scale-to both the two test videos make 4 "
              "(leave it out to subtract them)");
    arguments.resolution_tests = {{160, "bicubic"}};
    EXPECT_NE(difference_videos_refusal(3, arguments)->find("--scale-to both and --resolution-test"), std::string::npos);

    const test::Folder files;
    ComparisonCase run;
    run.args.difference = true;
    run.args.csv = path_text(files.path());
    auto& videos = run.reset_plan().videos;
    videos.push_back(scored_video(true));
    videos.emplace_back();
    videos[1].metrics = videos[0].metrics;
    videos[1].result.emplace().compared_frame_count = 3;
    videos[1].path = "b.mkv";  // no PSNR; VMAF from frame 1 on
    videos[1].result->metric_results.add(FrameMetricResult{"vmaf", {1, 2, 3}, {0.5, 1.0, 1.5}, {75, 72, 60}, {}});
    videos[1].result->metric_results.add(SequenceMetricResult{"cvvdp", 8.0, {}, {0, 2}, {0.0, 1.0}, {7.5f, 9.5f}});
    const std::vector<Summaries> summaries = summarize(videos);
    const std::optional<nlohmann::ordered_json> difference = difference_metrics(videos, summaries);
    ASSERT_TRUE(difference);
    EXPECT_EQ(difference->dump(),
              R"({"vmaf":{"score":11.0,"mean":1.5,"minimum":-2.0,"maximum":5.0,"paired":2},)"
              R"("cvvdp":{"score":0.5,"mean":0.0,"minimum":-0.5,"maximum":0.5,"paired":2}})");
    const auto table = results_table(run.group.source, videos, summaries, false, difference);
    const auto section = table.substr(table.find("Difference"));
    EXPECT_EQ(section,
              "Difference: a.mkv minus b.mkv, per frame (CVVDP per second)\n"
              "  Metric        Score    Mean     Min     Max  Paired\n"
              "  VMAF v0.6.1  +11.00   +1.50   -2.00   +5.00       2\n"
              "  CVVDP        +0.500  +0.000  -0.500  +0.500       2\n"
              "  note: scored for one video only: PSNR (a.mkv)");
    const auto document = run.write(files);
    EXPECT_EQ(document.at("difference").at("first"), "a.mkv");
    EXPECT_EQ(document.at("difference").at("second"), "b.mkv");
    EXPECT_EQ(document.at("difference").at("metrics"), Json(*difference));
    const auto csv = read_whole_file(files / "a_minus_b.csv");
    for (const auto* row : {"0,0.000000,,", "1,0.500000,5.0,", "2,1.000000,-2.0,"}) {
        EXPECT_NE(csv.find(row), std::string::npos) << csv;
    }
    videos[1].result.reset();
    EXPECT_FALSE(difference_metrics(videos, summarize(videos)));
}

TEST(CommandLine, QualityGatesCheckEachVideo) {
    const auto parsed = compare_args({"--require", "vmaf>=85, vmaf.min>65", "--require", "cvvdp.min>=8",
                                      "--segments", "vmaf<75", "--fail-on-segments"});

    const test::Folder files;
    ComparisonCase run(parsed);
    auto& videos = run.reset_plan().videos;
    videos.push_back(scored_video(false));
    TestVideo& failed = videos.emplace_back();
    failed.path = "b.mkv";
    failed.metrics = {"vmaf"};
    failed.failures = {{"vmaf", "Vulkan ran out of memory."}};
    failed.not_applicable = {{"vmaf_hdr", {metric_not_applicable, "HDR VMAF scores PQ (HDR10) video only", ""}}};
    run.args.segments_report = path_text(files / "segments.json");
    const auto entries = run.write(files).at("videos");
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entries.at(0).at("weak_segments").at("segment_count"), 1);
    EXPECT_FALSE(entries[1].contains("weak_segments"));
    const auto& gate = entries[0].at("gate");
    EXPECT_EQ(gate.at("passed"), false);
    EXPECT_EQ(gate.at("checks"), Json::parse(R"([
        {"rule":"vmaf>=85","metric":"vmaf","statistic":"score","value":80,"passed":false},
        {"rule":"vmaf.min>65","metric":"vmaf","statistic":"min","value":70,"passed":true},
        {"rule":"cvvdp.min>=8","metric":"cvvdp","statistic":"min","value":8,"passed":true},
        {"rule":"no weak segments","value":1,"passed":false,
         "conditions_attempted":1,"conditions_evaluated":1,"frames_evaluated":3}
    ])"));
    EXPECT_EQ(entries.at(1).at("gate").at("checks").at(0).at("why"), "Vulkan ran out of memory.");
    EXPECT_EQ(test::read_json(files / "segments.json").at("videos").size(), 1U);

    // A failure counts against the gate. An inapplicable metric does not.
    const auto unscored = gate_checks(gate_video(failed), {}, read_gate_rules("vmaf_hdr>=50,vmaf>=85"), nullptr);
    ASSERT_EQ(unscored.size(), 2U);
    EXPECT_FALSE(unscored[0].passed);
    EXPECT_EQ(unscored[1].passed, false);
    EXPECT_FALSE(gate_passed(unscored));
    EXPECT_TRUE(gate_passed({unscored[0]}));
}

TEST(CommandLine, GatesDistinguishMissingHdrSamplesFromAHealthyVideo) {
    const auto check = [](bool strict, const char* combine) {
        const bool mixed = combine != nullptr;
        SCOPED_TRACE(std::string(strict ? "strict " : "optional ") + (mixed ? combine : "no samples"));
        const bool profile = strict && mixed && std::string_view(combine) == "--segments-any";
        Words options{"-m", profile ? "vmaf" : "vmaf,vmaf_hdr", "--segments",
                      profile ? "saved" : mixed ? "vmaf_hdr<95,vmaf<65" : "vmaf_hdr<95", "--fail-on-segments"};
        if (mixed) {
            options.push_back(combine);
        } else {
            options.insert(options.end(), {"--require", "vmaf_hdr>=95"});
        }
        if (strict) options.push_back("--require-evaluated");
        ComparisonCase run(compare_args(options));
        if (profile) {
            run.settings.weak_segment_conditions = {"vmaf_hdr<95", "vmaf<65"};
            EXPECT_EQ(take_saved_segments(run.args, run.settings, {"vmaf"}), Words{"vmaf_hdr<95"});
        }
        auto& videos = run.reset_plan().videos;
        auto& video = videos.emplace_back(scored_video(false));
        if (!profile) video.not_applicable = {{"vmaf_hdr", {metric_not_applicable, "HDR VMAF requires PQ", ""}}};
        const test::Folder files;
        run.args.segments_dir = path_text(files.path());
        run.args.segments_report = path_text(files / "combined.json");
        const auto entry = run.write(files).at("videos").at(0);
        EXPECT_EQ(run.outcome.exit_code(), strict ? exit_gate_failed : exit_ok);
        EXPECT_EQ(entry.at("gate").at("passed"), !strict);
        EXPECT_EQ(entry.at("gate").at("evaluation"), mixed ? "partial" : "none");
        const auto& checks = entry.at("gate").at("checks");
        ASSERT_EQ(checks.size(), mixed ? 1U : 2U);
        const auto& segments = checks.back();
        EXPECT_EQ(segments.at("value"), mixed ? Json(0) : Json(nullptr));
        EXPECT_EQ(segments.at("passed"), strict ? Json(false) : mixed ? Json(true) : Json(nullptr));
        EXPECT_NE(segments.at("why").get<std::string>().find("vmaf_hdr<95"), std::string::npos);
        if (!mixed) {
            EXPECT_EQ(checks.front().at("passed"), strict ? Json(false) : Json(nullptr));
            EXPECT_EQ(checks.front().at("why"), "HDR VMAF requires PQ");
        }
        const auto text = gate_text(videos);
        EXPECT_NE(text.find(strict ? "quality gate FAILED" : mixed ? "passed with skipped checks"
                                                                   : "quality gate not evaluated"), std::string::npos);
        ASSERT_EQ(video.segment_files.size(), 2U);
        const auto standalone = test::read_json(video.segment_files.front());
        const auto combined = test::read_json(files / "combined.json").at("videos").at(0);
        for (const auto* report : {&segments, &entry.at("weak_segments"), &standalone, &combined}) {
            EXPECT_EQ(report->at("conditions_attempted"), mixed ? 2 : 1);
            EXPECT_EQ(report->at("conditions_evaluated"), mixed ? 1 : 0);
            EXPECT_EQ(report->at("frames_evaluated"), mixed ? 3 : 0);
            EXPECT_EQ(report->at("left_out"), Json::array({"vmaf_hdr<95"}));
        }
    };
    for (bool strict : {false, true}) {
        check(strict, nullptr);
        check(strict, "--segments-all");
        check(strict, "--segments-any");
    }
}

TEST(CommandLine, CvvdpGatesCheckEachDisplayAndOtherRulesRunOnce) {
    const test::Folder files;
    ComparisonCase run(compare_args({"--require", "vmaf>=75,cvvdp>=8,cvvdp.min>=7",
                                     "--segments", "vmaf<65", "--fail-on-segments"}));
    auto& videos = run.reset_plan().videos;
    TestVideo& video = videos.emplace_back(scored_video(false));
    video.display = "standard_4k";
    TestVideo& other = video.other_displays.emplace_back();
    other.path = video.path;
    other.metrics = {"cvvdp"};
    other.display = "standard_hdr_pq";
    other.for_display_only = true;
    other.from_cache = true;
    other.result.emplace().metric_results.add(
        SequenceMetricResult{"cvvdp", 7.5, {}, {0, 2}, {0.0, 1.0}, {6.0F, 9.0F}});

    const auto gate = run.write(files).at("videos").at(0).at("gate");
    EXPECT_EQ(run.outcome.exit_code(), exit_gate_failed);
    EXPECT_EQ(gate.at("passed"), false);
    EXPECT_EQ(gate.at("checks"), Json::parse(R"([
        {"rule":"vmaf>=75","metric":"vmaf","statistic":"score","value":80,"passed":true},
        {"rule":"cvvdp>=8","metric":"cvvdp","statistic":"score","display":"standard_4k","value":8.5,"passed":true},
        {"rule":"cvvdp.min>=7","metric":"cvvdp","statistic":"min","display":"standard_4k","value":8,"passed":true},
        {"rule":"no weak segments","value":0,"passed":true,
         "conditions_attempted":1,"conditions_evaluated":1,"frames_evaluated":3},
        {"rule":"cvvdp>=8","metric":"cvvdp","statistic":"score","display":"standard_hdr_pq","value":7.5,"passed":false},
        {"rule":"cvvdp.min>=7","metric":"cvvdp","statistic":"min","display":"standard_hdr_pq","value":6,"passed":false}
    ])"));
    EXPECT_NE(gate_text(videos).find("cvvdp>=8 (standard_hdr_pq)"), std::string::npos);
}

TEST(CommandLine, BitrateReportsInputsAndDifferencesFromEachStreamsStart) {
    const Arguments parsed =
        parse_arguments({"bitrate", "a.mkv", "b*.266", "--fps", "24000/1001", "--csv", "out", "--no-adjust-start"});
    ASSERT_EQ(parsed.command, Command::bitrate);
    EXPECT_EQ(parsed.bitrate.videos, (Words{"a.mkv", "b*.266"}));
    ASSERT_TRUE(parsed.bitrate.fps);
    EXPECT_DOUBLE_EQ(*parsed.bitrate.fps, 24000.0 / 1001);
    EXPECT_EQ(parsed.bitrate.csv, "out");
    EXPECT_TRUE(parsed.bitrate.no_adjust_start);
    EXPECT_FALSE(parsed.bitrate.json_path || parsed.bitrate.quiet);

    auto data = bitrate_data("clip.mkv", {3.0, 3.5, 4.0, 4.5}, {0.5, 0.5, 0.5, 0.5},
                             {1000, 500, 2000, 500}, {true, false, false, true});
    BitrateVideo read{"clip.mkv", VideoInfo{}, std::move(data), {}};
    read.info->codec_name = "hevc";
    const BitrateVideo missing{"gone.mkv", std::nullopt, std::nullopt, "not found"};
    EXPECT_EQ(bitrate_table({read, missing}),
              "  File      Codec    Duration  Frames  Average Mb/s  Minimum Mb/s  Maximum Mb/s\n"
              "  clip.mkv   HEVC  0:00:02.00       4         0.016         0.012         0.020\n");
    const auto json = bitrate_json({read, missing});
    EXPECT_EQ(json.at("format"), "bitrate-1");
    ASSERT_EQ(json.at("videos").size(), 2U);
    EXPECT_EQ(json.at("videos").at(0).at("bytes"), 4000);
    EXPECT_EQ(json.at("videos").at(0).at("average_kbps"), 16.0);
    EXPECT_EQ(json.at("videos").at(1).at("error"), "not found");

    const test::Folder folder;
    const Path out = folder / "out";
    std::filesystem::create_directories(out);
    const auto check_files = [&](const std::vector<Path>& written, const std::string& stem,
                                 const char* frames, const char* seconds, const char* gops) {
        SCOPED_TRACE(stem);
        ASSERT_EQ(written, (std::vector<Path>{out / (stem + "_bitrate_frames.csv"),
                                              out / (stem + "_bitrate_seconds.csv"),
                                              out / (stem + "_bitrate_gops.csv")}));
        EXPECT_EQ(read_whole_file(written[0]), frames);
        EXPECT_EQ(read_whole_file(written[1]), seconds);
        EXPECT_EQ(read_whole_file(written[2]), gops);
    };
    // Two independent runs. Check both after the second write to detect overwrites.
    std::set<Path> reserved;
    const auto adjusted = write_bitrate_csvs(read, out, true, reserved);
    reserved.clear();
    const auto original = write_bitrate_csvs(read, out, !parsed.bitrate.no_adjust_start, reserved);
    check_files(adjusted, "clip",
                "frame,time_s,size_bytes,keyframe\r\n0,0.000000,1000,1\r\n1,0.500000,500,0\r\n"
                "2,1.000000,2000,0\r\n3,1.500000,500,1\r\n",
                "start_s,end_s,kbps\r\n0.000000,1.000000,12.0\r\n1.000000,2.000000,20.0\r\n",
                "start_s,end_s,frames,bytes,kbps\r\n0.000000,1.500000,3,3500,18.7\r\n1.500000,2.000000,1,500,8.0\r\n");
    check_files(original, "clip_2",
                "frame,time_s,size_bytes,keyframe\r\n0,3.000000,1000,1\r\n1,3.500000,500,0\r\n"
                "2,4.000000,2000,0\r\n3,4.500000,500,1\r\n",
                "start_s,end_s,kbps\r\n3.000000,4.000000,12.0\r\n4.000000,5.000000,20.0\r\n",
                "start_s,end_s,frames,bytes,kbps\r\n3.000000,4.500000,3,3500,18.7\r\n4.500000,5.000000,1,500,8.0\r\n");

    EXPECT_TRUE(parse_arguments({"bitrate", "clip.mkv", "b.mkv", "--difference"}).bitrate.difference);
    // Clip averages 16 kb/s, b starts 10 s into its file and averages 8 kb/s.
    BitrateVideo b{"b.mkv", VideoInfo{}, bitrate_data("b.mkv", {10.0, 10.5}, {0.5, 0.5}, {500, 500}, {true, false}),
                   {}};
    b.info->codec_name = "hevc";
    const auto difference = bitrate_difference({read, b});
    ASSERT_TRUE(difference && difference->seconds);
    const std::string table = bitrate_table({read, b}, difference);
    EXPECT_NE(table.find("Difference: clip.mkv minus b.mkv, per second from each stream's start"), std::string::npos);
    EXPECT_NE(table.find("Average Mb/s  Average %  Mean Mb/s  Min Mb/s  Max Mb/s  Seconds"), std::string::npos);
    EXPECT_NE(table.find("\n  +0.008          +100.00     +0.004    +0.004    +0.004        1\n"), std::string::npos)
        << table;
    const auto delta = bitrate_json({read, b}, difference).at("difference");
    EXPECT_EQ(delta.at("first"), "clip.mkv");
    EXPECT_EQ(delta.at("second"), "b.mkv");
    EXPECT_EQ(delta.at("average_kbps"), 8.0);
    EXPECT_EQ(delta.at("average_percent"), 100.0);
    EXPECT_EQ(delta.at("seconds").at("maximum_kbps"), 4.0);
    EXPECT_EQ(delta.at("seconds").at("paired"), 1);
    EXPECT_FALSE(bitrate_difference({read, missing}));
    EXPECT_FALSE(bitrate_difference({read}));

    reserved.clear();
    check_files(write_difference_csvs(read, b, out, true, reserved), "clip_minus_b",
                "frame,time_s,size_bytes\r\n0,0.000000,500\r\n1,0.500000,0\r\n2,1.000000,\r\n3,1.500000,\r\n",
                "start_s,end_s,kbps\r\n0.000000,1.000000,4.0\r\n1.000000,2.000000,\r\n",
                "start_s,end_s,kbps\r\n0.000000,1.000000,10.7\r\n1.000000,1.500000,\r\n1.500000,2.000000,\r\n");
}

// s1 halves the bitrate, s2 is unchanged with one missing score, s3 has no match.
TEST(CommandLine, CalculatesBdRatesFromTwoCsvFiles) {
    const Arguments parsed =
        parse_arguments({"bdrate", "--anchor", "a.csv", "--test", "b.csv", "--group-by", "Class"});
    ASSERT_EQ(parsed.command, Command::bdrate);
    BdrateArguments arguments = parsed.bdrate;

    const RateTable anchor = read_rate_table("\xEF\xBB\xBFSequence,Class,KBPS,vmaf,psnr\r\n"
                                             "s1,\"A, B\",1000,30,30\r\ns1,\"A, B\",2000,33,33\r\n"
                                             "s1,\"A, B\",4000,36,36\r\ns1,\"A, B\",8000,39,39\r\n"
                                             "s2,C,1000,30,30\r\ns2,C,2000,33,33\r\ns2,C,4000,36,36\r\n"
                                             "s2,C,8000,39,39\r\ns3,C,1000,30,30\r\ns3,C,2000,33,33\r\n",
                                             "a.csv");
    const RateTable test = read_rate_table("sequence,kbps,vmaf,psnr\n"
                                           "s1,500,30,30\ns1,1000,33,33\ns1,2000,36,36\ns1,4000,39,39\n"
                                           "s2,1000,30,30\ns2,2000,33,\ns2,4000,36,36\ns2,8000,39,39\n",
                                           "b.csv");
    EXPECT_EQ(anchor.metric_keys, (Words{"vmaf", "psnr"}));
    EXPECT_EQ(anchor.encodes[0].text.at("class"), "A, B");

    const BdRateReport report = bd_rate_report(anchor, test, bd_rate_options(arguments));
    EXPECT_EQ(std::ranges::count(report.warnings, "s3: only in the anchor, left out"), 1);
    EXPECT_EQ(std::ranges::count(report.warnings, "s2: psnr: not scored at every encode, n/a"), 1);
    const std::string table = bd_rate_table(report, "a.csv", "b.csv");
    for (const char* line : {"BD-rate of b.csv against a.csv, 2 sequences (- is less bitrate for the same score)\n",
                             "\n| | VMAF v0.6.1 | PSNR |\n|---|---|---|\n", "\n| mean | -25.0% | -50.0% |\n",
                             "\n| A, B mean | -50.0% | -50.0% |\n", "\n| C median | +0.0% | n/a |\n",
                             "\n| s2 | +0.0% | n/a |\n"}) {
        EXPECT_NE(table.find(line), std::string::npos) << line << table;
    }
    const std::string csv = bd_rate_csv(report);
    EXPECT_TRUE(csv.starts_with("\xEF\xBB\xBFrow,class,anchor_encodes,test_encodes,vmaf,psnr\r\nmean,,,,")) << csv;
    EXPECT_NE(csv.find("\r\ns2,C,4,4,0.0,\r\n"), std::string::npos) << csv;
    const auto json = bd_rate_json(report, "x/a.csv", "x/b.csv", "a.csv", "b.csv");
    EXPECT_EQ(json.at("format"), "bdrate-1");
    EXPECT_EQ(json.at("anchor"), "x/a.csv");
    EXPECT_EQ(json.at("test_name"), "b.csv");
    EXPECT_NEAR(json.at("mean").at("bd_rate").at("vmaf").get<double>(), -25, 1e-9);
    EXPECT_FALSE(json.at("mean").contains("W"));
    EXPECT_NEAR(json.at("sequences").at(0).at("bd_rate").at("vmaf").get<double>(), -50, 1e-9);
    EXPECT_TRUE(json.at("sequences").at(1).at("bd_rate").at("psnr").is_null());
    EXPECT_EQ(json.at("sequences").at(1).at("why").at("psnr"), "not scored at every encode");
    EXPECT_EQ(json.at("groups").at(0).at("group"), "A, B");

    arguments.group_by = "vmaf";  // a score column, not a group
    const auto bad_group = rejection<std::runtime_error>(
        [&] { bd_rate_report(anchor, test, bd_rate_options(arguments)); });
    EXPECT_NE(bad_group.find("--group-by"), std::string::npos) << bad_group;
    EXPECT_NE(bad_group.find("vmaf"), std::string::npos) << bad_group;
    EXPECT_EQ(rejection<std::runtime_error>([] { read_rate_table("sequence,kbps\r\ns1,fast\r\n", "a.csv"); }),
              "a.csv: line 2: kbps is not a number: 'fast'");
    const auto no_rate = rejection<std::runtime_error>(
        [] { read_rate_table("sequence,vmaf\ns1,30\n", "a.csv"); });
    EXPECT_NE(no_rate.find("kbps"), std::string::npos) << no_rate;

    // As a spreadsheet saves it: two unnamed empty columns, a row of empty
    // fields after the data
    const RateTable saved = read_rate_table("sequence,kbps,vmaf,,\r\ns9,1000,30,,\r\n,,,,\r\n", "a.csv");
    EXPECT_EQ(saved.columns, (Words{"sequence", "kbps", "vmaf"}));
    EXPECT_EQ(saved.encodes.size(), 1u);
    // No sequence in both: no sequences, and the warnings name them
    const BdRateReport apart = bd_rate_report(saved, test, BdRateOptions{});
    EXPECT_TRUE(apart.sequences.empty());
    EXPECT_EQ(std::ranges::count(apart.warnings, "s9: only in the anchor, left out"), 1);
    EXPECT_EQ(std::ranges::count(apart.warnings, "s2: only in the test, left out"), 1);
}

TEST(CommandLine, DeadlinesCancellationAndExitCodePrecedence) {
    const auto parsed = compare_args({"--timeout", "1:00", "--video-timeout", "10", "--progress", "jsonl",
                                      "--cancel-on-stdin-eof"});
    EXPECT_EQ(parsed.timeout, 60);
    EXPECT_EQ(parsed.video_timeout, 10);
    EXPECT_EQ(parsed.progress, "jsonl");
    EXPECT_TRUE(parsed.cancel_on_stdin_eof);

    Deadlines deadlines(100.0, static_cast<double>(parsed.timeout.value()),
                        static_cast<double>(parsed.video_timeout.value()));
    deadlines.started(0, 105.0);
    deadlines.started(1, 110.0);
    EXPECT_TRUE(deadlines.due(114.9).jobs.empty());
    EXPECT_EQ(deadlines.due(115.0).jobs, std::vector<std::size_t>{0});
    EXPECT_TRUE(deadlines.due(116.0).jobs.empty());  // said once
    deadlines.ended(1);
    EXPECT_TRUE(deadlines.due(130.0).jobs.empty());  // ended before its time
    EXPECT_FALSE(deadlines.due(159.9).run);
    EXPECT_TRUE(deadlines.due(160.0).run);
    EXPECT_FALSE(deadlines.due(161.0).run);
    Deadlines none(0.0, std::nullopt, std::nullopt);
    none.started(0, 0.0);
    const Deadlines::Due never = none.due(1e9);
    EXPECT_FALSE(never.run);
    EXPECT_TRUE(never.jobs.empty());

    EXPECT_EQ(on_run_timeout(RunStage::outside, false), TimeoutAction::end_command);
    EXPECT_EQ(on_run_timeout(RunStage::running, false), TimeoutAction::cancel_run);
    EXPECT_EQ(on_run_timeout(RunStage::running, true), TimeoutAction::nothing);
    EXPECT_EQ(on_run_timeout(RunStage::results_given, false), TimeoutAction::nothing);
    // The bitrate read after the run for the reports: only the reading stops.
    EXPECT_EQ(on_run_timeout(RunStage::reading_bitrate, false), TimeoutAction::stop_reading);
    EXPECT_EQ(on_run_timeout(RunStage::reading_bitrate, true), TimeoutAction::nothing);

    // Report a timeout only for unfinished work, preserving the scores already calculated.
    TestVideo stopped, unaffected;
    std::vector<TestVideo> scored{scored_video(false)};
    TestVideo& partial = scored.front();
    partial.metrics.push_back("psnr");
    partial.facts.emplace().metrics = {{"vmaf", {metric_calculated, ""}}, {"psnr", {metric_cancelled, ""}}};
    say_timed_out_videos({&stopped, &unaffected, &partial}, {true, false, true}, parsed.video_timeout.value());
    EXPECT_EQ(stopped.error_code, codes::timed_out);
    EXPECT_TRUE(unaffected.error.empty());
    const auto entry = results_document(VideoInfo{}, scored, summarize(scored), false).at("videos").at(0);
    EXPECT_EQ(entry.at("metrics").at("vmaf").at("score"), 80.0);
    EXPECT_EQ(entry.at("failed_metric_codes"), (nlohmann::ordered_json{{"psnr", codes::timed_out}}));
    EXPECT_EQ(entry.at("metric_status").at("psnr").at("status"), metric_failed);
    EXPECT_EQ(entry.at("metric_status").at("psnr").at("code"), codes::timed_out);

    // Accumulate failures in increasing priority, distinguishing a write failure from a failed score.
    CompareOutcome run;
    const auto change = [&](bool& flag, bool value, int expected) {
        flag = value;
        EXPECT_EQ(run.exit_code(), expected);
    };
    EXPECT_EQ(run.exit_code(), exit_ok);
    change(run.gate_failed, true, exit_gate_failed);
    change(run.written, false, exit_failed);
    change(run.written, true, exit_gate_failed);
    change(run.every_ok, false, exit_failed);
    change(run.input_unread, true, exit_input);
    change(run.video_timed_out, true, exit_timeout);
    change(run.cancelled, true, exit_cancelled);
    change(run.run_timed_out, true, exit_timeout);
    EXPECT_TRUE(run.timed_out());
}

TEST(CommandLine, ErrorsNotesAndWhysComeWithCodes) {
    // CVVDP is excluded by subsampling before GPU discovery, including the second display.
    ComparisonCase run;
    run.args.subsample = 2;
    run.args.cvvdp_displays = {"6-inch phone", "30-inch 4K monitor, office"};
    run.displays = cvvdp_displays(run.args, run.settings);
    run.group.source.film_grain = 0;
    VideoInfo tested = run.group.source;
    tested.path = "Y:/v/a.mkv";
    const auto read = [&] { return CommandRead{tested, {}}; };
    auto& only = run.reset_plan({"cvvdp"});
    only.plan(tested.path, read, "no ffmpeg");
    ASSERT_EQ(only.videos.size(), 1U);
    ASSERT_EQ(only.list.entries.size(), 2U);
    EXPECT_EQ(only.list.entries.back().cvvdp_display_of, tested.path);
    EXPECT_EQ(only.videos[0].error_code, "no_metric");
    EXPECT_EQ(only.videos[0].failure_code("cvvdp"), "needs_every_frame");
    EXPECT_TRUE(only.jobs.empty());

    auto& plan = run.reset_plan({"psnr", "cvvdp"});
    plan.plan("Y:/v/missing.mkv", []() -> CommandRead { throw ProbeError("no such file"); }, "no ffmpeg");
    plan.plan(tested.path, read, "no ffmpeg");
    ASSERT_EQ(plan.jobs.size(), 1U);
    EXPECT_EQ(plan.jobs.front().metric_keys, Words{"psnr"});
    auto& videos = plan.videos;
    ASSERT_EQ(videos.size(), 2U);
    TestVideo& scored = videos[1];
    EXPECT_TRUE(scored.other_displays.empty());
    EXPECT_TRUE(scored.note("colours_guessed", "the reference has no colour tags"));
    EXPECT_FALSE(scored.note("colours_guessed", "the reference has no colour tags"));  // said once
    EXPECT_TRUE(scored.note("gpu_fallback", "VMAF fell back to the CPU"));
    scored.failures.emplace_back("vmaf", "Vulkan ran out of memory.");
    RunFacts facts;
    facts.metrics = {{"psnr", {metric_calculated, ""}},
                     {"vmaf", {metric_failed, "Vulkan ran out of memory."}},
                     {"vmaf_hdr", {metric_not_applicable, "HDR VMAF scores PQ (HDR10) video only", "hdr_vmaf_colours"}},
                     {"cvvdp", {metric_not_run, "no task was planned to calculate it"}}};
    scored.facts = facts;

    const auto document = results_document(run.group.source, videos, summarize(videos), false);
    EXPECT_EQ(document.at("videos").at(0).at("error_code"), "unreadable");
    const auto& entry = document.at("videos").at(1);
    EXPECT_EQ(entry.at("notes").size(), 2u);
    EXPECT_EQ(entry.at("note_codes"), (nlohmann::ordered_json{"colours_guessed", "gpu_fallback"}));
    EXPECT_EQ(entry.at("failed_metric_codes").at("cvvdp"), "needs_every_frame");
    EXPECT_EQ(entry.at("failed_metric_codes").at("vmaf"), "calculation_failed");  // the run's own failure
    const auto& status = entry.at("metric_status");
    EXPECT_FALSE(status.at("psnr").contains("code"));
    EXPECT_EQ(status.at("vmaf").at("code"), "calculation_failed");
    EXPECT_EQ(status.at("vmaf_hdr").at("status"), "not applicable");
    EXPECT_EQ(status.at("vmaf_hdr").at("code"), "hdr_vmaf_colours");
    EXPECT_EQ(status.at("cvvdp").at("code"), "not_planned");
    EXPECT_TRUE(entry.at("variant_of").is_null());
    const auto unread =
        error_document(std::string("Y:/v/reference.mkv"), "The reference could not be read", "reference_unreadable");
    EXPECT_EQ(unread.at("format"), document.at("format"));
    EXPECT_EQ(unread.at("reference").at("path"), "Y:/v/reference.mkv");
    EXPECT_EQ(unread.at("error_code"), "reference_unreadable");
    EXPECT_TRUE(unread.at("videos").empty());
    EXPECT_TRUE(error_document(std::nullopt, "--batch: no such file", "batch_unreadable").at("batch").empty());

    const test::Folder folder;
    const Path temporary = folder / "not there yet";
    const auto missing = path_text(temporary / "missing.csv");
    EXPECT_EQ(bdrate(parse_arguments({"bdrate", "--anchor", missing, "--test", missing, "--json",
                                      path_text(temporary / "bdrate.json"), "-q"}).bdrate), exit_input);
    const Json written = test::read_json(temporary / "bdrate.json");
    EXPECT_EQ(written.at("format"), "bdrate-1");
    EXPECT_EQ(written.at("error_code"), "rates_unreadable");
}

TEST(CommandLine, AnOutputCannotReplaceAnInput) {
    const test::Folder folder;
    std::filesystem::create_directories(folder / "sub");
    folder.write("a.mkv", "video");
    const std::string other_spelling = path_text(folder / "sub" / ".." / "a.mkv");
    std::filesystem::create_hard_link(folder / "a.mkv", folder / "linked.json");
    // The later of two outputs must not replace the earlier one.
    const std::string file = path_text(folder / "r.json");
    const std::string file_again = path_text(folder / "sub" / ".." / "r.json");
    EXPECT_EQ(output_files_refusal({{"--json", file}, {"--segments-report", file_again}}, {}),
              "--json " + file + " and --segments-report " + file_again + " name the same output");
    EXPECT_EQ(output_files_refusal({{"--json", "-"}, {"--scores-csv", "-"}}, {}),
              "--json - and --scores-csv - name the same output");

    // bdrate refuses before it reads, and the file is left as it was.
    folder.write("anchor.csv", "sequence,kbps,vmaf\n");
    const auto rates = parse_arguments({"bdrate", "--anchor", path_text(folder / "anchor.csv"), "--test",
                                        path_text(folder / "test.csv"), "--json",
                                        path_text(folder / "sub" / ".." / "anchor.csv"), "-q"});
    EXPECT_EQ(bdrate(rates.bdrate), exit_usage);
    EXPECT_EQ(read_whole_file(folder / "anchor.csv"), "sequence,kbps,vmaf\n");

    // saved show's video path, diff's runs and the --settings file are inputs too.
    const auto shown = parse_arguments({"saved", "show", path_text(folder / "a.mkv"), "--json", other_spelling}).saved;
    EXPECT_EQ(saved_outputs_refusal(shown), "--json names one of the items: " + other_spelling);
    const auto settings = path_text(folder / "s.json");
    const auto newer = path_text(folder / "b.metrics.json");
    auto compared = parse_arguments({"diff", "0123456789ab", newer, "--settings", settings, "--json", settings}).saved;
    EXPECT_EQ(saved_outputs_refusal(compared), "--json names the --settings file: " + settings);
    compared.output.json_path = "0123456789ab";
    EXPECT_EQ(saved_outputs_refusal(compared), "--json names OLD: 0123456789ab");
    compared.output.json_path = newer;
    EXPECT_EQ(saved_outputs_refusal(compared), "--json names NEW: " + newer);
    compared.output.json_path = path_text(folder / "diff.json");
    EXPECT_FALSE(saved_outputs_refusal(compared));

    // Protect all three input forms during validation and when an earlier settings error needs reporting.
    folder.write("b.csv", "reference,test\nref.mkv,a.mkv\n");
    ComparisonList list{folder / "ref.mkv", std::nullopt, false, {}};
    list.entries.emplace_back().path = folder / "a.mkv";
    list.entries.back().metrics = {"vmaf"};
    auto recipe = comparison_list_json(list);
    recipe["entries"][0]["model"] = "look.json";
    folder.write("l.json", recipe.dump());
    CompareArguments direct, batch, listed;
    direct.reference = path_text(folder / "ref.mkv");
    direct.tests = {path_text(folder / "a.mkv")};
    batch.batch = path_text(folder / "b.csv");
    listed.list = path_text(folder / "l.json");
    for (auto* args : {&direct, &batch, &listed}) {
        SCOPED_TRACE(args->batch.value_or(args->list.value_or("direct")));
        args->profile.settings_file = path_text(folder / "s.json");
        std::vector<BatchGroup> groups;
        const auto comparisons = comparisons_asked(*args, Settings{}, groups);
        args->json_path = "-";
        args->log_file = file;
        EXPECT_FALSE(compare_outputs_refusal(*args, comparisons));
        args->json_path = path_text(folder / "linked.json");
        EXPECT_EQ(compare_outputs_refusal(*args, comparisons), "--json names one of the videos: " + *args->json_path);
        args->json_path = other_spelling;
        write_error_json(*args, "--settings: s.json: it could not be read", "settings_unreadable");
        EXPECT_EQ(read_whole_file(folder / "a.mkv"), "video");
    }
    direct.json_path = path_text(folder / "error.json");
    write_error_json(direct, "--settings: s.json: it could not be read", "settings_unreadable");
    EXPECT_EQ(test::read_json(folder / "error.json").at("error_code"), "settings_unreadable");

    // Protect the list's relative model path in normal validation and in early error reporting.
    const std::string model = R"model({
        "param_dict":{"C":4,"score_clip":[0,100]},
        "model_dict":{"model_type":"LIBSVMNUSVR","feature_names":["VMAF_integer_feature_adm2_score"],
                      "norm_type":"linear_rescale","slopes":[1,1],"intercepts":[0,0],
                      "model":"svm_type nu_svr\nkernel_type rbf\ngamma 0.1\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:0\n"}
    })model";
    const auto model_path = path_text(folder.write("look.json", model));
    std::vector<BatchGroup> groups;
    const auto requested = comparisons_asked(listed, Settings{}, groups);
    listed.log_file.reset();
    listed.json_path = model_path;
    EXPECT_EQ(compare_outputs_refusal(listed, requested), "--json names a comparison list model: " + model_path);
    write_error_json(listed, "cannot read settings", "settings_unreadable");
    EXPECT_EQ(read_whole_file(folder / "look.json"), model);
    listed.json_path.reset();
    listed.log_file = model_path;
    EXPECT_EQ(compare_outputs_refusal(listed, requested), "--log-file names a comparison list model: " + model_path);

    // Unreadable lists hide their inputs. Only recognizable previous reports may be replaced.
    Words said;
    struct PrintedAgain {  // the errors, however the test ends: later tests' went into `said`, gone by then
        ~PrintedAgain() { print_errors_to({}); }
    } const printed_again;
    print_errors_to([&said](const std::string& text) { said.push_back(text); });
    folder.write("bad.csv", "ref.mkv,a.mkv\n");
    folder.write("bad.json", R"({"reference": "ref.mkv", "entries": [{"path": "a.mkv"},]})");
    CompareArguments unreadable_batch;
    unreadable_batch.batch = path_text(folder / "bad.csv");
    CompareArguments unreadable_list;
    unreadable_list.list = path_text(folder / "bad.json");
    for (CompareArguments* unreadable : {&unreadable_batch, &unreadable_list}) {
        SCOPED_TRACE(unreadable->batch.value_or(unreadable->list.value_or("")));
        const char* code = unreadable->list ? "list_unreadable" : "batch_unreadable";
        unreadable->json_path = other_spelling;
        said.clear();
        write_error_json(*unreadable, "it cannot be read", code);
        EXPECT_EQ(read_whole_file(folder / "a.mkv"), "video");
        ASSERT_EQ(said.size(), 1U);
        EXPECT_NE(said[0].find("kept the existing file"), std::string::npos) << said[0];
        folder.write("old.json", "\xEF\xBB\xBF \r\n" + read_whole_file(folder / "error.json"));
        std::filesystem::remove(folder / "new.json");
        for (const auto* name : {"old.json", "new.json"}) {
            unreadable->json_path = path_text(folder / name);
            write_error_json(*unreadable, "it cannot be read", code);
            EXPECT_EQ(test::read_json(folder / name).at("error_code"), code) << name;
        }
    }
    recipe["entries"][0]["subsample"] = 0;
    folder.write("bad.json", recipe.dump());
    unreadable_list.json_path = model_path;
    write_error_json(unreadable_list, "it cannot be read", "list_unreadable");
    EXPECT_EQ(read_whole_file(folder / "look.json"), model);

    const auto complete = test::read_json(folder / "new.json").dump();
    unreadable_list.json_path = path_text(folder / "damaged.json");
    for (const auto& bytes : {std::string(R"({"error_code":"an earlier run's"})"),
                              complete.substr(0, complete.size() - 1), complete + "garbage", complete + '\0' + "tail"}) {
        folder.write("damaged.json", bytes);
        write_error_json(unreadable_list, "another error", "list_unreadable");
        EXPECT_EQ(read_whole_file(folder / "damaged.json"), bytes);
    }
}

TEST(Align, FrameOffsetsTimeHintsAndUncheckedRanges) {
    EXPECT_EQ(parse_arguments({"align", "r.mkv", "t.mkv", "--align-whole-video", "off"}).align.whole_video, false);
    // A lead in frames is exact. A time centers the search.
    const auto frames = compare_args({"--source-lead", "11509"});
    EXPECT_EQ(frames.source_lead, 11509);
    EXPECT_FALSE(frames.source_lead_near);
    const auto time = compare_args({"--source-lead", "8:00"});
    EXPECT_EQ(time.source_lead_near, 480.0);
    EXPECT_FALSE(time.source_lead);
    EXPECT_EQ(compare_args({"--test-lead", "2.5"}).test_lead_near, 2.5);
    EXPECT_EQ(parse_arguments({"align", "r.mkv", "t.mkv", "--source-lead", "8:00"}).align.source_lead_near, 480.0);

    // A dropped frame near the end leaves two equal-length videos compared unchecked.
    Alignment alignment;
    alignment.outcome = Alignment::Outcome::aligned;
    alignment.fps = 24.0;
    alignment.tail_frames = 200;
    PairAlignment found{alignment, false, ComparedRange{0, 800, RangeUnit::frames}, alignment_message(alignment),
                        Leads{}};
    EXPECT_EQ(unchecked_options(found), "--frames 0-799 scores only the part that lines up");
    EXPECT_FALSE(found.common);
    const std::string text = alignment_text(found, std::string("--frames 0-799 scores only the part that lines up"));
    EXPECT_NE(text.find("unchecked: --frames 0-799 scores only the part that lines up."), std::string::npos);
    EXPECT_EQ(text.find("compare --align on compares the reference's frames"), std::string::npos);

    PairAlignment whole{Alignment{}, false, ComparedRange{0, 1000, RangeUnit::frames}, "", Leads{}};
    whole.alignment.outcome = Alignment::Outcome::aligned;
    EXPECT_EQ(unchecked_options(whole), "");
    EXPECT_TRUE(whole.common);
}

TEST(CommandLine, StillsTakesTimesAFolderAndHowToLineUp) {
    const Arguments parsed = parse_arguments({"stills", "ref.mkv", "test.mkv", "--at", "0:12:03,1:04:10", "--at", "5",
                                              "--at-file", "times.txt", "--out", "stills", "--size", "native",
                                              "--align", "off", "--align-whole-video", "off", "--test-lead", "24",
                                              "--no-settings"});
    ASSERT_EQ(parsed.command, Command::stills);
    EXPECT_EQ(parsed.stills.reference, "ref.mkv");
    EXPECT_EQ(parsed.stills.test, "test.mkv");
    EXPECT_EQ(parsed.stills.at, (Words{"0:12:03,1:04:10", "5"}));
    EXPECT_EQ(parsed.stills.at_file, "times.txt");
    EXPECT_EQ(parsed.stills.out, "stills");
    EXPECT_EQ(parsed.stills.size, "native");
    EXPECT_FALSE(parsed.stills.align);
    EXPECT_EQ(parsed.stills.whole_video, false);
    EXPECT_EQ(parse_arguments({"stills", "a", "b", "--at", "1", "--out", "x", "--align", "auto"}).stills.align, true);
    EXPECT_EQ(parsed.stills.test_lead, 24);
    EXPECT_FALSE(parsed.stills.source_lead);
    EXPECT_TRUE(parsed.stills.profile.no_settings);
    const auto help = parse_arguments({"stills", "--help"}).print_and_exit;
    ASSERT_TRUE(help);
    EXPECT_TRUE(help->starts_with("usage: VideoMetricsLab-cli stills"));
}

}  // namespace
}  // namespace vml::cli

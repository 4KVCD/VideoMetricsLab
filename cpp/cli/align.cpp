#include "align.h"

#include <exception>

#include "compare.h"
#include "vml/build_info.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/geometry.h"
#include "vml/number_format.h"
#include "vml/option_values.h"
#include "vml/pair_alignment.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/text_table.h"
#include "vml/time_format.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

constexpr const char* align_format = "align-1";

std::string signed_text(long long value) { return (value > 0 ? "+" : "") + std::to_string(value); }

Json video_json(const std::filesystem::path& path, const VideoInfo& info) {
    return Json{{"path", platform::path_text(path)},
                {"width", info.width},
                {"height", info.height},
                {"fps", info.fps},
                {"length_s", info.length_seconds()},
                {"frames_estimated", info.estimated_frame_count()}};
}

}  // namespace

nlohmann::ordered_json align_document(const VideoInfo& reference, const VideoInfo& test, const std::string& black_bars,
                                      const PairAlignment& found) {
    Json alignment = alignment_json(found.alignment);
    alignment["from_saved"] = found.from_saved;
    return Json{{"app", "VideoMetricsLab"},
                {"version", VML_VERSION},
                {"commit", build_commit()},
                {"format", align_format},
                {"reference", video_json(reference.path, reference)},
                {"test", video_json(test.path, test)},
                {"black_bars", black_bars},
                {"common_range_frames",
                 found.common ? Json::array({found.common->start, found.common->end}) : Json(nullptr)},
                {"lead_frames", found.common ? Json{{"source", found.leads.source}, {"test", found.leads.test}}
                                             : Json(nullptr)},
                {"alignment", alignment}};
}

namespace {

// The options that give compare found.common: "--frames A-B" and the lead.
std::string range_options(const PairAlignment& found) {
    std::string options =
        "--frames " + std::to_string(found.common->start) + "-" + std::to_string(found.common->end - 1);
    if (found.leads.source > 0) {
        options += " --source-lead " + std::to_string(found.leads.source);
    } else if (found.leads.test > 0) {
        options += " --test-lead " + std::to_string(found.leads.test);
    }
    return options;
}

}  // namespace

std::string unchecked_options(PairAlignment& found) {
    if (!found.common) {
        return {};
    }
    const bool part_left_out = found.alignment.head_frames > 0 || found.alignment.tail_frames > 0;
    std::string options;
    if (part_left_out) {
        options = range_options(found) + " scores only the part that lines up";
    } else if (found.leads.source > 0) {
        options = "--source-lead " + std::to_string(found.leads.source) + " scores them at this offset";
    } else if (found.leads.test > 0) {
        options = "--test-lead " + std::to_string(found.leads.test) + " scores them at this offset";
    }
    if (!options.empty()) {
        found.common.reset();
        found.leads = {};
    }
    return options;
}

std::string alignment_text(const PairAlignment& found, const std::optional<std::string>& unchecked) {
    const Alignment& alignment = found.alignment;
    const double fps = alignment.fps;
    std::vector<std::string> lines;
    lines.push_back("Outcome: " + std::string(outcome_word(alignment.outcome)));
    lines.push_back(alignment_message(alignment));
    if (unchecked) {
        // Lengths within durations_match's tolerance: compare (and the window) pair them from their first
        // frames, with no check, whatever this one found.
        std::string said = "Their lengths match within 2 frames, so compare compares them from their first frames, "
                           "unchecked";
        if (!unchecked->empty()) {
            said += ": " + *unchecked;
        }
        lines.push_back(said + ".");
    }
    if (found.common) {
        // What compare --align on would do with the pair, as options a script can give: the frames are the
        // reference's (frame_range.h).
        // The test video's frame beside the range's first: past its lead, and past any opening left out.
        const long long test_first = found.common->start - found.leads.source + found.leads.test;
        std::string applied = "compare --align on compares the reference's frames " +
                              std::to_string(found.common->start) + "-" + std::to_string(found.common->end - 1) +
                              " with the test video's from its frame " + std::to_string(test_first);
        lines.push_back(applied + " (" + range_options(found) + ").");
    }
    lines.emplace_back("");
    std::vector<std::vector<std::string>> rows{
        {"Window", "Test from", "Frames", "Verdict", "Offset", "Score", "Spatial", "Temporal", "Next best", "At"}};
    for (const WindowMatch& match : alignment.windows) {
        rows.push_back({match.place, format_hms(fps > 0 ? static_cast<double>(match.test_first) / fps : 0.0, 3),
                        std::to_string(match.test_end - match.test_first), std::string(verdict_word(match.verdict)),
                        signed_text(match.offset), format_fixed(match.score, 3), format_fixed(match.spatial, 3),
                        format_fixed(match.temporal, 3), format_fixed(match.runner_up, 3),
                        signed_text(match.runner_up_offset)});
    }
    add_table(lines, rows, false);
    if (!alignment.checks.empty()) {
        lines.emplace_back("");
        std::vector<std::vector<std::string>> checks{{"Check", "Offset", "PSNR Y dB", "At -1", "At +1", "Passed"}};
        for (const AlignmentCheck& check : alignment.checks) {
            checks.push_back({check.place, signed_text(check.offset), format_fixed(check.psnr, 2),
                              check.psnr_before ? format_fixed(*check.psnr_before, 2) : "-",
                              check.psnr_after ? format_fixed(*check.psnr_after, 2) : "-",
                              check.by_agreement ? "yes (agreeing)"
                              : check.passed     ? "yes"
                              : check.flat       ? "no (flat)"
                                                 : "no"});
        }
        add_table(lines, checks, false);
    }
    lines.emplace_back("");
    lines.push_back("Frames: reference " + with_thousands(alignment.reference_frames) +
                    (alignment.reference_counted ? " (counted)" : " (estimated)") + ", test " +
                    with_thousands(alignment.test_frames) + (alignment.test_counted ? " (counted)" : " (estimated)"));
    if (alignment.head_frames > 0 || alignment.tail_frames > 0) {
        // A part of the test video left out: its pictures are not the reference's (another opening or ending).
        lines.push_back("Left out of the test: " +
                        (alignment.head_frames > 0 ? "its first " + with_thousands(alignment.head_frames) + " frames" : std::string()) +
                        (alignment.head_frames > 0 && alignment.tail_frames > 0 ? ", " : "") +
                        (alignment.tail_frames > 0 ? "its last " + with_thousands(alignment.tail_frames) + " frames" : std::string()));
    }
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

int align(const AlignArguments& arguments, const ChosenSettings& chosen) {
    // Ctrl+C ends it at once, FFmpeg with it (this process's job): nothing is saved.
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    std::vector<InputFile> inputs{{python_path(arguments.reference), "REFERENCE"}, {python_path(arguments.test), "TEST"}};
    add_settings_input(inputs, arguments.profile);
    if (const std::optional<std::string> wrong = output_names_an_input({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong);
        return exit_usage;
    }
    const Settings& settings = chosen.settings;
    const ToolStatus ffmpeg = check_tool("ffmpeg", settings);
    const ToolStatus ffprobe = check_tool("ffprobe", settings);
    if (!ffmpeg.runnable || !ffprobe.runnable) {
        print_error("FFmpeg cannot be used: put FFmpeg on PATH, or set FFmpeg's folder in the app's Settings tab.");
        return exit_usage;
    }
    const bool json_only = arguments.json_path && *arguments.json_path == "-";
    Progress progress(arguments.quiet || json_only);
    const std::filesystem::path reference_path = absolute_path(python_path(arguments.reference));
    const std::filesystem::path test_path = absolute_path(python_path(arguments.test));
    VideoInfo reference;
    VideoInfo test;
    try {
        reference = probe_video(reference_path, ffprobe.path);
        test = probe_video(test_path, ffprobe.path);
        reference.path = reference_path;
        test.path = test_path;
    } catch (const std::exception& error) {
        print_error(std::string("A video could not be read: ") + error.what());
        return exit_input;
    }
    // As compare refuses such a pair, before any alignment: frames cannot be paired by number.
    if (const std::optional<std::string> problem = pair_problem(reference, test, ComparedRange{});
        problem && !problem->starts_with("Durations do not match")) {
        print_error("Not lined up: " + *problem);
        return exit_failed;
    }
    if (reference.is_raw_stream() || test.is_raw_stream()) {
        print_error("Not lined up: a raw stream's frames cannot be lined up by content yet.");
        return exit_failed;
    }
    PairAlignmentRequest request;
    request.ffmpeg = ffmpeg.path;
    request.ffprobe = ffprobe.path;
    request.reference = reference;
    request.test = test;
    for (const Choice<CropMode>& choice : crop_mode_choices) {
        if (choice.word == arguments.black_bars) {
            request.crops = CropChoice(choice.value);
        }
    }
    request.scale_algorithm = std::string(default_scaler);
    const SavedScoresUse saved = saved_scores_use(arguments.profile, settings);
    request.saved_folder = saved.folder;
    request.read_saved = saved.read;
    request.save = saved.save;
    request.whole_reads = arguments.whole_video ? *arguments.whole_video == "on" : settings.align_whole_video;
    request.gpu_decode = settings.default_gpu_decode;
    const double fps = reference.fps > 0 ? reference.fps : test.fps;
    // A lead of 0 frames is no place: the search near the start, as without one.
    if (arguments.source_lead.value_or(0) > 0 || arguments.source_lead_near) {
        request.center = -(arguments.source_lead ? *arguments.source_lead
                                                 : std::llround(*arguments.source_lead_near * fps));
    } else if (arguments.test_lead.value_or(0) > 0 || arguments.test_lead_near) {
        request.center = arguments.test_lead ? *arguments.test_lead : std::llround(*arguments.test_lead_near * fps);
    }
    progress.message("Reference: " + name_of(reference_path) + ", " + format_hms(reference.length_seconds(), 3) +
                     " at " + format_fixed(reference.fps, 3) + " fps");
    progress.message("Test: " + name_of(test_path) + ", " + format_hms(test.length_seconds(), 3) +
                     (durations_match(reference, test) ? " (the same length)" : " (the lengths differ)"));
    PairAlignment found;
    try {
        found = check_pair_alignment(request, CancelToken(),
                                     [&progress](const std::string& text) { progress.message(text); });
    } catch (const WholeReadNeeded& error) {
        print_error(std::string("Not lined up: ") + error.what() + " (--align-whole-video on reads it).");
        return exit_failed;
    } catch (const std::exception& error) {
        print_error(std::string("The alignment check failed: ") + error.what());
        return exit_failed;
    }
    if (found.searched_whole) {
        progress.message("Found by searching the whole reference.");
    }
    if (found.whole_search_off) {
        progress.message("Not found near the start. It may be a part of the reference from further in: give where it "
                         "starts (--source-lead 8:00, say), or --align-whole-video on to search the whole reference.");
    }
    if (found.from_saved) {
        progress.message("Read from the saved results: checked before.");
    }
    // What compare --align on does with the pair: it checks only a pair whose lengths differ
    // (needs_alignment_check); one within the tolerance is compared from the start whatever was found here.
    std::optional<std::string> unchecked;
    if (!needs_alignment_check(reference, test, ComparedRange{}, false)) {
        unchecked = unchecked_options(found);
    }
    const Json document = align_document(reference, test, arguments.black_bars, found);
    bool ok = true;
    if (json_only) {
        ok = print_results(python_json_dumps(document) + "\n");
    } else {
        ok = print_results(alignment_text(found, unchecked));
        if (arguments.json_path) {
            if (const std::optional<std::string> failure =
                    write_json_file(python_path(*arguments.json_path), document)) {
                print_error("The JSON file could not be written: " + *failure);
                ok = false;
            }
        }
    }
    // 0 where compare --align on compares the pair: lined up from the start or at an offset.
    return found.common && ok ? exit_ok : exit_failed;
}

}  // namespace vml::cli

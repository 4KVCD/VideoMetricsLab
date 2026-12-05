#include "stills_at.h"

#include <exception>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "codes.h"
#include "compare.h"
#include "vml/cancel.h"
#include "vml/content_alignment.h"
#include "vml/ffmpeg_tools.h"
#include "vml/option_values.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/still_pairs.h"
#include "vml/stills.h"
#include "vml/time_format.h"

namespace vml::cli {

namespace {

// The times asked for: each --at's list, then the file's, in order.
std::vector<double> asked_times(const StillsArguments& arguments) {
    std::string text;
    for (const std::string& list : arguments.at) {
        text += list + "\n";
    }
    if (arguments.at_file) {
        std::ifstream file(python_path(*arguments.at_file), std::ios::binary);
        if (!file) {
            throw std::invalid_argument("The file of times could not be read: " + *arguments.at_file);
        }
        std::ostringstream read;
        read << file.rdbuf();
        // As the window's Load from file reads it: a byte order mark dropped, wherever the --at lists put the
        // file's text. UTF-16 (PowerShell 5's `>` writes it) is said, rather than its bytes printed as a time.
        const std::optional<std::string> file_text = times_file_text(read.str());
        if (!file_text) {
            throw std::invalid_argument("The file of times is not UTF-8 text (it is UTF-16): " + *arguments.at_file);
        }
        text += *file_text;
    }
    std::vector<double> times = parse_time_list(text);
    if (times.empty()) {
        throw std::invalid_argument("No times were given.");
    }
    return times;
}

// A time as said back: H:MM:SS.mmm, or plain seconds for one too large for
// it (format_hms's hours would overflow).
std::string time_said(double seconds) {
    if (seconds < 1e9) {
        return format_hms(seconds, 3);
    }
    char text[64];
    std::snprintf(text, sizeof(text), "%g s", seconds);
    return text;
}

}  // namespace

int stills_at(const StillsArguments& arguments, const ChosenSettings& chosen) {
    // Ctrl+C ends it at once, FFmpeg with it (this process's job). A pair whose pictures are being made
    // leaves no file; one being written can leave its reference's file alone, or a temporary file.
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    const Settings& settings = chosen.settings;
    std::vector<double> times;
    try {
        times = asked_times(arguments);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // The folder before the videos are read and lined up (minutes for a film): one that can't be made
    // is said at once.
    const std::filesystem::path folder = absolute_path(python_path(arguments.out));
    std::error_code made;
    std::filesystem::create_directories(folder, made);
    if (made || !std::filesystem::is_directory(folder, made)) {
        print_error("The folder could not be made: " + platform::path_text(folder));
        return exit_failed;
    }
    const ToolStatus ffmpeg = check_tool("ffmpeg", settings);
    const ToolStatus ffprobe = check_tool("ffprobe", settings);
    if (!ffmpeg.runnable || !ffprobe.runnable) {
        print_error("FFmpeg cannot be used: put FFmpeg on PATH, or set FFmpeg's folder in the app's Settings tab.");
        return exit_usage;
    }
    const auto say = [&arguments](const std::string& text) {
        if (!arguments.quiet) {
            platform::write_text(platform::Stream::error, text + "\n");
        }
    };
    UnscoredPairRequest request;
    request.ffmpeg = ffmpeg.path;
    request.ffprobe = ffprobe.path;
    request.reference = absolute_path(python_path(arguments.reference));
    request.test = absolute_path(python_path(arguments.test));
    for (const Choice<CropMode>& choice : crop_mode_choices) {
        if (choice.word == arguments.black_bars) {
            request.crops = choice.value;
        }
    }
    request.align = arguments.align == "on";
    request.whole_reads = arguments.whole_video ? *arguments.whole_video == "on" : settings.align_whole_video;
    request.source_lead = arguments.source_lead;
    request.test_lead = arguments.test_lead;
    const SavedScoresUse saved = saved_scores_use(arguments.profile, settings);
    request.saved_folder = saved.folder;
    request.read_saved = saved.read;
    request.save = saved.save;
    FrameComparison comparison;
    try {
        comparison = unscored_pair(request, say);
    } catch (const PairNotRead& error) {
        print_error(error.what());
        return exit_input;
    } catch (const std::invalid_argument& error) {  // leads that leave no frames to pair
        print_error(error.what());
        return exit_usage;
    } catch (const WholeReadNeeded& error) {  // as the align command says it
        print_error(std::string("Not lined up: ") + error.what() + " (--align-whole-video on reads it).");
        return exit_failed;
    } catch (const std::exception& error) {
        print_error(error.what());
        return exit_failed;
    }
    // Every time first: one that is no pair (past the frames compared, or before the test video's first
    // frame) refuses them all, before any is saved.
    std::vector<StillPair> pairs;
    for (const double seconds : times) {
        const std::optional<StillPair> pair = still_pair_at(comparison, seconds);
        if (!pair) {
            const double end = comparison.fps > 0 ? static_cast<double>(comparison.frame_count) / comparison.fps : 0;
            print_error(pair_time_problem(comparison, seconds) == PairTimeProblem::before_test
                            ? time_said(seconds) + " is before the test video's first frame (at " +
                                  format_hms(test_start_seconds(comparison), 3) + " on the reference's clock)."
                            : time_said(seconds) + " is past the end of the frames compared (" +
                                  format_hms(end, 3) + ").");
            return exit_usage;
        }
        if (std::none_of(pairs.begin(), pairs.end(),
                         [&pair](const StillPair& each) { return each.pair_frame == pair->pair_frame; })) {
            pairs.push_back(*pair);  // a frame given twice: once
        }
    }
    // The black bars, once the times are known to be in the pair (finding them decodes the videos).
    if (request.crops != CropMode::none) {
        say("Looking for black bars...");
        find_black_bars(comparison, ffmpeg.path, request.crops);
    }

    // As the window saves them: HDR mapped to SDR white, display-aware, with no display to follow.
    const PreviewColorSettings colors{PreviewColorMode::display_aware, std::nullopt, std::nullopt};
    const StillSize size = arguments.size == "native" ? StillSize::native : StillSize::compared;
    int index = 0;
    for (const StillPair& pair : pairs) {
        ++index;
        try {
            for (const std::filesystem::path& file :
                 write_still_pair(ffmpeg.path, comparison, pair, folder, size, colors, "", CancelToken())) {
                say(platform::path_text(file));
            }
        } catch (const std::exception& error) {
            print_error("Pair " + std::to_string(index) + " of " + std::to_string(pairs.size()) + " (" +
                        format_hms(pair.reference_seconds, 3) + "): " + error.what());
            return exit_failed;
        }
    }
    return exit_ok;
}

}  // namespace vml::cli

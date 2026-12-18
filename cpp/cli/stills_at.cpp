#include "stills_at.h"

#include <exception>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

// Parses all requested timestamps from `--at` arguments followed by `--at-file`, in order.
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
        // Strip any UTF-8 BOM (matching the GUI's "Load from file") and reject UTF-16 files
        // (e.g. written by PowerShell 5's `>` redirect) with a clear error.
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

// Formats `seconds` as H:MM:SS.mmm, or plain seconds if too large for `format_hms`'s hour counter.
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
    // Exit immediately on Ctrl+C (terminating child FFmpeg processes via this process's job object).
    // An in-progress pair being written may leave a partial reference or temporary file behind.
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    const Settings& settings = chosen.settings;
    std::vector<double> times;
    try {
        times = asked_times(arguments);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // Create the output folder before probing and aligning (which can take minutes) so permission errors fail fast.
    const std::filesystem::path folder = absolute_path(python_path(arguments.out));
    std::error_code made;
    std::filesystem::create_directories(folder, made);
    if (made || !std::filesystem::is_directory(folder, made)) {
        print_error("The folder could not be made: " + platform::path_text(folder));
        return exit_failed;
    }
    const std::optional<ToolsStatus> tools = usable_tools(settings);
    if (!tools) {
        return exit_usage;
    }
    const auto say = [&arguments](const std::string& text) {
        if (!arguments.quiet) {
            platform::write_text(platform::Stream::error, text + "\n");
        }
    };
    UnscoredPairRequest request;
    request.ffmpeg = tools->ffmpeg.path;
    request.ffprobe = tools->ffprobe.path;
    request.reference = absolute_path(python_path(arguments.reference));
    request.test = absolute_path(python_path(arguments.test));
    request.crops = arguments.black_bars;
    request.align = arguments.align;
    request.whole_reads = arguments.whole_video.value_or(settings.align_whole_video);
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
    } catch (const std::invalid_argument& error) {  // Leads leave zero overlapping frames.
        print_error(error.what());
        return exit_usage;
    } catch (const WholeReadNeeded& error) {  // Same wording as the `align` command.
        print_error(std::string("Not lined up: ") + error.what() + " (--align-whole-video on reads it).");
        return exit_failed;
    } catch (const std::exception& error) {
        print_error(error.what());
        return exit_failed;
    }
    // Validate all requested timestamps up front before writing any still pairs.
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
            pairs.push_back(*pair);  // Deduplicate timestamps that map to the same frame.
        }
    }
    // Detect black bars only after all timestamps are validated, since detection decodes the videos.
    if (request.crops != CropMode::none) {
        say("Looking for black bars...");
        find_black_bars(comparison, tools->ffmpeg.path, request.crops);
    }

    // Match GUI still exports: display-aware HDR-to-SDR tone mapping without a live display profile.
    const PreviewColorSettings colors{PreviewColorMode::display_aware, std::nullopt, std::nullopt};
    const StillSize size = arguments.size == "native" ? StillSize::native : StillSize::compared;
    int index = 0;
    for (const StillPair& pair : pairs) {
        ++index;
        try {
            for (const std::filesystem::path& file :
                 write_still_pair(tools->ffmpeg.path, comparison, pair, folder, size, colors, "", CancelToken())) {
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

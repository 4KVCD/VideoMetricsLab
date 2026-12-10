// VideoMetricsLab from a terminal, in C++: the Python app's command line
// (vmaf_app/cli.py), as far as it has been ported (compare.h says how far).
//
//     vml-cli compare REFERENCE TEST [TEST ...] [options]
//     vml-cli bitrate VIDEO [VIDEO ...] [options]
//     vml-cli bdrate --anchor FILE --test FILE [options]
//     vml-cli devices
//     vml-cli --version
//
// Progress goes to stderr, results to stdout. Each command's exit codes are
// exit_codes.h's: 0 done, 1 a failure or a file not written, 2 a wrong
// command, 3 a quality gate not met, 4 an input not read, 124 timed out, 130
// cancelled with Ctrl+C.
#include <csignal>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "align.h"
#include "arguments.h"
#include "bdrate.h"
#include "bitrate.h"
#include "codes.h"
#include "common.h"
#include "compare.h"
#include "describe.h"
#include "devices.h"
#include "inspect.h"
#include "loop.h"
#include "saved.h"
#include "settings_command.h"
#include "stills_at.h"
#include "vml/app_log.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/process_start.h"
#include "vml/session.h"
#include "vml/settings.h"

using namespace vml;

namespace {

// The profile options of the command, whose settings it runs with; none for a command that reads no settings.
const cli::ProfileArguments* profile_of(const cli::Arguments& arguments) {
    switch (arguments.command) {
    case cli::Command::compare:
        return &arguments.compare.profile;
    case cli::Command::bitrate:
        return &arguments.bitrate.profile;
    case cli::Command::devices:
        return &arguments.devices.profile;
    case cli::Command::align:
        return &arguments.align.profile;
    case cli::Command::stills:
        return &arguments.stills.profile;
    case cli::Command::inspect:
        return &arguments.inspect.profile;
    case cli::Command::saved:
    case cli::Command::report:
    case cli::Command::diff:
        return &arguments.saved.profile;
    case cli::Command::settings:
        return &arguments.settings.profile;
    case cli::Command::none:
    case cli::Command::bdrate:
    case cli::Command::target:
    case cli::Command::describe:
        return nullptr;
    }
    return nullptr;
}

// The settings the command runs with (--settings, --no-settings, else the profile's), read once; the defaults for
// a command that reads none (bdrate). Nothing where they cannot be read: said as the command says its errors, with
// compare's error document.
std::optional<cli::ChosenSettings> read_chosen_settings(const cli::Arguments& arguments) {
    const cli::ProfileArguments* profile = profile_of(arguments);
    if (profile == nullptr) {
        return cli::ChosenSettings{};
    }
    try {
        return cli::choose_settings(*profile);
    } catch (const cli::SettingsUnreadable& error) {
        if (arguments.command == cli::Command::compare && arguments.compare.progress == "jsonl") {
            cli::Progress(false, true).problem(error.what());  // every line an event
        } else {
            platform::write_text(platform::Stream::error, std::string(error.what()) + "\n");
        }
        if (arguments.command == cli::Command::compare) {
            cli::write_error_json(arguments.compare, error.what(), cli::codes::settings_unreadable);
        }
        return std::nullopt;
    }
}

int run_command(const cli::Arguments& arguments, const cli::ChosenSettings& chosen, bool gpu_from_settings,
                Session& session) {
    switch (arguments.command) {
    case cli::Command::compare:
        return cli::compare(arguments.compare, chosen, gpu_from_settings, session);
    case cli::Command::bitrate:
        return cli::bitrate(arguments.bitrate, chosen);
    case cli::Command::bdrate:
        return cli::bdrate(arguments.bdrate);
    case cli::Command::saved:
        return cli::saved(arguments.saved, chosen.settings);
    case cli::Command::report:
        return cli::report(arguments.saved, chosen.settings);
    case cli::Command::target:
        return cli::target(arguments.target);
    case cli::Command::diff:
        return cli::diff(arguments.saved, chosen.settings);
    case cli::Command::align:
        return cli::align(arguments.align, chosen);
    case cli::Command::stills:
        return cli::stills_at(arguments.stills, chosen);
    case cli::Command::describe:
        return cli::describe(arguments.describe);
    case cli::Command::inspect:
        return cli::inspect(arguments.inspect, chosen);
    case cli::Command::devices: {
        std::vector<cli::InputFile> inputs;
        cli::add_settings_input(inputs, arguments.devices.profile);
        if (const std::optional<std::string> wrong =
                cli::output_names_an_input({{"--json", arguments.devices.json_path}}, inputs)) {
            cli::print_error(*wrong);
            return cli::exit_usage;
        }
        return cli::devices(chosen.settings, arguments.devices.json_path);
    }
    case cli::Command::settings:
        return cli::settings_command(arguments.settings, chosen);
    case cli::Command::none:
        platform::write_text(platform::Stream::output, cli::top_help());
        return cli::exit_usage;
    }
    return cli::exit_usage;
}

}  // namespace

int main(int argc, char** argv) {
    vml::prepare_process_environment();  // first: before any thread (process_start.h)
#ifndef _WIN32
    // Output to a pipe whose reader has gone (`vml-cli compare ... | head`)
    // fails, as on Windows, rather than ending the program with SIGPIPE
    // after the run, with exit code 141.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const std::vector<std::string> words = platform::utf8_arguments(argc, argv);
    // This program again, as the process of its own that native GPU code
    // runs in (isolated.h): a task and its request, not a command.
    if (const std::optional<int> code = run_if_isolated_task(words)) {
        return *code;
    }
    try {
        const cli::Arguments arguments = cli::parse_arguments(words);
        if (arguments.print_and_exit) {
            platform::write_text(platform::Stream::output, *arguments.print_and_exit);
            return cli::exit_ok;
        }
        const std::optional<cli::ChosenSettings> chosen = read_chosen_settings(arguments);
        if (!chosen) {
            return cli::exit_input;
        }
        // The GPU to score on: compare's --gpu, else one named in the
        // environment, else the settings' for the commands that score or list
        // GPUs, and saved audit's estimates (timed on the GPU a run scores on).
        const bool scores_or_lists_gpus =
            arguments.command == cli::Command::compare || arguments.command == cli::Command::devices ||
            (arguments.command == cli::Command::saved && arguments.saved.action == "audit");
        const GpuChoiceSource gpu_source =
            choose_process_gpu(arguments.command == cli::Command::compare ? arguments.compare.gpu : std::nullopt,
                               scores_or_lists_gpus ? std::optional(chosen->settings.gpu) : std::nullopt);
        Session session;
        // The app's log on standard error: its failures always, everything
        // with --verbose.
        const bool verbose = arguments.command == cli::Command::compare && arguments.compare.verbose;
        app_log::log_to_console(verbose ? app_log::Level::info : app_log::Level::error);
        return run_command(arguments, *chosen, gpu_source == GpuChoiceSource::settings, session);
    } catch (const cli::UsageError& error) {
        if (cli::progress_jsonl_asked(words)) {
            cli::Progress(false, true).problem(error.error());  // every line an event: the error, not the usage
        } else {
            platform::write_text(platform::Stream::error, std::string(error.what()) + "\n");
        }
        return cli::exit_usage;
    } catch (const std::exception& error) {
        platform::write_text(platform::Stream::error, std::string("Error: ") + error.what() + "\n");
        return cli::exit_failed;
    }
}

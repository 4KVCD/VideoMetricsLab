// VideoMetricsLab CLI entry point.
//
//     vml-cli compare REFERENCE TEST [TEST ...] [options]
//     vml-cli bitrate VIDEO [VIDEO ...] [options]
//     vml-cli bdrate --anchor FILE --test FILE [options]
//     vml-cli devices
//     vml-cli --version
//
// Progress goes to stderr and results to stdout. Exit codes follow exit_codes.h:
// 0 = success, 1 = runtime/write failure, 2 = usage error, 3 = quality gate failed,
// 4 = unreadable input, 124 = timed out, 130 = cancelled by Ctrl+C.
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
#include "cli_guide.h"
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
#include "vml/process_start.h"
#include "vml/session.h"
#include "vml/settings.h"

using namespace vml;

namespace {

// Loads settings for the active command (--settings, --no-settings, or the app profile), or returns defaults
// for commands that do not use settings (e.g. `bdrate`). Returns std::nullopt on read failure after reporting
// the error (and writing compare's error JSON when applicable).
std::optional<cli::ChosenSettings> read_chosen_settings(const cli::Arguments& arguments) {
    const cli::ProfileArguments* profile = cli::profile_of(arguments);
    if (profile == nullptr) {
        return cli::ChosenSettings{};
    }
    const auto say = [&arguments](const std::string& problem) {
        if (arguments.command == cli::Command::compare && arguments.compare.progress == "jsonl") {
            cli::Progress(false, true).problem(problem);  // Emit as a JSONL event so every stderr line is valid JSON.
        } else {
            platform::write_text(platform::Stream::error, problem + "\n");
        }
    };
    try {
        cli::ChosenSettings chosen = cli::choose_settings(*profile);
        if (!chosen.settings.damaged.empty()) {
            say(chosen.settings.damaged);  // Warn so the user knows defaults are being used.
        }
        return chosen;
    } catch (const cli::SettingsUnreadable& error) {
        say(error.what());
        if (arguments.command == cli::Command::compare && !arguments.compare.plan) {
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
    case cli::Command::devices:
        return cli::devices(arguments.devices, chosen.settings);
    case cli::Command::settings:
        return cli::settings_command(arguments.settings, chosen);
    case cli::Command::metrics:
    case cli::Command::completion:
        // Handled before settings and device selection.
        break;
    case cli::Command::none:
        platform::write_text(platform::Stream::output, cli::top_help());
        return cli::exit_usage;
    }
    return cli::exit_usage;
}

}  // namespace

int main(int argc, char** argv) {
    vml::prepare_process_environment();  // Must run first, before any threads start (process_start.h).
#ifndef _WIN32
    // Ignore SIGPIPE so writing to a closed pipe (e.g. `vml-cli compare ... | head`) returns a normal
    // write error instead of terminating the process with exit code 141.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const std::vector<std::string> words = platform::utf8_arguments(argc, argv);
    // Handle isolated GPU worker subprocess invocations (isolated.h) before normal CLI parsing.
    if (const std::optional<int> code = run_if_isolated_task(words)) {
        return *code;
    }
    try {
        cli::Arguments arguments = cli::parse_arguments(words);
        if (arguments.print_and_exit) {
            platform::write_text(platform::Stream::output, *arguments.print_and_exit);
            return cli::exit_ok;
        }
        if (arguments.command == cli::Command::metrics || arguments.command == cli::Command::completion) {
            const auto text = arguments.command == cli::Command::metrics ? cli::metric_directory(arguments.metric)
                                                                         : cli::shell_completion(arguments.shell);
            return platform::write_text(platform::Stream::output, text) ? cli::exit_ok : cli::exit_failed;
        }
        if (arguments.compare.controls &&
            (!platform::terminal_input() || !platform::is_terminal(platform::Stream::output) ||
             !platform::is_terminal(platform::Stream::error))) {
            throw cli::UsageError("--controls requires a terminal for stdin, stdout and stderr.");
        }
        if (arguments.compare.interactive && !cli::pick_metrics(arguments.compare)) return cli::exit_cancelled;
        const std::optional<cli::ChosenSettings> chosen = read_chosen_settings(arguments);
        if (!chosen) {
            return cli::exit_input;
        }
        // Select the process GPU: `compare --gpu`, else environment override, else Settings (for commands
        // that score, list GPUs, or estimate timings in `saved audit`).
        const bool scores_or_lists_gpus =
            arguments.command == cli::Command::compare || arguments.command == cli::Command::devices ||
            (arguments.command == cli::Command::saved && arguments.saved.action == "audit");
        const GpuChoiceSource gpu_source =
            choose_process_gpu(arguments.command == cli::Command::compare ? arguments.compare.gpu : std::nullopt,
                               scores_or_lists_gpus ? std::optional(chosen->settings.gpu) : std::nullopt);
        Session session;
        // Route app logs to stderr: errors only by default, or info+ with `compare --verbose`.
        const bool verbose = arguments.command == cli::Command::compare && arguments.compare.verbose;
        app_log::log_to_console(verbose ? app_log::Level::info : app_log::Level::error);
        return run_command(arguments, *chosen, gpu_source == GpuChoiceSource::settings, session);
    } catch (const cli::UsageError& error) {
        if (error.progress_jsonl) {
            cli::Progress(false, true).problem(error.error());  // Emit only the error message as a JSONL event, omitting usage text.
        } else {
            platform::write_text(platform::Stream::error, cli::concise_error(error.error(), words) + "\n");
        }
        return cli::exit_usage;
    } catch (const std::exception& error) {
        platform::write_text(platform::Stream::error, std::string("Error: ") + error.what() + "\n");
        return cli::exit_failed;
    }
}

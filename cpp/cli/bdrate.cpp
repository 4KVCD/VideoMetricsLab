#include "bdrate.h"

#include <exception>
#include <filesystem>
#include <stdexcept>

#include "codes.h"
#include "common.h"
#include "compare.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// Reads a rate-table CSV file; on failure, appends the error message to `why` and returns std::nullopt.
std::optional<RateTable> read_table_file(const std::string& text_path, std::string& why) {
    const std::filesystem::path path = python_path(text_path);
    try {
        return read_rate_file(read_whole_file(path), platform::path_text(path));
    } catch (const std::exception& error) {
        why += (why.empty() ? "" : "\n") + std::string(error.what());
        return std::nullopt;
    }
}

// Reports an input error (exit_input) to stderr and, if `--json` was given,
// writes a structured error JSON document.
int refuse_input(const BdrateArguments& arguments, const std::string& why, const char* code) {
    print_error(why);
    if (arguments.json_path) {
        Json document = document_head(bd_rate_format);
        document.update(
            Json{{"anchor", arguments.anchor}, {"test", arguments.test}, {"error", why}, {"error_code", code}});
        write_json_answer(*arguments.json_path, document);
    }
    return exit_input;
}

}  // namespace

BdRateOptions bd_rate_options(const BdrateArguments& arguments) {
    return {arguments.metrics, arguments.group_by};
}

int bdrate(const BdrateArguments& arguments) {
    if (const std::optional<std::string> wrong =
            output_files_refusal({{"--json", arguments.json_path}},
                                  {{python_path(arguments.anchor), "the --anchor file"},
                                   {python_path(arguments.test), "the --test file"}})) {
        print_error(*wrong);
        return exit_usage;
    }
    std::string unread;
    const std::optional<RateTable> anchor = read_table_file(arguments.anchor, unread);
    const std::optional<RateTable> test = read_table_file(arguments.test, unread);
    if (!anchor || !test) {
        return refuse_input(arguments, unread, codes::rates_unreadable);
    }
    BdRateReport report;
    try {
        report = bd_rate_report(*anchor, *test, bd_rate_options(arguments));
    } catch (const std::runtime_error& error) {
        print_error(error.what());  // e.g. --group-by column not found in anchor CSV.
        return exit_usage;
    }
    // Include whole-file bitrate warnings (matching the GUI BD-rate tab).
    for (const RateTable* table : {&*anchor, &*test}) {
        for (std::string& warning : whole_file_rate_warnings(*table)) {
            report.warnings.push_back(std::move(warning));
        }
    }
    if (!arguments.quiet) {
        for (const std::string& warning : report.warnings) {
            print_error("warning: " + warning);
        }
    }
    if (report.metrics.empty()) {
        return refuse_input(arguments, "neither the anchor nor the test has a column of scores of a metric",
                            codes::no_common_metric);
    }
    if (report.sequences.empty()) {
        return refuse_input(arguments, "the anchor and the test have no sequence in common",
                            codes::no_common_sequence);
    }
    // Use basenames as table column labels.
    const auto name_of = [](const std::string& path) { return platform::path_text(python_path(path).filename()); };
    const Json document =
        bd_rate_json(report, arguments.anchor, arguments.test, name_of(arguments.anchor), name_of(arguments.test));
    const std::string table = bd_rate_table(report, name_of(arguments.anchor), name_of(arguments.test));
    return write_answer(arguments.json_path, document, table) ? exit_ok : exit_failed;
}

}  // namespace vml::cli

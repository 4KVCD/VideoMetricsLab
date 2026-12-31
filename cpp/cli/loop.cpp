#include "loop.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "codes.h"
#include "common.h"
#include "compare.h"
#include "saved.h"
#include "weak_report.h"
#include "vml/append.h"
#include "vml/bd_rate_report.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"
#include "vml/settings.h"
#include "vml/text_table.h"
#include "vml/time_format.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// Reports an unreadable-input error (`exit_input`), also writing an error JSON document when `--json` is set.
int refuse(const std::optional<std::string>& json_path, const char* format, const std::string& why,
           const char* code) {
    print_error(why);
    if (json_path) {
        Json document = document_head(format);
        document["error"] = why;
        document["error_code"] = code;
        write_json_answer(*json_path, document);
    }
    return exit_input;
}

}  // namespace

int target(const TargetArguments& arguments) {
    // Merge encodes from every input file into one table.
    RateTable table;
    std::string unread;
    const std::vector<std::filesystem::path> files = expand_videos(arguments.scores, std::nullopt);
    std::vector<InputFile> inputs;
    for (const std::filesystem::path& path : files) {
        inputs.emplace_back(path, "one of the --scores files");
    }
    if (const std::optional<std::string> wrong = output_files_refusal({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong);
        return exit_usage;
    }
    for (const std::filesystem::path& path : files) {
        try {
            if (const std::optional<std::string> nothing = found_nothing(path)) {
                throw std::runtime_error(platform::path_text(path) + ": " + *nothing);
            }
            RateTable file = read_rate_file(read_whole_file(path), platform::path_text(path), arguments.stat);
            for (const std::string& key : file.metric_keys) {
                if (std::ranges::count(table.metric_keys, key) == 0) {
                    table.metric_keys.push_back(key);
                }
            }
            for (const std::string& column : file.columns) {
                if (std::ranges::count(table.columns, column) == 0) {
                    table.columns.push_back(column);
                }
            }
            std::ranges::move(file.encodes, std::back_inserter(table.encodes));
        } catch (const std::exception& error) {
            unread += (unread.empty() ? "" : "\n") + std::string(error.what());
        }
    }
    if (!unread.empty()) {
        return refuse(arguments.json_path, target_format, unread, codes::rates_unreadable);
    }
    if (std::ranges::count(table.metric_keys, arguments.metric) == 0) {
        return refuse(arguments.json_path, target_format, "no file has scores of " + arguments.metric,
                      codes::no_metric_scores);
    }
    if (arguments.by != "kbps" && std::ranges::count(table.columns, arguments.by) == 0) {
        print_error("argument --by: no file has a column " + arguments.by +
                    " (a CSV file's own, such as crf from compare --batch's extra columns)");
        return exit_usage;
    }
    const TargetAnswers answers = target_answers(arguments, table);
    if (answers.sequences == 0) {
        return refuse(arguments.json_path, target_format, "no encode is of sequence " + arguments.sequence.value_or(""),
                      codes::no_sequence);
    }
    if (!arguments.quiet) {
        for (const std::string& warning : answers.warnings) {
            print_error("warning: " + warning);
        }
    }
    return write_answer(arguments.json_path, answers.document, answers.text) && answers.all_answered ? exit_ok
                                                                                                     : exit_failed;
}

namespace {

// Formats segment ranges from a `segments_json` array by index, e.g. "120-145 (0:00:05.005), ...".
std::string frames_text(const Json& segments, const Json& indexes) {
    std::string text;
    for (const Json& index : indexes) {
        const Json& segment = segments.at(index.get<std::size_t>());
        text += (text.empty() ? "" : ", ") + std::to_string(segment.at("first_frame").get<int>()) + "-" +
                std::to_string(segment.at("last_frame").get<int>()) + " (" +
                format_hms(segment.at("start_time").get<double>(), 3) + ")";
    }
    return text;
}

// Formats text output for `vml-cli diff`: both run headers, per-metric delta table, and weak-segment diff.
std::string format_diff_text(const Json& document, const ComparisonResult& old_result, const std::string& old_item,
                             const ComparisonResult& new_result, const std::string& new_item,
                             const SegmentRules& rules) {
    std::vector<std::string> lines;
    for (const auto& [label, result, item] : {std::tuple{"Old", &old_result, &old_item},
                                              std::tuple{"New", &new_result, &new_item}}) {
        lines.push_back(std::string(label) + ": " + name_of(result->distorted) + " against " + name_of(result->source) +
                        ", " + with_thousands(result->compared_frame_count) + " frames (" + *item + ")");
    }
    lines.emplace_back();
    std::vector<std::vector<std::string>> rows{{"metric", "old", "new", "change", "worst 1% old", "new", "change"}};
    for (const auto& [key, entry] : document.at("metrics").items()) {
        const MetricDefinition& metric = metric_definition(key);
        std::vector<std::string> row{std::string(metric.short_label)};
        for (const char* stat : {"score", "worst_1_percent"}) {
            const Json& stats = entry.at("stats");
            if (!stats.contains(stat)) {
                append(row, std::vector<std::string>{"", "", ""});
                continue;
            }
            const Json& values = stats.at(stat);
            row.push_back(metric.format_value(summary_number(values.at("old"))));
            row.push_back(metric.format_value(summary_number(values.at("new"))));
            row.push_back(metric.format_delta(summary_number(values.at("change"))));
        }
        rows.push_back(std::move(row));
    }
    add_table(lines, rows, false);
    for (const auto& [key, entry] : document.at("metrics").items()) {
        const Json& counts = entry.at("samples");
        lines.push_back(std::string(metric_definition(key).short_label) + " samples: " + counts.at("old").dump() +
                        " old, " + counts.at("new").dump() + " new, " + counts.at("shared").dump() + " shared" +
                        (counts.at("old") != counts.at("shared") || counts.at("new") != counts.at("shared")
                             ? ". Scores summarize different samples."
                             : ""));
    }
    for (const auto& [key, label] : {std::pair{"only_old", "only in the old run: "},
                                     std::pair{"only_new", "only in the new run: "}}) {
        if (!document.at(key).empty()) {
            std::string keys;
            for (const Json& each : document.at(key)) {
                keys += (keys.empty() ? "" : ", ") + each.get<std::string>();
            }
            lines.push_back(label + keys);
        }
    }
    if (const Json& segments = document.at("segments"); !segments.is_null()) {
        std::string conditions;
        for (const std::string& condition : condition_texts(rules.conditions)) {
            conditions += (conditions.empty() ? "" : rules.all ? " and " : " or ") + condition;
        }
        const Json& old_list = segments.at("old").at("segments");
        const Json& new_list = segments.at("new").at("segments");
        lines.emplace_back();
        lines.push_back("Weak segments (" + conditions + "): " + std::to_string(old_list.size()) + " old, " +
                        std::to_string(new_list.size()) + " new; " + std::to_string(segments.at("fixed").size()) +
                        " fixed, " + std::to_string(segments.at("remaining").size()) + " remaining, " +
                        std::to_string(segments.at("appeared").size()) + " appeared");
        for (const Json& index : segments.at("unverified_old")) {
            lines.push_back("  not retested  " + frames_text(old_list, Json::array({index})));
        }
        for (const Json& index : segments.at("unverified_new")) {
            lines.push_back("  no baseline   " + frames_text(new_list, Json::array({index})));
        }
        for (const Json& index : segments.at("fixed")) {
            lines.push_back("  fixed      was frames " + frames_text(old_list, Json::array({index})));
        }
        for (const Json& group : segments.at("remaining")) {
            lines.push_back("  remaining  frames " + frames_text(new_list, group.at("new")) + ", was " +
                            frames_text(old_list, group.at("old")));
        }
        for (const Json& index : segments.at("appeared")) {
            lines.push_back("  appeared   frames " + frames_text(new_list, Json::array({index})));
        }
    }
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

}  // namespace

int diff(const SavedArguments& arguments, const Settings& settings) {
    OutputArguments output = arguments.output;
    const std::string& old_item = arguments.items.at(0);
    const std::string& new_item = arguments.items.at(1);
    if (const std::optional<std::string> wrong = saved_outputs_refusal(arguments)) {
        print_error(*wrong);
        return exit_usage;
    }
    std::optional<ComparisonResult> runs[2];
    std::string unread;
    for (int at = 0; at < 2; ++at) {
        try {
            // Use Settings' cache folder or --cache-dir (matching `saved` and `report`).
            // `read_comparison` strips auxiliary planes from cached entries while keeping all metrics from run files.
            runs[at] =
                read_comparison(arguments.items.at(at), saved_scores_use(arguments.profile, settings).folder, settings);
        } catch (const std::exception& error) {
            unread += (unread.empty() ? "" : "\n") + arguments.items.at(at) + ": " + error.what();
        }
    }
    if (!unread.empty()) {
        return refuse(output.json_path, diff_format, unread, codes::run_unreadable);
    }
    const ComparisonResult& old_result = *runs[0];
    const ComparisonResult& new_result = *runs[1];
    const auto warn = [&output](const std::string& text) {
        if (!output.quiet) {
            print_error("warning: " + text);
        }
    };
    std::vector<std::string> asked = result_metrics(old_result);
    for (const std::string& key : result_metrics(new_result)) {
        if (std::ranges::count(asked, key) == 0) {
            asked.push_back(key);
        }
    }
    if (output.segments_saved) {
        // Match `saved show` and `report`: an invalid preset is a usage error (exit 2), and notes match `compare`.
        const auto note = [&output](const std::string& text) {
            if (!output.quiet) {
                print_error(text);
            }
        };
        take_saved_segments_of_scores(output, settings, asked, note);
    }
    if (const std::optional<std::string> refused = segments_refusal(output.segments, asked)) {
        throw UsageError(*refused);
    }
    const SegmentRules rules = segment_rules(output);
    if (!same_reference(old_result, new_result)) {
        warn("the runs have different references (" + name_of(old_result.source) + ", " + name_of(new_result.source) +
             "): their frames are matched by number");
    }
    const Json document = diff_json(old_result, old_item, new_result, new_item, rules);
    const std::string text = format_diff_text(document, old_result, old_item, new_result, new_item, rules);
    return write_answer(output.json_path, document, text) ? exit_ok : exit_failed;
}

}  // namespace vml::cli

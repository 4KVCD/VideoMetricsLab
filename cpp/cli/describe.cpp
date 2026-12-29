#include "describe.h"

#include <algorithm>
#include <optional>
#include <sstream>

#include "cli_guide.h"
#include "common.h"
#include "compare.h"
#include "exit_codes.h"
#include "rules.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// Mirrors the codes table in docs/RESULTS_JSON.md row-for-row (verified by describe_test),
// along with the document format IDs where each code appears (2 = results JSON).
constexpr CodeFact table_codes[] = {
    {"no_match", "input", R"(`error_code`)", R"(Glob pattern matched no files.)", "2, bitrate-1, inspect-1"},
    {"unreadable", "input", R"(`error_code`)", R"(FFmpeg could not read the video (missing file or unsupported/corrupt media).)", "2, bitrate-1, inspect-1"},
    {"no_metric", "request", R"(`error_code`)", R"(None of the requested metrics can run on this video (see `failed_metric_codes` for per-metric reasons).)", "2"},
    {"not_comparable", "request", R"(`error_code`)", R"(Videos cannot be compared as requested (mismatched duration with `--align off`, mismatched frame rate, out-of-bounds range/lead, or missing custom model).)", "2"},
    {"not_aligned", "alignment", R"(`error_code`)", R"(Duration differs from the reference and content alignment (`--align on`) did not align cleanly (drift, uncertain, no match, or check canceled/failed; see `alignment`).)", "2"},
    {"run_failed", "scoring", R"(`error_code`)", R"(Video scoring failed as a whole without a more specific code (e.g., FFmpeg failure, runtime setting rejection, or GPU failure with no fallback; see `error`).)", "2"},
    {"cut_short", "input", R"(`error_code`)", R"(Decoded frames ended well before the stated duration, fewer frames returned than the range required, or fewer frames were compared than stored frame counts (possible truncated or damaged file).)", "2"},
    {"decode_failed", "input", R"(`error_code`)", R"(VideoMetricsLab's built-in decoder (required for film grain or AV2) failed during decoding (see `error`).)", "2"},
    {"timed_out", "limit", R"(`error_code`, `failed_metric_codes`, `metric_status`)", R"(Stopped by `--video-timeout` before completing.)", "2"},
    {"reference_unreadable", "input", R"(`error_code`)", R"(Reference video could not be read.)", "2"},
    {"no_test_video", "request", R"(`error_code`)", R"(`--batch`: rows for this reference matched only the reference itself.)", "2"},
    {"batch_unreadable", "input", R"(`error_code`)", R"(`--batch` CSV file could not be read.)", "2"},
    {"list_unreadable", "input", R"(`error_code`)", R"(`--list` file could not be read or uses features unsupported by this version.)", "2"},
    {"settings_unreadable", "input", R"(`error_code`)", R"(`--settings` file or profile `settings.json` could not be read.)", "2"},
    {"calculation_failed", "scoring", R"(`failed_metric_codes`, `metric_status`, `error_code`)", R"(Metric calculation failed during the run.)", "2"},
    {"needs_every_frame", "request", R"(`failed_metric_codes`)", R"(CVVDP requested with `--subsample` > 1.)", "2"},
    {"no_gpu", "hardware", R"(`failed_metric_codes`)", R"(GPU-only metric requested with no compatible GPU available.)", "2"},
    {"not_planned", "not run", R"(`metric_status`)", R"(Not run: no task was planned for this metric.)", "2"},
    {"no_saved_score", "not run", R"(`metric_status`)", R"(GUI only, not run: video loaded from cache has no saved score for this metric.)", "2"},
    {"hdr_vmaf_colours", "not applicable", R"(`metric_status`)", R"(Not applicable: HDR VMAF only supports PQ (HDR10) video.)", "2"},
    {"hdr_vmaf_resolution_test", "not applicable", R"(`metric_status`)", R"(Not applicable: HDR VMAF is not run for resolution tests.)", "2"},
    {"aligned_by_content", "note", R"(`note_codes`)", R"(Duration differed from the reference; auto-aligned by content and scored over the common range.)", "2"},
    {"gpu_fallback", "note", R"(`note_codes`)", R"(A GPU metric fell back to CPU or stock Vship, or GPU decoding was disabled for the rest of the run after a decoder error.)", "2"},
    {"decoder_fallback", "note", R"(`note_codes`)", R"(An in-process decoder failed or rejected the stream mid-read (e.g., interlaced GPU video or stream error) and fell back to FFmpeg or CPU VVdeC.)", "2"},
    {"wrong_scores_saved", "note", R"(`note_codes`)", R"(A GPU decoder produced bad frames after scores were cached and the cache file was locked; re-run with `--recalculate`.)", "2"},
    {"metric_left_out", "note", R"(`note_codes`)", R"(A default-enabled metric could not run on this video and was skipped.)", "2"},
    {"not_applicable", "not applicable, note", R"(`note_codes`, `metric_status`)", R"(Metric does not apply to these videos (see `metric_status` for the specific code).)", "2"},
    {"colours_taken", "note", R"(`note_codes`)", R"(Untagged video inherited color metadata from the other video.)", "2"},
    {"colours_guessed", "note", R"(`note_codes`)", R"(Neither video had color tags; default color metadata was assumed.)", "2"},
    {"film_grain_unknown", "note", R"(`note_codes`)", R"(Could not determine whether the stream contains film grain synthesis.)", "2"},
    {"film_grain_left_out", "note", R"(`note_codes`)", R"(Stream film grain was excluded from scoring.)", "2"},
    {"sdr_display", "note", R"(`note_codes`)", R"(HDR video was scored with CVVDP using the default SDR display.)", "2"},
    {"near_miss_crop", "note", R"(`note_codes`)", R"(Cropped dimensions differed by a few lines; one video was scaled to match.)", "2"},
    {"shifted_crop", "note", R"(`note_codes`)", R"(Test video was cropped at a shifted offset relative to the reference; only the overlapping picture area was compared.)", "2"},
    {"frame_counts", "note", R"(`note_codes`)", R"(Fewer frames were compared than expected from duration (see `frame_sync`).)", "2"},
    {"resolution_test_width", "note", R"(`note_codes`)", R"(`--resolution-test` width was adjusted to an even value within the reference's valid bounds.)", "2"},
    {"long_cpu_run", "note", R"(`note_codes`)", R"(CPU SSIMULACRA2 or Butteraugli over >10 minutes of video (will take hours; GUI prompts first, CLI proceeds).)", "2"},
    {"bitrate_unreadable", "note", R"(`note_codes`)", R"(Bitrate stats could not be read (`bitrate` is `null`); metric scores are unaffected.)", "2"},
};

// Additional codes for other subcommands, matching the prose section of docs/RESULTS_JSON.md.
constexpr CodeFact other_codes[] = {
    {"no_packets", "input", R"(`error_code`)", R"(Raw YUV file has no encoded packets.)", "bitrate-1"},
    {"rates_unreadable", "input", R"(`error_code`)", R"(Score file could not be read or has an unsupported format.)", "bdrate-1, target-1"},
    {"no_common_metric", "request", R"(`error_code`)", R"(Anchor and test files share no metric.)", "bdrate-1"},
    {"no_common_sequence", "request", R"(`error_code`)", R"(Anchor and test files share no sequence.)", "bdrate-1"},
    {"no_metric_scores", "request", R"(`error_code`)", R"(No input file contains scores for the requested metric.)", "target-1"},
    {"no_sequence", "request", R"(`error_code`)", R"(No encodes match `--sequence`.)", "target-1"},
    {"run_unreadable", "input", R"(`error_code`)", R"(Run file or saved comparison could not be read.)", "diff-1"},
    {"too_few_encodes", "", R"(`why_code`)", R"(Sequence has fewer than two encodes.)", "target-1"},
    {"tied_scores", "", R"(`why_code`)", R"(Sequence has encodes with identical scores.)", "target-1"},
    {"bad_number", "", R"(`why_code`)", R"(Non-positive bitrate on a log scale or non-finite numeric value.)", "target-1"},
};

// Returns all error and note codes, with `table_codes` first followed by `other_codes`.
const std::vector<CodeFact>& all_codes() {
    static const std::vector<CodeFact> all = [] {
        std::vector<CodeFact> both(std::begin(table_codes), std::end(table_codes));
        both.insert(both.end(), std::begin(other_codes), std::end(other_codes));
        return both;
    }();
    return all;
}

// Mirrors the JSON documents table in docs/RESULTS_JSON.md row-for-row (verified by describe_test):
// format identifier, writer commands, and schema filename.
constexpr DocumentFact documents[] = {
    {"`2`", R"(`compare --json`, the window's results exports)", R"(`results.schema.json`)"},
    {R"(`"segments-1"`)", R"(`compare --segments-dir`, the window's exports)", R"(`segments.schema.json`)"},
    {R"(`"segments-report-1"`)", R"(`compare --segments-report`, the window's exports)", R"(`segments-report.schema.json`)"},
    {R"(`"frames-1"`)", R"(`compare --frames-json`, the window's exports)", R"(`frames.schema.json`)"},
    {R"(`"worst-frames-1"`)", R"(the Worst Frames tab's **Worst frames as JSON...**)", R"(`worst-frames.schema.json`)"},
    {R"(`"worst-frames-report-1"`)", R"(the window's exports)", R"(`worst-frames-report.schema.json`)"},
    {R"(`"bitrate-1"`)", R"(`bitrate --json`)", R"(`bitrate.schema.json`)"},
    {R"(`"bdrate-1"`)", R"(`bdrate --json`, the BD-rate tab's table saved as JSON)", R"(`bdrate.schema.json`)"},
    {R"(`"devices-1"`)", R"(`devices --json`)", R"(`devices.schema.json`)"},
    {R"(`"saved-list-1"`)", R"(`saved list --json`)", R"(`saved-list.schema.json`)"},
    {R"(`"saved-relocate-1"`)", R"(`saved relocate --json`)", R"(`saved-relocate.schema.json`)"},
    {R"(`"saved-audit-1"`)", R"(`saved audit --json`, Saved Results' **Reports...** saved as JSON)", R"(`saved-audit.schema.json`)"},
    {R"(`"settings-export-1"`)", R"(`settings export`, Settings > General > Export settings)", R"(none: its `settings` are settings.json's)"},
    {R"(`"segment-profiles-1"`)", R"(`settings profiles`, Settings > Weak segments > Export/Import)", R"(none)"},
    {R"(`"comparison-list-1"`)", R"(`compare --save-list`, read by `compare --list`)", R"(`comparison-list.schema.json`)"},
    {R"(`"target-1"`)", R"(`target --json`)", R"(`target.schema.json`)"},
    {R"(`"diff-1"`)", R"(`diff --json`)", R"(`diff.schema.json`)"},
    {R"(`"score-summary-1"`)", R"(`compare --score-summary`, `saved show --score-summary`, `report --score-summary`, the window's exports)", R"(`score-summary.schema.json`)"},
    {R"(`"align-1"`)", R"(`align --json`)", R"(`align.schema.json`)"},
    {R"(`"inspect-1"`)", R"(`inspect --json`)", R"(`inspect.schema.json`)"},
    {R"(`"describe-1"`)", R"(`describe`)", R"(`describe.schema.json`)"},
};

// Extracts every backtick-delimited token from `text` (e.g. "`error_code`, `metric_status`").
Json backticked(std::string_view text) {
    Json words = Json::array();
    for (std::size_t at = text.find('`'); at != std::string_view::npos;) {
        const std::size_t end = text.find('`', at + 1);
        if (end == std::string_view::npos) {
            break;
        }
        words.push_back(std::string(text.substr(at + 1, end - at - 1)));
        at = text.find('`', end + 1);
    }
    return words;
}

// Parses a comma-separated format list (e.g. "2, bitrate-1"), keeping "2" as an integer.
Json formats_of(std::string_view in) {
    Json formats = Json::array();
    std::istringstream words{std::string(in)};
    for (std::string word; std::getline(words, word, ',');) {
        const std::string format(python_strip(word));
        formats.push_back(format == "2" ? Json(2) : Json(format));
    }
    return formats;
}

std::vector<std::string> lines_of(std::string_view text) {
    std::vector<std::string> lines;
    std::istringstream stream{std::string(text)};
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// Parses each subcommand's summary from `top_help()` (including indented continuation lines).
std::vector<std::pair<std::string, std::string>> command_summaries() {
    std::vector<std::pair<std::string, std::string>> summaries;
    for (const std::string& line : lines_of(top_help())) {
        if (line.starts_with("    ") && line.size() > 4 && line[4] != ' ') {
            const std::size_t gap = line.find("  ", 4);
            if (gap != std::string::npos) {
                summaries.emplace_back(line.substr(4, gap - 4), std::string(python_strip(line.substr(gap))));
            }
        } else if (line.starts_with("          ") && !summaries.empty() && !python_strip(line).empty()) {
            summaries.back().second += " " + std::string(python_strip(line));
        } else if (!summaries.empty()) {
            break;  // End of the subcommand list.
        }
    }
    return summaries;
}

}  // namespace

std::span<const CodeFact> code_facts() { return all_codes(); }

std::size_t code_table_rows() { return std::size(table_codes); }

std::span<const DocumentFact> document_facts() { return documents; }

HelpFacts read_help(std::string_view help) {
    HelpFacts facts;
    const std::vector<std::string> lines = lines_of(help);
    std::size_t at = 0;
    // Collect the usage block up to the first blank line.
    for (; at < lines.size() && !python_strip(lines[at]).empty(); ++at) {
        facts.usage += (facts.usage.empty() ? "" : "\n") + lines[at];
    }
    enum class Section { description, arguments, other } section = Section::description;
    for (; at < lines.size(); ++at) {
        const std::string& line = lines[at];
        const std::string_view text = python_strip(line);
        if (text.empty()) {
            if (section == Section::description && !facts.description.empty()) {
                section = Section::other;  // Description is the first paragraph only.
            }
            continue;
        }
        if (line[0] != ' ') {
            if (line == "positional arguments:" || line == "options:") {
                section = Section::arguments;
            } else if (section == Section::description) {
                facts.description += (facts.description.empty() ? "" : " ") + std::string(text);
            } else {
                section = Section::other;  // Examples or trailing notes after options.
            }
            continue;
        }
        if (section != Section::arguments) {
            continue;
        }
        if (line.starts_with("  ") && line.size() > 2 && line[2] != ' ') {
            // Option entry: "  --json FILE           text" (or option alone when too wide for the column).
            const std::size_t gap = line.find("  ", 2);
            const std::string invocation = line.substr(2, gap == std::string::npos ? std::string::npos : gap - 2);
            HelpEntry entry;
            if (gap != std::string::npos) {
                entry.text = std::string(python_strip(line.substr(gap)));
            }
            // Split aliases like "-m, --metrics LIST": first word of each form is a name, remainder of the last is the value placeholder.
            std::size_t start = 0;
            while (start <= invocation.size()) {
                const std::size_t comma = invocation.find(", ", start);
                const std::string form = invocation.substr(start, comma == std::string::npos ? std::string::npos
                                                                                            : comma - start);
                const std::size_t space = form.find(' ');
                entry.names.push_back(form.substr(0, space));
                entry.value = space == std::string::npos ? std::string() : form.substr(space + 1);
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 2;
            }
            facts.entries.push_back(std::move(entry));
        } else if (!facts.entries.empty()) {
            HelpEntry& entry = facts.entries.back();
            entry.text += (entry.text.empty() ? "" : " ") + std::string(text);
        }
    }
    return facts;
}

Json describe_json() {
    Json document = document_head(describe_format);
    // Exit codes checked globally before each command's own `exit_codes_order`.
    document["exit_codes_order_before"] = std::string(exit_codes_order_before);
    const std::vector<std::pair<std::string, std::string>> summaries = command_summaries();
    Json commands = Json::array();
    for (const std::string& name : command_names()) {
        const CommandFacts facts = command_facts(name);
        const HelpFacts help = read_help(facts.help);
        Json command{{"name", name}};
        command["summary"] = nullptr;
        for (const auto& [listed, summary] : summaries) {
            if (listed == name) {
                command["summary"] = summary;
            }
        }
        command["usage"] = help.usage;
        command["description"] = help.description;
        Json arguments = Json::array();
        for (const argparse::Argument& argument : facts.arguments) {
            const HelpEntry* entry = nullptr;
            for (const HelpEntry& listed : help.entries) {
                if (std::find(listed.names.begin(), listed.names.end(), argument.names.front()) != listed.names.end()) {
                    entry = &listed;
                }
            }
            Json described{{"names", argument.names}, {"positional", argument.positional}};
            const std::string value = entry != nullptr ? entry->value : std::string();
            described["takes_value"] = argument.takes_value();
            // Value placeholder as shown in -h; null for flags, positionals, and hidden options.
            described["value"] = argument.takes_value() && !value.empty() ? Json(value) : Json(nullptr);
            described["choices"] = argument.choices.empty() ? Json(nullptr) : Json(argument.choices);
            described["many"] = argument.nargs == argparse::Nargs::one_or_more;
            described["required"] = argument.required;
            described["repeatable"] = argument.repeatable;
            described["hidden"] = argument.hidden;
            if (name == "compare" && argument.names.front() == metric_picker.argument) {
                described["implies"][metric_picker.value] = metric_picker.flag;
            }
            described["help"] = entry != nullptr ? Json(entry->text) : Json(nullptr);
            arguments.push_back(std::move(described));
        }
        command["arguments"] = std::move(arguments);
        Json exclusive = Json::array();
        for (const auto& [first, second] : facts.exclusive) {
            exclusive.push_back(Json::array({first, second}));
        }
        command["exclusive"] = std::move(exclusive);
        command["one_required"] = facts.one_required;
        Json rules = Json::array();
        for (const ArgumentRule& rule : rules_of(name)) {
            const auto names = [](const std::vector<std::string_view>& list) {
                Json out = Json::array();
                for (const std::string_view each : list) {
                    out.push_back(std::string(each));
                }
                return out;
            };
            const auto bound = [](int value) { return value < 0 ? Json(nullptr) : Json(value); };
            const auto text = [](std::string_view value) {
                return value.empty() ? Json(nullptr) : Json(std::string(value));
            };
            rules.push_back(Json{{"kind", std::string(rule_kind_name(rule.kind))},
                                 {"arguments", names(rule.arguments)},
                                 {"options", names(rule.options)},
                                 {"actions", names(rule.actions)},
                                 {"value", text(rule.value)},
                                 {"value_pattern", text(rule.value_pattern)},
                                 {"min", bound(rule.min)},
                                 {"max", bound(rule.max)},
                                 {"message", std::string(rule.message)}});
        }
        command["rules"] = std::move(rules);
        const CommandExitCodes& codes = exit_codes_of(name);
        Json exit_list = Json::array();
        for (const ExitCodeFact& fact : codes.codes) {
            exit_list.push_back(Json{{"code", fact.code}, {"when", std::string(fact.when)}});
        }
        command["exit_codes"] = std::move(exit_list);
        // Precedence when multiple exit codes apply, or null if only one can apply.
        command["exit_codes_order"] = codes.first.empty() ? Json(nullptr) : Json(std::string(codes.first));
        commands.push_back(std::move(command));
    }
    document["commands"] = std::move(commands);

    Json metric_list = Json::array();
    for (const MetricDefinition& metric : metrics()) {
        metric_list.push_back(Json{
            {"key", std::string(metric.key)},
            {"label", std::string(metric.label)},
            {"kind", metric.kind == MetricKind::frame ? "frame" : "sequence"},
            {"better", metric.direction == MetricDirection::higher_is_better ? "higher" : "lower"},
            {"decimals", metric.decimals},
            {"unit", metric.value_suffix.empty() ? Json(nullptr) : Json(std::string(python_strip(metric.value_suffix)))},
            {"plane_of", metric.is_plane() ? Json(std::string(metric.plane_of)) : Json(nullptr)},
        });
    }
    document["metrics"] = std::move(metric_list);
    document["metric_groups"] = metric_groups();

    Json code_list = Json::array();
    for (const CodeFact& code : all_codes()) {
        Json kinds = Json::array();
        std::istringstream words{std::string(code.kind)};
        for (std::string word; std::getline(words, word, ',');) {
            kinds.push_back(std::string(python_strip(word)));
        }
        code_list.push_back(Json{{"code", std::string(code.code)},
                                 {"kinds", std::move(kinds)},
                                 {"where", backticked(code.where)},
                                 {"in", formats_of(code.in)},
                                 {"meaning", std::string(code.meaning)}});
    }
    document["codes"] = std::move(code_list);

    Json document_list = Json::array();
    for (const DocumentFact& fact : documents) {
        // "none" or "none: ..." indicates the format has no standalone schema file.
        const Json schema = std::string_view(fact.schema).starts_with("none") ? Json::array() : backticked(fact.schema);
        const std::string_view written(fact.written_by);
        document_list.push_back(Json{
            {"format", Json::parse(backticked(fact.format).front().get<std::string>())},
            // Extract writer commands only (excluding any "read by ..." suffix) alongside the full description text.
            {"written_by", backticked(written.substr(0, written.find("read by")))},
            {"written_by_text", std::string(written)},
            {"schema", schema.empty() ? Json(nullptr) : Json("docs/schemas/" + schema.front().get<std::string>())}});
    }
    document["documents"] = std::move(document_list);
    return document;
}

int describe(const DescribeArguments& arguments) {
    return write_json_answer(arguments.json_path.value_or("-"), describe_json()) ? exit_ok : exit_failed;
}

}  // namespace vml::cli

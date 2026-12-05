#include "describe.h"

#include <algorithm>
#include <optional>
#include <sstream>

#include "common.h"
#include "compare.h"
#include "exit_codes.h"
#include "rules.h"
#include "vml/metrics.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// docs/RESULTS_JSON.md's codes table, row for row and cell for cell (describe_test holds them to it), and the
// document formats each is given in (2: the results).
constexpr CodeFact table_codes[] = {
    {"no_match", "input", R"(`error_code`)", R"(A pattern found no file.)", "2, bitrate-1, inspect-1"},
    {"unreadable", "input", R"(`error_code`)", R"(FFmpeg could not read the video (no such file, or not a video).)", "2, bitrate-1, inspect-1"},
    {"no_metric", "request", R"(`error_code`)", R"(None of the metrics asked for can be calculated for the video. Each metric's own code in `failed_metric_codes` says why (`no_gpu`, `needs_every_frame`, ...).)", "2"},
    {"not_comparable", "request", R"(`error_code`)", R"(The two videos cannot be compared as asked: their lengths differ with `--align` off (with `--align on`, that is `not_aligned`), their frame rates differ, the range or leads are outside them, or a custom model file is missing, say.)", "2"},
    {"not_aligned", "alignment", R"(`error_code`)", R"(Its length differs from the reference's and, lined up by content (`--align on`), it does not line up from the start: offset, drifting, not sure or not found (`alignment` says which), or the check failed or was stopped.)", "2"},
    {"run_failed", "scoring", R"(`error_code`)", R"(The video's run failed as a whole, for a cause without a code of its own (`cut_short`, `decode_failed`): FFmpeg not usable or failing (a video FFmpeg could not decode among them), a setting refused at run time, a GPU failing with no fallback left. A video cut short is `run_failed` too where something else fails first: black-bar detection that finds no pictures in it, or a range wholly past its end. `error` says which.)", "2"},
    {"cut_short", "input", R"(`error_code`)", R"(A video's pictures end long before the length its file states, so it was not compared: it may have been cut short when it was made or copied. With a range, fewer frames came back than the range holds, which a variable frame rate or a decoder that drops frames can cause too. Also where both videos run to their ends but fewer frames were compared than the frame counts both files state: no picture could be decoded for some of them, so one of the files may be damaged. `error` says how many frames could be compared.)", "2"},
    {"decode_failed", "input", R"(`error_code`)", R"(VideoMetricsLab's own decoder, the only route left for the video's pictures (film grain FFmpeg cannot add, or a codec FFmpeg does not decode), began decoding them and failed: `error` says what it said. Where it failed otherwise (its process crashed or did not start), or failed while finding black bars, the video is `run_failed`.)", "2"},
    {"timed_out", "limit", R"(`error_code`, `failed_metric_codes`, `metric_status`)", R"(`--video-timeout` stopped the video's run: what it had not finished.)", "2"},
    {"reference_unreadable", "input", R"(`error_code`)", R"(The reference could not be read.)", "2"},
    {"no_test_video", "request", R"(`error_code`)", R"(`--batch`: the reference's rows find only it.)", "2"},
    {"batch_unreadable", "input", R"(`error_code`)", R"(The `--batch` list could not be read.)", "2"},
    {"list_unreadable", "input", R"(`error_code`)", R"(The `--list` file could not be read, or says what this version cannot compare.)", "2"},
    {"settings_unreadable", "input", R"(`error_code`)", R"(The `--settings` file could not be read, or the profile's own settings.json is there but could not be opened.)", "2"},
    {"calculation_failed", "scoring", R"(`failed_metric_codes`, `metric_status`, `error_code`)", R"(The metric failed while it was calculated.)", "2"},
    {"needs_every_frame", "request", R"(`failed_metric_codes`)", R"(CVVDP asked for with `--subsample` above 1.)", "2"},
    {"no_gpu", "hardware", R"(`failed_metric_codes`)", R"(A metric calculated on the GPU only, and no GPU for it.)", "2"},
    {"not_planned", "not run", R"(`metric_status`)", R"(Not run: no task was planned to calculate it.)", "2"},
    {"no_saved_score", "not run", R"(`metric_status`)", R"(Window only, not run: a video shown from saved scores that has none for the metric.)", "2"},
    {"hdr_vmaf_colours", "not applicable", R"(`metric_status`)", R"(Not applicable: HDR VMAF scores PQ (HDR10) video, with colours libvmaf converts, only.)", "2"},
    {"hdr_vmaf_resolution_test", "not applicable", R"(`metric_status`)", R"(Not applicable: HDR VMAF is not calculated in resolution tests.)", "2"},
    {"aligned_by_content", "note", R"(`note_codes`)", R"(Its length differs from the reference's, it lines up from the start (`alignment`), and its common length was compared.)", "2"},
    {"gpu_fallback", "note", R"(`note_codes`)", R"(A GPU metric fell back, to the CPU or to stock Vship; or GPU decoding was turned off for the rest of the run after a GPU decoder failed, and the videos were decoded on the CPU.)", "2"},
    {"decoder_fallback", "note", R"(`note_codes`)", R"(The app's own decoder (a GPU decoder, its software decoder or vvdec-vulkan) failed on the video once it was reading it, and the pass decoded it another way: through FFmpeg, or VVC with the app's VVdeC on the CPU. The decoder may have failed, its pictures may have failed its checks, or it may have refused what it found (interlaced video on the GPU, an error in the stream). The note says why. A decoder that declines a video before reading it (none for the codec, say) gives no note: FFmpeg decoding it is the usual path.)", "2"},
    {"metric_left_out", "note", R"(`note_codes`)", R"(A metric ticked by default in the app cannot be calculated, and was left out.)", "2"},
    {"not_applicable", "not applicable, note", R"(`note_codes`, `metric_status`)", R"(A metric does not apply to the videos (its `metric_status` says why, with a more precise code such as `hdr_vmaf_colours` where there is one).)", "2"},
    {"colours_taken", "note", R"(`note_codes`)", R"(A video with no colour tags is read with the other video's.)", "2"},
    {"colours_guessed", "note", R"(`note_codes`)", R"(A video's colours were guessed (no tags, and none to take).)", "2"},
    {"film_grain_unknown", "note", R"(`note_codes`)", R"(Whether a video has film grain could not be found out.)", "2"},
    {"film_grain_left_out", "note", R"(`note_codes`)", R"(A video's film grain was left out of its score.)", "2"},
    {"sdr_display", "note", R"(`note_codes`)", R"(HDR video, CVVDP modelled the app's default SDR display.)", "2"},
    {"near_miss_crop", "note", R"(`note_codes`)", R"(The two videos' pictures were a few lines apart, and one was scaled to the other.)", "2"},
    {"frame_counts", "note", R"(`note_codes`)", R"(Fewer frames were compared than the videos' length should have (`frame_sync` says more).)", "2"},
    {"resolution_test_width", "note", R"(`note_codes`)", R"(A `--resolution-test` width is tested at another one: made even and kept within the widths the reference can have.)", "2"},
    {"long_cpu_run", "note", R"(`note_codes`)", R"(SSIMULACRA2 or Butteraugli is calculated on the CPU (no GPU for them) over more than 10 minutes of video: many hours. The window asks first; the command line goes on.)", "2"},
    {"bitrate_unreadable", "note", R"(`note_codes`)", R"(A video's or its reference's bitrate could not be read for its statistics (`bitrate` is null); the note says why. Its scores stand.)", "2"},
};

// The other commands' codes, as RESULTS_JSON.md's prose after the table gives them.
constexpr CodeFact other_codes[] = {
    {"no_packets", "input", R"(`error_code`)", R"(A raw YUV file, which has no encoded packets.)", "bitrate-1"},
    {"rates_unreadable", "input", R"(`error_code`)", R"(A file cannot be read, or is not one it reads.)", "bdrate-1, target-1"},
    {"no_common_metric", "request", R"(`error_code`)", R"(The files share no metric.)", "bdrate-1"},
    {"no_common_sequence", "request", R"(`error_code`)", R"(The files share no sequence.)", "bdrate-1"},
    {"no_metric_scores", "request", R"(`error_code`)", R"(No file has scores of the metric.)", "target-1"},
    {"no_sequence", "request", R"(`error_code`)", R"(No encode is of `--sequence`.)", "target-1"},
    {"run_unreadable", "input", R"(`error_code`)", R"(A run cannot be read.)", "diff-1"},
    {"too_few_encodes", "", R"(`why_code`)", R"(A sequence with no answer: fewer than two encodes.)", "target-1"},
    {"tied_scores", "", R"(`why_code`)", R"(A sequence with no answer: its encodes' scores are not all different.)", "target-1"},
    {"bad_number", "", R"(`why_code`)", R"(A sequence with no answer: a rate or setting that cannot be used (not above 0 where its scale is logarithmic), or a number that is not finite.)", "target-1"},
};

// Both, the table's first.
const std::vector<CodeFact>& all_codes() {
    static const std::vector<CodeFact> all = [] {
        std::vector<CodeFact> both(std::begin(table_codes), std::end(table_codes));
        both.insert(both.end(), std::begin(other_codes), std::end(other_codes));
        return both;
    }();
    return all;
}

// docs/RESULTS_JSON.md's table of the JSON documents, row for row and cell for cell (describe_test holds them
// to it): each one's format, what writes it, and its schema.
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

// The words between backticks in `text`: "`error_code`, `metric_status`" gives both keys.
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

// The document formats `in` lists ("2, bitrate-1"): 2, the results', as the number it is.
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

// Each command's one-line summary, as the top help lists it ("    compare   calculate metrics ...", its
// text wrapped onto lines indented further).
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
            break;  // the list has ended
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
    // The usage: its lines up to the first blank one.
    for (; at < lines.size() && !python_strip(lines[at]).empty(); ++at) {
        facts.usage += (facts.usage.empty() ? "" : "\n") + lines[at];
    }
    enum class Section { description, arguments, other } section = Section::description;
    for (; at < lines.size(); ++at) {
        const std::string& line = lines[at];
        const std::string_view text = python_strip(line);
        if (text.empty()) {
            if (section == Section::description && !facts.description.empty()) {
                section = Section::other;  // the description is its first paragraph
            }
            continue;
        }
        if (line[0] != ' ') {
            if (line == "positional arguments:" || line == "options:") {
                section = Section::arguments;
            } else if (section == Section::description) {
                facts.description += (facts.description.empty() ? "" : " ") + std::string(text);
            } else {
                section = Section::other;  // examples, or a note after the options
            }
            continue;
        }
        if (section != Section::arguments) {
            continue;
        }
        if (line.starts_with("  ") && line.size() > 2 && line[2] != ' ') {
            // An entry: "  --json FILE           text", its invocation alone where it is too long for the column.
            const std::size_t gap = line.find("  ", 2);
            const std::string invocation = line.substr(2, gap == std::string::npos ? std::string::npos : gap - 2);
            HelpEntry entry;
            if (gap != std::string::npos) {
                entry.text = std::string(python_strip(line.substr(gap)));
            }
            // "-m, --metrics LIST": each form's first word an option string, the last form's rest its value.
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
    // What every command finds before its own exit_codes_order, in this order.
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
        for (const ArgumentFacts& argument : facts.arguments) {
            const HelpEntry* entry = nullptr;
            for (const HelpEntry& listed : help.entries) {
                if (std::find(listed.names.begin(), listed.names.end(), argument.names.front()) != listed.names.end()) {
                    entry = &listed;
                }
            }
            Json described{{"names", argument.names}, {"positional", argument.positional}};
            const std::string value = entry != nullptr ? entry->value : std::string();
            described["takes_value"] = argument.takes_value;
            // The value as -h shows it; none for a flag, a positional, and a hidden option, which -h does not show.
            described["value"] = argument.takes_value && !value.empty() ? Json(value) : Json(nullptr);
            // The words it takes: as its parser refuses others, or, for a positional, as its name lists them
            // ("{export,profiles,import}").
            Json choices = argument.choices.empty() ? Json(nullptr) : Json(argument.choices);
            const std::string& first = argument.names.front();
            if (argument.positional && first.size() > 2 && first.front() == '{' && first.back() == '}') {
                choices = Json::array();
                std::istringstream listed{first.substr(1, first.size() - 2)};
                for (std::string word; std::getline(listed, word, ',');) {
                    choices.push_back(word);
                }
            }
            described["choices"] = choices;
            described["many"] = argument.many;
            described["required"] = argument.required;
            described["repeatable"] = argument.repeatable;
            described["hidden"] = argument.hidden;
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
        // Which is given where more than one applies, as the code decides it; null where it gives only one.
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
        // "none", or "none: ..." where it has no schema of its own.
        const Json schema = std::string_view(fact.schema).starts_with("none") ? Json::array() : backticked(fact.schema);
        const std::string_view written(fact.written_by);
        document_list.push_back(Json{
            {"format", Json::parse(backticked(fact.format).front().get<std::string>())},
            // The commands that write it (not those that read it), and what writes it, as the table says.
            {"written_by", backticked(written.substr(0, written.find("read by")))},
            {"written_by_text", std::string(written)},
            {"schema", schema.empty() ? Json(nullptr) : Json("docs/schemas/" + schema.front().get<std::string>())}});
    }
    document["documents"] = std::move(document_list);
    return document;
}

int describe(const DescribeArguments& arguments) {
    const Json document = describe_json();
    if (!arguments.json_path || *arguments.json_path == "-") {
        return print_results(python_json_dumps(document) + "\n") ? exit_ok : exit_failed;
    }
    if (const std::optional<std::string> failure = write_json_file(python_path(*arguments.json_path), document)) {
        print_error("The JSON file could not be written: " + *failure);
        return exit_failed;
    }
    return exit_ok;
}

}  // namespace vml::cli

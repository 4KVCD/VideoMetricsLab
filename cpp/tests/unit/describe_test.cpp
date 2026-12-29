// describe says what the command line takes and gives: held here to the
// parsers it reads, the help text beside them, the codes in codes.h and
// docs/RESULTS_JSON.md, and the schemas in docs/schemas, so that none of
// them can change without the others.
#include "describe.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "common.h"
#include "compare_parts.h"
#include "exit_codes.h"
#include "rules.h"
#include "vml/metrics.h"

namespace vml::cli {
namespace {

const nlohmann::ordered_json& description() {
    static const auto value = describe_json();
    return value;
}

// A markdown table's rows after its heading row (the line starting with
// `heading`), each as its cells.
std::vector<std::vector<std::string>> table_rows(const std::string& doc, const std::string& heading) {
    std::istringstream lines(doc);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(lines, line) && !line.starts_with(heading)) {}
    while (std::getline(lines, line) && line.starts_with("| ")) {
        if (line.starts_with("| ---")) continue;
        if (line.back() == '\r') line.pop_back();
        auto rest = std::string_view(line).substr(2, line.size() - 4);
        auto& cells = rows.emplace_back();
        for (;;) {
            const auto next = rest.find(" | ");
            cells.emplace_back(rest.substr(0, next));
            if (next == std::string_view::npos) break;
            rest.remove_prefix(next + 3);
        }
    }
    return rows;
}

using Json = nlohmann::ordered_json;

const std::string& results_guide() {
    static const auto guide =
        read_whole_file(std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "RESULTS_JSON.md");
    return guide;
}

// Use the printed JSON key so the number 2 and the string "2" remain distinct.
std::map<std::string, const Json*> indexed(const Json& entries, const char* field) {
    std::map<std::string, const Json*> result;
    EXPECT_TRUE(entries.is_array());
    for (const auto& entry : entries) {
        const auto key = entry.at(field).dump();
        EXPECT_TRUE(result.emplace(key, &entry).second) << "Duplicate " << field << ' ' << key;
    }
    return result;
}

Json quoted_names(const std::string& text) {
    static const std::regex name("`([^`]+)`");
    Json names = Json::array();
    for (std::sregex_iterator it(text.begin(), text.end(), name), end; it != end; ++it) names.push_back(it->str(1));
    return names;
}

std::string listed_names(const Json& names) {
    EXPECT_TRUE(names.is_array());
    std::string text;
    for (const auto& name : names) {
        if (name.is_string()) {
            const auto& item = name.get_ref<const std::string&>();
            EXPECT_FALSE(item.empty());
            EXPECT_EQ(item.find(','), std::string::npos);
        }
        if (!text.empty()) text += ", ";
        text += name.is_string() ? name.get<std::string>() : name.dump();
    }
    return text;
}

TEST(Describe, PublishedCodesAreUniqueAndMatchTheGuide) {
    const auto rows = table_rows(results_guide(), "| Code | Kind |");
    const auto codes = code_facts();
    const auto published = indexed(description().at("codes"), "code");
    ASSERT_EQ(rows.size(), code_table_rows());
    ASSERT_LE(rows.size(), codes.size());
    ASSERT_EQ(published.size(), codes.size());
    for (std::size_t index = 0; index < codes.size(); ++index) {
        const auto& code = codes[index];
        SCOPED_TRACE(std::string(code.code));
        if (index < rows.size()) {
            EXPECT_EQ(rows[index], (std::vector<std::string>{"`" + std::string(code.code) + "`", std::string(code.kind),
                                                             std::string(code.where), std::string(code.meaning)}));
        }
        const auto key = Json(std::string(code.code)).dump();
        ASSERT_TRUE(published.contains(key));
        const auto& entry = *published.at(key);
        EXPECT_EQ(entry.at("meaning"), std::string(code.meaning));
        EXPECT_EQ(entry.at("where"), quoted_names(std::string(code.where)));
        EXPECT_EQ(listed_names(entry.at("kinds")), code.kind);
        EXPECT_EQ(listed_names(entry.at("in")), code.in);
    }
}

TEST(Describe, DocumentsAreTheResultsFilesTableAndEverySchema) {
    const auto rows = table_rows(results_guide(), "| `format` | The file |");
    const auto documents = document_facts();
    const auto published = indexed(description().at("documents"), "format");
    ASSERT_EQ(rows.size(), documents.size());
    ASSERT_EQ(published.size(), documents.size());
    std::set<std::string> named;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 4u);
        const auto& row = rows[index];
        SCOPED_TRACE(row[0]);
        EXPECT_EQ(documents[index].format, row[0]);
        EXPECT_EQ(documents[index].written_by, row[2]);
        EXPECT_EQ(documents[index].schema, row[3]);
        const auto format = row[0].substr(1, row[0].size() - 2);
        ASSERT_TRUE(published.contains(format));
        const auto& document = *published.at(format);
        EXPECT_EQ(document.at("written_by_text"), row[2]);
        EXPECT_EQ(document.at("written_by"), quoted_names(row[2].substr(0, row[2].find(", read by "))));
        if (row[3].starts_with("none")) {
            EXPECT_TRUE(document.at("schema").is_null());
            continue;
        }
        const auto name = row[3].substr(1, row[3].size() - 2);
        EXPECT_EQ(document.at("schema"), "docs/schemas/" + name);
        named.insert(name);
        const auto loaded = nlohmann::json::parse(read_whole_file(std::filesystem::path(VML_SCHEMA_DIR) / name));
        // Its format's const: at the top, or in its document's definition (results', which may also be a batch).
        const nlohmann::json::json_pointer top("/properties/format/const");
        const nlohmann::json::json_pointer defined("/$defs/document/properties/format/const");
        ASSERT_TRUE(loaded.contains(top) || loaded.contains(defined)) << name;
        EXPECT_EQ(loaded.contains(top) ? loaded[top] : loaded[defined], document.at("format")) << name;
    }
    std::set<std::string> on_disk;
    for (const auto& entry : std::filesystem::directory_iterator(VML_SCHEMA_DIR)) {
        on_disk.insert(entry.path().filename().string());
    }
    EXPECT_EQ(named, on_disk);
    // Each code's documents are among them.
    for (const auto& code : description().at("codes")) {
        for (const auto& format : code.at("in")) {
            EXPECT_TRUE(published.contains(format.dump())) << code.at("code") << " in " << format;
        }
    }
}

void check_metric_list(std::string text) {
    std::multiset<std::string> keys, printed;
    for (const auto& metric : metrics()) if (!metric.is_plane()) keys.emplace(metric.key);
    const auto start = text.find(':');
    ASSERT_NE(start, std::string::npos);
    text.erase(0, start + 1);
    text.resize(std::min(text.size(), text.find(';')));
    std::ranges::replace(text, ',', ' ');
    std::istringstream words(text);
    for (std::string key; words >> key;) printed.insert(key);
    EXPECT_EQ(printed, keys);
}

void check_compare_help(const std::string& compare, const HelpFacts& help) {
    EXPECT_EQ(parse_arguments({"compare", "--subsample", "7", "--help"}).print_and_exit, compare);
    EXPECT_NE(compare.find("--source-offset, --source-lead OFFSET"), std::string::npos);
    EXPECT_NE(compare.find("--color, --colour {"), std::string::npos);
    const CompareArguments plain = parse_arguments({"compare", "r.mkv", "t.mkv"}).compare;
    EXPECT_NE(compare.find("resampling filter (default: " + plain.scaler + ")"), std::string::npos);
    const std::vector<std::string> from_settings = options_from_settings(plain, true);
    std::set<std::string> written;
    for (const auto& [option, value] : output_files(plain)) {
        written.insert(option);
    }
    const std::set<std::string> read{"--batch", "--list", "--settings"};
    const std::regex says_so("default: [^)]*the app's");
    for (const HelpEntry& entry : help.entries) {
        for (const std::string& option : entry.names) {  // several options may share an entry
            if (option.starts_with("--") && std::regex_search(entry.text, says_so)) {
                EXPECT_EQ(std::ranges::count(from_settings, option), 1) << option << ": not in options_from_settings";
            }
            if (entry.value == "FILE" && !read.contains(option)) {
                EXPECT_TRUE(written.contains(option)) << option << ": not in output_files";
            }
        }
    }
}

void check_rules(const std::string& name, const Json& published, const std::set<std::string>& names,
                 const std::set<std::string>& actions) {
    const auto rules = rules_of(name);
    ASSERT_EQ(published.size(), rules.size());
    for (std::size_t at = 0; at < rules.size(); ++at) {
        const auto& rule = rules[at];
        const auto& given = published.at(at);
        SCOPED_TRACE(rule.message);
        EXPECT_EQ(given.at("kind"), std::string(rule_kind_name(rule.kind)));
        EXPECT_EQ(given.at("message"), std::string(rule.message));
        if (!rule.value_pattern.empty()) {
            EXPECT_NO_THROW(std::regex(std::string(rule.value_pattern)));
        }
        const auto nullable = [](std::string_view word) {
            return word.empty() ? Json(nullptr) : Json(std::string(word));
        };
        EXPECT_EQ(given.at("value_pattern"), nullable(rule.value_pattern));
        EXPECT_EQ(given.at("value"), nullable(rule.value));
        const auto check = [&](const char* field, const auto& expected, const auto& allowed) {
            const std::vector<std::string> words(expected.begin(), expected.end());
            EXPECT_EQ(given.at(field), Json(words)) << field;
            for (const auto& word : words) EXPECT_TRUE(allowed.contains(word)) << word;
        };
        check("arguments", rule.arguments, names);
        check("options", rule.options, names);
        check("actions", rule.actions, actions);
        EXPECT_EQ(rule.kind == RuleKind::count, rule.min >= 0 || rule.max >= 0) << name << ": " << rule.message;
        if (rule.kind == RuleKind::required_unless) {  // its message is the one argparse words, named alone
            EXPECT_EQ(rule.message, "the following arguments are required: " + std::string(rule.arguments.front()));
        }
    }
}

TEST(Describe, MetricGroupsMatchTheParserAndAllFollowsTheRegistry) {
    const auto& groups = description().at("metric_groups");
    std::vector<std::string> all;
    for (const auto& metric : metrics()) {
        if (!metric.is_plane() && metric.key != "vmaf_hdr") all.emplace_back(metric.key);
    }
    EXPECT_EQ(groups.at("all"), Json(all));
    for (const auto* name : {"all", "fast", "perceptual", "hdr", "comprehensive"}) {
        SCOPED_TRACE(name);
        const auto parsed = parse_arguments({"compare", "r", "t", "-m", name});
        ASSERT_TRUE(parsed.compare.metrics);
        EXPECT_EQ(groups.at(name), Json(*parsed.compare.metrics));
    }
}

// A help entry may group several parser options. Every visible alias must point to its own option's entry.
void check_arguments(const std::string& name, const CommandFacts& facts, const Json& command) {
    const auto help = read_help(facts.help);
    EXPECT_FALSE(help.usage.empty());
    EXPECT_FALSE(help.description.empty());
    EXPECT_EQ(facts.help.find("@names:"), std::string::npos);
    EXPECT_EQ(facts.help.find("@use:"), std::string::npos);

    std::map<std::string, const HelpEntry*> listed;
    for (const auto& entry : help.entries) {
        for (const auto& alias : entry.names) {
            EXPECT_TRUE(listed.emplace(alias, &entry).second) << alias << " listed twice";
        }
    }
    EXPECT_EQ(command.at("usage"), help.usage);
    EXPECT_EQ(command.at("description"), help.description);
    if (name == "compare") check_compare_help(facts.help, help);
    if (name == "target") {
        const Arguments defaults;
        EXPECT_NE(facts.help.find(defaults.target.by + " (default)"), std::string::npos);
        EXPECT_NE(facts.help.find(defaults.target.stat + " (default)"), std::string::npos);
    }
    if (name == "compare" || name == "bdrate" || name == "target") {
        const auto* flag = name == "target" ? "--metric" : "-m";
        ASSERT_TRUE(listed.contains(flag)) << flag;
        check_metric_list(listed.at(flag)->text);
    }

    bool takes_more = false, found_stat = false;
    const auto& arguments = command.at("arguments");
    ASSERT_EQ(arguments.size(), facts.arguments.size());
    std::set<std::string> names, actions;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const auto& arg = facts.arguments[i];
        const auto& printed = arguments.at(i);
        const auto& key = arg.names.front();
        SCOPED_TRACE(key);
        names.insert(key);
        if (key == "--stat") found_stat = !arg.choices.empty();
        EXPECT_EQ(printed.at("names"), Json(arg.names));
        if (name == "compare" && key == "-m") {
            EXPECT_EQ(printed.at("implies").at("select"), "--interactive");
        }
        EXPECT_EQ(printed.at("positional"), arg.positional);
        EXPECT_EQ(printed.at("choices"), arg.choices.empty() ? Json(nullptr) : Json(arg.choices));
        if (arg.positional && key.starts_with('{')) actions.insert(arg.choices.begin(), arg.choices.end());
        const auto& value = printed.at("value");
        if (value.is_string() && value.get_ref<const std::string&>().starts_with('{')) {
            const auto text = value.get<std::string>();
            std::istringstream choices(text.substr(1, text.size() - 2));
            std::vector<std::string> words;
            for (std::string word; std::getline(choices, word, ',');) words.push_back(word);
            EXPECT_EQ(printed.at("choices"), Json(words));
        }
        takes_more |= arg.nargs == argparse::Nargs::one_or_more;
        if (arg.hidden) continue;
        ASSERT_TRUE(listed.contains(key));
        const auto* entry = listed.at(key);
        EXPECT_FALSE(entry->text.empty());
        EXPECT_EQ(printed.at("help"), entry->text);
        if (!arg.positional) {
            EXPECT_EQ(!entry->value.empty(), arg.takes_value());
        }
        for (const auto& alias : arg.names) {
            EXPECT_EQ(listed[alias], entry) << alias;
            listed.erase(alias);
        }
    }
    // A repeatable positional can document an extra operand, e.g. settings' FILE [NAME ...].
    for (const auto& [alias, entry] : listed) {
        EXPECT_TRUE(takes_more && !alias.starts_with('-') && alias == entry->names.front()) << alias;
    }
    if (name == "target") {
        EXPECT_TRUE(found_stat) << "missing target --stat";
    }
    check_rules(name, command.at("rules"), names, actions);
}

// Check every published exit code against the guide, allowing help to wrap lines.
TEST(Describe, CommandsMatchTheirParsersHelpAndGuide) {
    const auto guide = read_whole_file(std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "USER_GUIDE.md");
    const auto rows = table_rows(guide, "| Command | Code | When |");
    const auto orders = table_rows(guide, "| Command | Where more than one applies |");
    const auto& described = description();
    EXPECT_NE(guide.find(exit_codes_order_before), std::string::npos);
    EXPECT_LT(exit_codes_order_before.find("(2:"), exit_codes_order_before.find("--settings"));
    EXPECT_EQ(described.at("exit_codes_order_before"), std::string(exit_codes_order_before));

    const auto& commands = described.at("commands");
    for (const auto* required : {"compare", "bdrate", "target"}) {
        EXPECT_NE(std::ranges::find(command_names(), required), command_names().end()) << required;
    }
    ASSERT_EQ(commands.size(), command_names().size());
    const std::regex spaces(R"(\s+)");
    ASSERT_EQ(exit_codes().size(), command_names().size());
    std::size_t row = 0, order = 0;
    for (std::size_t index = 0; index < command_names().size(); ++index) {
        const auto& name = command_names()[index];
        SCOPED_TRACE(name);
        const auto& codes = exit_codes()[index];
        const auto& command = commands.at(index);
        EXPECT_EQ(command.at("name"), name);
        EXPECT_TRUE(command.at("summary").is_string());
        const auto facts = command_facts(name);
        check_arguments(name, facts, command);

        EXPECT_EQ(codes.command, name);
        auto published = Json::array();
        std::string expected = "exit codes:";
        int previous = -1;
        for (const auto& fact : codes.codes) {
            ASSERT_LT(row, rows.size());
            EXPECT_EQ(rows[row++], (std::vector<std::string>{"`" + name + "`", std::to_string(fact.code),
                                                              std::string(fact.when)}));
            published.push_back({{"code", fact.code}, {"when", std::string(fact.when)}});
            EXPECT_GT(fact.code, previous);
            previous = fact.code;
            expected += " " + std::to_string(fact.code) + " " + std::string(fact.when);
        }
        EXPECT_EQ(command.at("exit_codes"), published);
        EXPECT_EQ(command.at("exit_codes_order"), codes.first.empty() ? Json(nullptr) : Json(codes.first));
        expected += " An error it does not expect is 1 (\"Error: ...\").";
        if (!codes.first.empty()) {
            ASSERT_LT(order, orders.size());
            EXPECT_EQ(orders[order++], (std::vector<std::string>{"`" + name + "`", std::string(codes.first)}));
            expected += " Where more than one applies: " + std::string(codes.first) + ".";
        }
        const auto& help = facts.help;
        const auto at = help.find("\n\nexit codes:");
        ASSERT_NE(at, std::string::npos);
        EXPECT_EQ(help.find("exit codes:"), help.rfind("exit codes:"));
        auto footer = help.substr(at + 2);
        if (auto examples = footer.find("\nexamples:"); examples != std::string::npos) footer.resize(examples);
        EXPECT_TRUE(footer.ends_with('\n'));
        EXPECT_EQ(std::regex_replace(footer, spaces, " "), expected + " ");
    }
    EXPECT_EQ(row, rows.size());
    EXPECT_EQ(order, orders.size());
}

// Help read back: an entry whose text starts on the next line, two forms
// of one option, choices, and exit codes after the options.
TEST(Describe, HelpIsReadBackAsArgparseLaysItOut) {
    const HelpFacts help = read_help(
        "usage: prog x [-h]\n"
        "              [--y {a,b}]\n"
        "\n"
        "Does x, as\n"
        "described.\n"
        "\n"
        "positional arguments:\n"
        "  VIDEO                 a video\n"
        "\n"
        "options:\n"
        "  -h, --help            show this help message and exit\n"
        "  --align-whole-video {on,off}\n"
        "                        on: read whole;\n"
        "                        off: not\n"
        "  -m, --metrics LIST    which\n"
        "\n"
        "exit codes: 0 done, 1 not,\n"
        "2 a wrong command.\n");
    EXPECT_EQ(help.usage, "usage: prog x [-h]\n              [--y {a,b}]");
    EXPECT_EQ(help.description, "Does x, as described.");
    ASSERT_EQ(help.entries.size(), 4u);
    EXPECT_EQ(help.entries[0].names, std::vector<std::string>{"VIDEO"});
    EXPECT_EQ(help.entries[1].names, (std::vector<std::string>{"-h", "--help"}));
    EXPECT_EQ(help.entries[2].value, "{on,off}");
    EXPECT_EQ(help.entries[2].text, "on: read whole; off: not");
    EXPECT_EQ(help.entries[3].names, (std::vector<std::string>{"-m", "--metrics"}));
    EXPECT_EQ(help.entries[3].value, "LIST");
}

}  // namespace
}  // namespace vml::cli

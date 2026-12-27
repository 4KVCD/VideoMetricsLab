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
#include <span>
#include <sstream>
#include <string>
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
    bool in_table = false;
    for (std::string line; std::getline(lines, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.starts_with(heading)) {
            in_table = true;
            continue;
        }
        if (in_table && line.starts_with("| ---")) {
            continue;
        }
        if (!in_table) {
            continue;
        }
        if (!line.starts_with("| ")) {
            break;
        }
        const std::string inner = line.substr(2, line.size() - 4);  // between "| " and " |"
        std::vector<std::string> cells;
        for (std::size_t at = 0;;) {
            const std::size_t next = inner.find(" | ", at);
            cells.push_back(inner.substr(at, next == std::string::npos ? std::string::npos : next - at));
            if (next == std::string::npos) {
                break;
            }
            at = next + 3;
        }
        rows.push_back(cells);
    }
    return rows;
}

// Each command's parser and its help list the same arguments: each option's
// strings in one entry (which may list several options alike: --cambi-on,
// --ciede2000-on and --ms-ssim-on), a value shown exactly where the parser
// takes one, and help text for each; and no name in the help that the
// parser does not read.
TEST(Describe, EachCommandsHelpListsWhatItsParserReads) {
    for (const auto& name : command_names()) {
        SCOPED_TRACE(name);
        const auto facts = command_facts(name);
        const auto help = read_help(facts.help);
        EXPECT_FALSE(help.usage.empty());
        EXPECT_FALSE(help.description.empty());
        EXPECT_EQ(facts.help.find("@names:"), std::string::npos);
        EXPECT_EQ(facts.help.find("@use:"), std::string::npos);

        std::map<std::string, const HelpEntry*> listed;
        for (const auto& entry : help.entries) {
            for (const auto& alias : entry.names) listed[alias] = &entry;
        }
        bool takes_more = false;
        for (const auto& argument : facts.arguments) {
            takes_more |= argument.nargs == argparse::Nargs::one_or_more;
            if (argument.hidden) continue;
            SCOPED_TRACE(argument.names.front());
            ASSERT_TRUE(listed.contains(argument.names.front()));
            const auto* entry = listed.at(argument.names.front());
            EXPECT_FALSE(entry->text.empty());
            if (!argument.positional) {
                EXPECT_EQ(!entry->value.empty(), argument.takes_value());
            }
            for (const auto& alias : argument.names) {
                EXPECT_EQ(listed[alias], entry) << alias;
                listed.erase(alias);
            }
        }
        // A repeatable positional can document an extra operand, e.g. settings' FILE [NAME ...].
        for (const auto& [alias, entry] : listed) {
            EXPECT_TRUE(takes_more && !alias.starts_with('-') && alias == entry->names.front()) << alias;
        }
    }
}

TEST(Describe, HelpListsEveryNonPlaneMetricExactlyOnce) {
    std::multiset<std::string> keys;
    for (const auto& metric : metrics()) if (!metric.is_plane()) keys.emplace(metric.key);
    for (const auto* command : {"compare", "bdrate", "target"}) {
        const auto help = read_help(command_facts(command).help);
        const auto* flag = std::string_view(command) == "target" ? "--metric" : "-m";
        const auto item = std::ranges::find_if(help.entries, [flag](const HelpEntry& entry) {
            return std::ranges::find(entry.names, flag) != entry.names.end();
        });
        ASSERT_NE(item, help.entries.end()) << command;
        const auto start = item->text.find(':');
        ASSERT_NE(start, std::string::npos);
        auto list = item->text.substr(start + 1);
        list.erase(std::min(list.size(), list.find(';')));
        std::ranges::replace(list, ',', ' ');
        std::istringstream words(list);
        std::multiset<std::string> printed;
        for (std::string key; words >> key;) printed.insert(key);
        EXPECT_EQ(printed, keys) << command;
    }
}

TEST(Describe, HelpRendersParserDefaultsAndAliases) {
    const Arguments defaults;
    const auto compare = command_facts("compare").help;
    EXPECT_EQ(parse_arguments({"compare", "--subsample", "7", "--help"}).print_and_exit, compare);
    EXPECT_NE(compare.find("resampling filter (default: " + defaults.compare.scaler + ")"), std::string::npos);
    EXPECT_NE(compare.find("--source-offset, --source-lead OFFSET"), std::string::npos);
    EXPECT_NE(compare.find("--color, --colour {"), std::string::npos);
    const auto target = command_facts("target").help;
    EXPECT_NE(target.find(defaults.target.by + " (default)"), std::string::npos);
    EXPECT_NE(target.find(defaults.target.stat + " (default)"), std::string::npos);
}

// Compare the documented rows with what the CLI actually publishes.
TEST(Describe, PublishedCodesAreUniqueAndMatchTheGuide) {
    const auto guide = std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "RESULTS_JSON.md";
    const auto rows = table_rows(read_whole_file(guide), "| Code | Kind |");
    const std::span<const CodeFact> codes = code_facts();
    ASSERT_EQ(rows.size(), code_table_rows());
    ASSERT_LE(rows.size(), codes.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const auto& code = codes[index];
        EXPECT_EQ(rows[index], (std::vector<std::string>{"`" + std::string(code.code) + "`", std::string(code.kind),
                                                         std::string(code.where), std::string(code.meaning)}));
    }
    const auto& published = description().at("codes");
    ASSERT_EQ(published.size(), codes.size());
    std::set<std::string> seen;
    for (const auto& entry : published) {
        const auto key = entry.at("code").get<std::string>();
        EXPECT_TRUE(seen.insert(key).second) << key << " twice";
    }
    for (const auto& code : codes) EXPECT_TRUE(seen.contains(std::string(code.code))) << code.code;
}

// The documents: RESULTS_JSON.md's table of them, row for row (format,
// what writes it, schema); every schema in docs/schemas is one's, and holds
// its format.
TEST(Describe, DocumentsAreTheResultsFilesTableAndEverySchema) {
    const auto guide = std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "RESULTS_JSON.md";
    const auto rows = table_rows(read_whole_file(guide), "| `format` | The file |");
    const std::span<const DocumentFact> documents = document_facts();
    ASSERT_EQ(rows.size(), documents.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 4u);
        EXPECT_EQ(documents[index].format, rows[index][0]);
        EXPECT_EQ(documents[index].written_by, rows[index][2]) << rows[index][0];
        EXPECT_EQ(documents[index].schema, rows[index][3]) << rows[index][0];
    }
    const auto& described = description();
    std::set<std::string> named, formats;
    for (const auto& document : described["documents"]) {
        formats.insert(document.at("format").dump());
        if (document["schema"].is_null()) {
            continue;
        }
        const auto name = std::filesystem::path(document["schema"].get<std::string>()).filename();
        named.insert(name.string());
        const auto loaded = nlohmann::json::parse(read_whole_file(std::filesystem::path(VML_SCHEMA_DIR) / name));
        // Its format's const: at the top, or in its document's definition (results', which may also be a batch).
        const nlohmann::json::json_pointer top("/properties/format/const");
        const nlohmann::json::json_pointer defined("/$defs/document/properties/format/const");
        ASSERT_TRUE(loaded.contains(top) || loaded.contains(defined)) << name;
        EXPECT_EQ(loaded.contains(top) ? loaded[top] : loaded[defined], document["format"]) << name;
    }
    std::set<std::string> on_disk;
    for (const auto& entry : std::filesystem::directory_iterator(VML_SCHEMA_DIR)) {
        on_disk.insert(entry.path().filename().string());
    }
    EXPECT_EQ(named, on_disk);
    // Each code's documents are among them.
    for (const auto& code : described["codes"]) {
        for (const auto& format : code["in"]) {
            EXPECT_TRUE(formats.contains(format.dump())) << code["code"] << " in " << format;
        }
    }
}


// The lists of compare's options kept apart from its parser miss none: those
// the settings fill in, as the help says ("default: the app's"), and the
// files written, which must not be one of the files read.
TEST(Describe, ComparesListsOfItsOptionsMissNone) {
    const CompareArguments plain = parse_arguments({"compare", "r.mkv", "t.mkv"}).compare;
    const std::vector<std::string> from_settings = options_from_settings(plain, true);
    std::set<std::string> written;
    for (const auto& [option, value] : output_files(plain)) {
        written.insert(option);
    }
    const std::set<std::string> read{"--batch", "--list", "--settings"};
    const std::regex says_so("default: [^)]*the app's");
    for (const HelpEntry& entry : read_help(command_facts("compare").help).entries) {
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

// Check every published exit code against the guide, allowing help to wrap lines.
TEST(Describe, ExitCodesAreEachCommandsHelpAndTheGuides) {
    const auto guide = read_whole_file(std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "USER_GUIDE.md");
    const auto rows = table_rows(guide, "| Command | Code | When |");
    const auto orders = table_rows(guide, "| Command | Where more than one applies |");
    const auto& described = description();
    EXPECT_NE(guide.find(exit_codes_order_before), std::string::npos);
    EXPECT_LT(exit_codes_order_before.find("(2:"), exit_codes_order_before.find("--settings"));
    EXPECT_EQ(described.at("exit_codes_order_before"), std::string(exit_codes_order_before));

    using Json = nlohmann::json;
    const std::regex spaces(R"(\s+)");
    ASSERT_EQ(exit_codes().size(), command_names().size());
    std::size_t row = 0, order = 0;
    for (std::size_t index = 0; index < command_names().size(); ++index) {
        const auto& name = command_names()[index];
        SCOPED_TRACE(name);
        const auto& codes = exit_codes()[index];
        const auto& command = described.at("commands").at(index);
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
        EXPECT_EQ(Json(command.at("exit_codes")), published);
        EXPECT_EQ(Json(command.at("exit_codes_order")), codes.first.empty() ? Json(nullptr) : Json(codes.first));
        expected += " An error it does not expect is 1 (\"Error: ...\").";
        if (!codes.first.empty()) {
            ASSERT_LT(order, orders.size());
            EXPECT_EQ(orders[order++], (std::vector<std::string>{"`" + name + "`", std::string(codes.first)}));
            expected += " Where more than one applies: " + std::string(codes.first) + ".";
        }
        const auto help = command_facts(name).help;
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

// Check the command and rule descriptions against the parser, including the order of aliases and choices.
TEST(Describe, CommandsPublishTheirArgumentsChoicesAndRules) {
    using Json = nlohmann::ordered_json;
    const auto& commands = description().at("commands");
    ASSERT_EQ(commands.size(), command_names().size());
    bool found_stat = false;
    for (std::size_t index = 0; index < commands.size(); ++index) {
        const auto& name = command_names()[index];
        SCOPED_TRACE(name);
        const auto& command = commands.at(index);
        EXPECT_EQ(command.at("name"), name);
        EXPECT_TRUE(command.at("summary").is_string());
        const auto facts = command_facts(name);
        const auto& arguments = command.at("arguments");
        ASSERT_EQ(arguments.size(), facts.arguments.size());
        std::set<std::string> names, actions;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const auto& arg = facts.arguments[i];
            const auto& printed = arguments.at(i);
            const auto& key = arg.names.front();
            SCOPED_TRACE(key);
            names.insert(key);
            EXPECT_EQ(printed.at("names"), Json(arg.names));
            EXPECT_EQ(printed.at("positional"), arg.positional);
            EXPECT_EQ(printed.at("choices"), arg.choices.empty() ? Json(nullptr) : Json(arg.choices));
            if (name == "target" && key == "--stat") found_stat = !arg.choices.empty();
            if (arg.positional && key.starts_with('{')) actions.insert(arg.choices.begin(), arg.choices.end());
            const auto& value = printed.at("value");
            if (value.is_string() && value.get_ref<const std::string&>().starts_with('{')) {
                const auto text = value.get<std::string>();
                std::istringstream choices(text.substr(1, text.size() - 2));
                std::vector<std::string> words;
                for (std::string word; std::getline(choices, word, ',');) words.push_back(word);
                EXPECT_EQ(printed.at("choices"), Json(words));
            }
        }
        const auto rules = rules_of(name);
        ASSERT_EQ(command.at("rules").size(), rules.size());
        for (std::size_t at = 0; at < rules.size(); ++at) {
            const auto& rule = rules[at];
            const auto& given = command.at("rules").at(at);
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
    EXPECT_TRUE(found_stat) << "missing target --stat";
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

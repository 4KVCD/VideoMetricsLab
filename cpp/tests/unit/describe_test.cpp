// describe says what the command line takes and gives: held here to the
// parsers it reads, the help text beside them, the codes in codes.h and
// docs/RESULTS_JSON.md, and the schemas in docs/schemas, so that none of
// them can change without the others.
#include "describe.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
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

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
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
    for (const std::string& name : command_names()) {
        const CommandFacts facts = command_facts(name);
        const HelpFacts help = read_help(facts.help);
        ASSERT_FALSE(help.usage.empty()) << name;
        EXPECT_FALSE(help.description.empty()) << name;
        std::set<std::string> listed;
        for (const HelpEntry& entry : help.entries) {
            listed.insert(entry.names.begin(), entry.names.end());
        }
        std::set<std::string> read;
        for (const argparse::Argument& argument : facts.arguments) {
            if (argument.hidden) {
                continue;  // left out of the help on purpose
            }
            read.insert(argument.names.begin(), argument.names.end());
            const HelpEntry* entry = nullptr;
            for (const HelpEntry& candidate : help.entries) {
                if (std::find(candidate.names.begin(), candidate.names.end(), argument.names.front()) !=
                    candidate.names.end()) {
                    entry = &candidate;
                }
            }
            ASSERT_NE(entry, nullptr) << name << " " << argument.names.front() << ": not in its help";
            for (const std::string& option : argument.names) {
                EXPECT_NE(std::find(entry->names.begin(), entry->names.end(), option), entry->names.end())
                    << name << " " << option << ": not in " << argument.names.front() << "'s entry";
            }
            if (!argument.positional) {
                EXPECT_EQ(!entry->value.empty(), argument.takes_value()) << name << " " << argument.names.front();
            }
            EXPECT_FALSE(entry->text.empty()) << name << " " << argument.names.front();
        }
        // A positional the help names apart that a list before it takes (settings' FILE [NAME ...], read as one).
        const bool takes_more =
            std::any_of(facts.arguments.begin(), facts.arguments.end(), [](const argparse::Argument& argument) {
                return argument.nargs == argparse::Nargs::one_or_more;
            });
        for (const HelpEntry& entry : help.entries) {
            if (takes_more && !entry.names.front().starts_with('-') && !read.contains(entry.names.front())) {
                listed.erase(entry.names.front());
            }
        }
        EXPECT_EQ(listed, read) << name;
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
    for (const auto& name : command_names()) {
        const auto help = command_facts(name).help;
        EXPECT_EQ(help.find("@names:"), std::string::npos) << name;
        EXPECT_EQ(help.find("@use:"), std::string::npos) << name;
    }
}

// Compare the documented rows with what the CLI actually publishes.
TEST(Describe, PublishedCodesAreUniqueAndMatchTheGuide) {
    const std::filesystem::path root = std::filesystem::path(VML_SOURCE_DIR).parent_path();
    const std::vector<std::vector<std::string>> rows =
        table_rows(read_file(root / "docs" / "RESULTS_JSON.md"), "| Code | Kind |");
    const std::span<const CodeFact> codes = code_facts();
    ASSERT_EQ(rows.size(), code_table_rows());
    ASSERT_LE(rows.size(), codes.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 4u);
        EXPECT_EQ("`" + std::string(codes[index].code) + "`", rows[index][0]);
        EXPECT_EQ(codes[index].kind, rows[index][1]) << codes[index].code;
        EXPECT_EQ(codes[index].where, rows[index][2]) << codes[index].code;
        EXPECT_EQ(codes[index].meaning, rows[index][3]) << codes[index].code;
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
    const std::filesystem::path root = std::filesystem::path(VML_SOURCE_DIR).parent_path();
    const std::vector<std::vector<std::string>> rows =
        table_rows(read_file(root / "docs" / "RESULTS_JSON.md"), "| `format` | The file |");
    const std::span<const DocumentFact> documents = document_facts();
    ASSERT_EQ(rows.size(), documents.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 4u);
        EXPECT_EQ(documents[index].format, rows[index][0]);
        EXPECT_EQ(documents[index].written_by, rows[index][2]) << rows[index][0];
        EXPECT_EQ(documents[index].schema, rows[index][3]) << rows[index][0];
    }
    const auto& described = description();
    std::set<std::string> named;
    for (const auto& document : described["documents"]) {
        if (document["schema"].is_null()) {
            continue;
        }
        const std::string schema = document["schema"];
        named.insert(std::filesystem::path(schema).filename().string());
        const std::filesystem::path file = std::filesystem::path(VML_SCHEMA_DIR) / std::filesystem::path(schema).filename();
        ASSERT_TRUE(std::filesystem::exists(file)) << schema;
        const nlohmann::json loaded = nlohmann::json::parse(read_file(file));
        // Its format's const: at the top, or in its document's definition (results', which may also be a batch).
        const nlohmann::json::json_pointer top("/properties/format/const");
        const nlohmann::json::json_pointer defined("/$defs/document/properties/format/const");
        ASSERT_TRUE(loaded.contains(top) || loaded.contains(defined)) << schema;
        EXPECT_EQ(loaded.contains(top) ? loaded[top] : loaded[defined], document["format"]) << schema;
    }
    std::set<std::string> on_disk;
    for (const auto& entry : std::filesystem::directory_iterator(VML_SCHEMA_DIR)) {
        on_disk.insert(entry.path().filename().string());
    }
    EXPECT_EQ(named, on_disk);
    // Each code's documents are among them.
    std::set<std::string> formats;
    for (const auto& document : described["documents"]) {
        formats.insert(document["format"].dump());
    }
    for (const auto& code : described["codes"]) {
        for (const auto& format : code["in"]) {
            EXPECT_TRUE(formats.contains(format.dump())) << code["code"] << " in " << format;
        }
    }
}

// Each command in the top help's order with its summary; and each option's
// words, where its help lists them in braces, are the ones its parser takes.
TEST(Describe, CommandsHaveTheirSummariesAndTheirParsersChoices) {
    const auto& described = description();
    ASSERT_EQ(described["commands"].size(), command_names().size());
    bool found_stat = false;
    for (std::size_t index = 0; index < command_names().size(); ++index) {
        const auto& command = described["commands"][index];
        EXPECT_EQ(command["name"], command_names()[index]);
        EXPECT_TRUE(command["summary"].is_string()) << command["name"];
        for (const auto& argument : command["arguments"]) {
            if (command["name"] == "target" && argument["names"][0] == "--stat") {
                EXPECT_TRUE(argument["choices"].is_array() && !argument["choices"].empty());
                found_stat = true;
            }
            if (argument["value"].is_string()) {
                const std::string value = argument["value"];
                if (value.starts_with('{')) {
                    std::vector<std::string> words;
                    std::istringstream listed(value.substr(1, value.size() - 2));
                    for (std::string word; std::getline(listed, word, ',');) {
                        words.push_back(word);
                    }
                    EXPECT_EQ(argument["choices"], nlohmann::ordered_json(words)) << command["name"] << " "
                                                                                  << argument["names"][0];
                }
            }
        }
    }
    EXPECT_TRUE(found_stat) << "missing target --stat";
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
    const auto guide = read_file(std::filesystem::path(VML_SOURCE_DIR).parent_path() / "docs" / "USER_GUIDE.md");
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

// Each published rule names its command's arguments and actions. The CLI tests exercise the rules.
TEST(Describe, RulesNameTheirParsersArgumentsAndAreChecked) {
    const auto& described = description();
    for (const auto& command : described["commands"]) {
        const std::string name = command["name"];
        std::set<std::string> names;
        std::set<std::string> actions;
        for (const auto& argument : command["arguments"]) {
            names.insert(argument["names"][0].get<std::string>());
            if (argument["positional"] && argument["names"][0].get<std::string>().starts_with("{")) {
                for (const auto& word : argument["choices"]) {
                    actions.insert(word.get<std::string>());
                }
            }
        }
        const std::span<const ArgumentRule> rules = rules_of(name);
        ASSERT_EQ(command["rules"].size(), rules.size()) << name;
        for (std::size_t at = 0; at < rules.size(); ++at) {
            const ArgumentRule& rule = rules[at];
            const auto& given = command["rules"][at];
            EXPECT_EQ(given["kind"], std::string(rule_kind_name(rule.kind)));
            EXPECT_EQ(given["message"], std::string(rule.message));
            if (!rule.value_pattern.empty()) {  // a pattern that does not compile would throw while parsing
                EXPECT_NO_THROW(std::regex(std::string(rule.value_pattern))) << name << ": " << rule.message;
            }
            EXPECT_EQ(given["value_pattern"], rule.value_pattern.empty() ? nlohmann::ordered_json(nullptr)
                                                                         : nlohmann::ordered_json(rule.value_pattern));
            ASSERT_EQ(given["arguments"].size(), rule.arguments.size());
            for (const std::string_view argument : rule.arguments) {
                EXPECT_TRUE(names.contains(std::string(argument))) << name << ": " << argument;
            }
            for (const std::string_view option : rule.options) {
                EXPECT_TRUE(names.contains(std::string(option))) << name << ": " << option;
            }
            for (const std::string_view action : rule.actions) {
                EXPECT_TRUE(actions.contains(std::string(action))) << name << ": " << action;
            }
            EXPECT_EQ(rule.kind == RuleKind::count, rule.min >= 0 || rule.max >= 0) << name << ": " << rule.message;
            if (rule.kind == RuleKind::required_unless) {  // its message is the one argparse words, named alone
                EXPECT_EQ(rule.message, "the following arguments are required: " + std::string(rule.arguments.front()));
            }
        }
    }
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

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

// The codes: docs/RESULTS_JSON.md's table, row for row and cell for cell,
// then every other code in codes.h and core's, none twice.
TEST(Describe, CodesAreTheResultsFilesAndEveryOne) {
    const std::filesystem::path root = std::filesystem::path(VML_SOURCE_DIR).parent_path();
    const std::vector<std::vector<std::string>> rows =
        table_rows(read_file(root / "docs" / "RESULTS_JSON.md"), "| Code | Kind |");
    const std::span<const CodeFact> codes = code_facts();
    ASSERT_EQ(rows.size(), code_table_rows());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 4u);
        EXPECT_EQ("`" + std::string(codes[index].code) + "`", rows[index][0]);
        EXPECT_EQ(codes[index].kind, rows[index][1]) << codes[index].code;
        EXPECT_EQ(codes[index].where, rows[index][2]) << codes[index].code;
        EXPECT_EQ(codes[index].meaning, rows[index][3]) << codes[index].code;
    }
    std::set<std::string> described;
    for (const CodeFact& code : codes) {
        EXPECT_TRUE(described.insert(std::string(code.code)).second) << code.code << " twice";
    }
    // Every code codes.h defines: `inline constexpr const char* name = "word";`.
    const std::string header = read_file(std::filesystem::path(VML_SOURCE_DIR) / "cli" / "codes.h");
    const std::regex defined(R"re(= "([a-z_0-9]+)";)re");
    int found = 0;
    for (auto match = std::sregex_iterator(header.begin(), header.end(), defined); match != std::sregex_iterator();
         ++match) {
        ++found;
        EXPECT_TRUE(described.contains((*match)[1].str())) << (*match)[1].str() << " is not described";
    }
    EXPECT_GT(found, 30);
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
    const nlohmann::ordered_json described = describe_json();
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
    const nlohmann::ordered_json described = describe_json();
    ASSERT_EQ(described["commands"].size(), command_names().size());
    for (std::size_t index = 0; index < command_names().size(); ++index) {
        const auto& command = described["commands"][index];
        EXPECT_EQ(command["name"], command_names()[index]);
        EXPECT_TRUE(command["summary"].is_string()) << command["name"];
        for (const auto& argument : command["arguments"]) {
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
    // Words the parser takes that the help does not list in braces: target's --stat, for one.
    for (const auto& command : described["commands"]) {
        if (command["name"] == "target") {
            for (const auto& argument : command["arguments"]) {
                if (argument["names"][0] == "--stat") {
                    EXPECT_TRUE(argument["choices"].is_array());
                }
            }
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

// Each command's exit codes: its help ends with them, and the user guide's
// tables of them are exit_codes.h's, row for row.
TEST(Describe, ExitCodesAreEachCommandsHelpAndTheGuides) {
    ASSERT_EQ(exit_codes().size(), command_names().size());
    for (std::size_t index = 0; index < command_names().size(); ++index) {
        const CommandExitCodes& codes = exit_codes()[index];
        EXPECT_EQ(codes.command, command_names()[index]);
        std::string last_code;
        for (const ExitCodeFact& fact : codes.codes) {
            EXPECT_GT(fact.code, last_code.empty() ? -1 : std::stoi(last_code)) << codes.command << ": in order";
            last_code = std::to_string(fact.code);
        }
        // The help ends with them, after a blank line: at its end, or before its examples.
        const std::string help = command_facts(command_names()[index]).help;
        const std::string paragraph = "\n\n" + exit_codes_help(codes.command);
        EXPECT_TRUE(help.ends_with(paragraph) || help.find(paragraph + "\nexamples:") != std::string::npos)
            << codes.command;
        EXPECT_EQ(help.find("exit codes:"), help.rfind("exit codes:")) << codes.command << ": said twice";
    }
    const std::filesystem::path root = std::filesystem::path(VML_SOURCE_DIR).parent_path();
    const std::string guide = read_file(root / "docs" / "USER_GUIDE.md");
    const std::vector<std::vector<std::string>> rows = table_rows(guide, "| Command | Code | When |");
    std::size_t row = 0;
    for (const CommandExitCodes& codes : exit_codes()) {
        for (const ExitCodeFact& fact : codes.codes) {
            ASSERT_LT(row, rows.size());
            EXPECT_EQ(rows[row], (std::vector<std::string>{"`" + std::string(codes.command) + "`",
                                                           std::to_string(fact.code), std::string(fact.when)}));
            ++row;
        }
    }
    EXPECT_EQ(row, rows.size());
    const std::vector<std::vector<std::string>> orders = table_rows(guide, "| Command | Where more than one applies |");
    std::size_t order = 0;
    for (const CommandExitCodes& codes : exit_codes()) {
        if (codes.first.empty()) {
            continue;
        }
        ASSERT_LT(order, orders.size());
        EXPECT_EQ(orders[order], (std::vector<std::string>{"`" + std::string(codes.command) + "`",
                                                           std::string(codes.first)}));
        ++order;
    }
    EXPECT_EQ(order, orders.size());
    // What every command finds before its own order, said once: the parse (2) comes before the --settings file
    // (4), which comes before the command's own checks.
    EXPECT_NE(guide.find(std::string(exit_codes_order_before)), std::string::npos);
    EXPECT_LT(exit_codes_order_before.find("(2:"), exit_codes_order_before.find("--settings"));
    // describe gives the same.
    const nlohmann::ordered_json described = describe_json();
    EXPECT_EQ(described["exit_codes_order_before"], std::string(exit_codes_order_before));
    for (std::size_t index = 0; index < exit_codes().size(); ++index) {
        const CommandExitCodes& codes = exit_codes()[index];
        const auto& command = described["commands"][index];
        ASSERT_EQ(command["exit_codes"].size(), codes.codes.size()) << codes.command;
        for (std::size_t at = 0; at < codes.codes.size(); ++at) {
            EXPECT_EQ(command["exit_codes"][at]["code"], codes.codes[at].code);
            EXPECT_EQ(command["exit_codes"][at]["when"], std::string(codes.codes[at].when));
        }
        EXPECT_EQ(command["exit_codes_order"], codes.first.empty() ? nlohmann::ordered_json(nullptr)
                                                                   : nlohmann::ordered_json(std::string(codes.first)));
    }
}

// The rules checked once the arguments are read: each names its command's
// arguments and actions as describe gives them, describe gives the table,
// and the parser checks it (a rule of each kind, the {action} in a message,
// required arguments named together).
TEST(Describe, RulesNameTheirParsersArgumentsAndAreChecked) {
    const nlohmann::ordered_json described = describe_json();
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
    const auto error = [](const std::vector<std::string>& strings) {
        try {
            (void)parse_arguments(strings);
        } catch (const UsageError& usage) {
            const std::string text = usage.what();
            return text.substr(text.find("error: ") + 7);
        }
        return std::string();
    };
    EXPECT_EQ(error({"compare"}), "the following arguments are required: REFERENCE, TEST");
    EXPECT_EQ(error({"compare", "--resolution-test", "1280"}), "the following arguments are required: REFERENCE");
    EXPECT_EQ(error({"compare", "--batch", "b.csv", "--difference"}),
              "argument --difference: not allowed with argument --batch");
    EXPECT_EQ(error({"compare", "a", "b", "--stills", "d", "--stills-from", "segments"}),
              "argument --stills-from: segments only with --segments, whose segments it takes");
    EXPECT_EQ(error({"compare", "a", "b", "--stills", "d", "--stills-from", "segments", "--stills-from", "worst"}),
              "");  // its last value is the one kept
    EXPECT_EQ(error({"saved", "relocate", "a"}), "relocate needs two ITEMs: the folder FROM and the folder TO");
    EXPECT_EQ(error({"saved", "delete"}),
              "delete needs at least one ITEM: a saved comparison's ID (saved list gives them)");
    EXPECT_EQ(error({"saved", "audit", "--worst", "3"}),
              "audit takes --report, --metrics, --filter, --json and --csv only");
    EXPECT_EQ(error({"settings", "import", "a", "b"}), "import takes one FILE");
    EXPECT_EQ(error({"settings", "import", "a", "--no-settings"}),
              "argument --no-settings: not with import, which writes the settings");
    // A start offset given as a time (value_pattern): not with another offset, nor a range; offsets in frames go
    // together. Both new `--*-offset` flags and legacy `--*-lead` aliases are enforced identically.
    const std::string another_offset =
        "A start offset given as a time cannot go with another start offset: it says where the test "
        "video starts, and lining them up finds both offsets.";
    EXPECT_EQ(error({"compare", "a", "b", "--source-offset", "3", "--test-offset", "0:08"}), another_offset);
    EXPECT_EQ(error({"compare", "a", "b", "--source-lead", "3", "--test-lead", "0:08"}), another_offset);
    EXPECT_EQ(error({"compare", "a", "b", "--source-lead", "8.0", "--test-lead", "3"}), another_offset);
    EXPECT_EQ(error({"compare", "a", "b", "--source-offset", "3", "--test-offset", "4"}), "");
    EXPECT_EQ(error({"compare", "a", "b", "--source-lead", "3", "--test-lead", "4"}), "");
    EXPECT_EQ(error({"compare", "a", "b", "--test-lead", "8.0", "--test-lead", "3", "--frames", "0-9"}), "");
    EXPECT_EQ(error({"compare", "a", "b", "--test-offset", "8.0", "--frames", "0-9"}).substr(0, 55),
              "A start offset given as a time cannot go with a range: ");
    EXPECT_EQ(error({"compare", "a", "--resolution-test", "1280", "--source-lead", "0"}),
              "--source-offset and --test-offset cannot be given with --resolution-test: a resolution test has one "
              "video, the reference.");
    EXPECT_EQ(error({"compare", "a", "b", "--black-bars", "none", "--test-crop", "2:2:0:0"}),
              "--black-bars cannot be given with --source-crop or --test-crop: the crops given are cut, and no "
              "black bars are detected.");
    EXPECT_EQ(error({"align", "a", "b", "--source-offset", "0", "--test-offset", "0"}),
              "--source-offset and --test-offset cannot both be given: each says where the other video starts.");
    EXPECT_EQ(error({"align", "a", "b", "--source-lead", "3", "--test-lead", "4"}),
              "--source-offset and --test-offset cannot both be given: each says where the other video starts.");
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

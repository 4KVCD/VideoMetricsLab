#include "settings_command.h"

#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"
#include "compare.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/settings_transfer.h"

namespace vml::cli {

namespace {

std::string count_of(long long count, const char* one, const char* many) {
    return with_thousands(count) + " " + (count == 1 ? one : many);
}

int write_document(const std::filesystem::path& file, const nlohmann::ordered_json& document, const std::string& said) {
    if (const std::optional<std::string> failure = write_json_file(file, document)) {
        print_error("The file could not be written: " + *failure);
        return exit_failed;
    }
    return print_results(said) ? exit_ok : exit_failed;
}

}  // namespace

int settings_command(const SettingsArguments& arguments, const ChosenSettings& chosen) {
    const std::filesystem::path file = python_path(arguments.items.front());
    if (arguments.action != "import") {  // import writes the settings file it reads, as it is asked to
        std::vector<InputFile> inputs;
        add_settings_input(inputs, arguments.profile);
        if (const std::optional<std::string> wrong = output_names_an_input({{"FILE", arguments.items.front()}}, inputs)) {
            print_error(*wrong);
            return exit_usage;
        }
    }
    if (arguments.action == "export") {
        const SettingsExport kind = arguments.complete ? SettingsExport::complete : SettingsExport::scrubbed;
        return write_document(file, export_settings(chosen.settings, kind),
                              std::string("Exported the settings to ") + platform::path_text(file) +
                                  (arguments.complete ? " (complete: this PC's folders, GPU and window too)"
                                                      : " (scrubbed: without this PC's folders, GPU and window)") +
                                  ". No notification key, webhook or token is in it.\n");
    }
    if (arguments.action == "profiles") {
        const std::vector<std::string> names(arguments.items.begin() + 1, arguments.items.end());
        nlohmann::ordered_json document;
        try {
            document = export_segment_profiles(chosen.settings, names);
        } catch (const std::invalid_argument& error) {
            print_error(error.what());
            return exit_input;
        }
        return write_document(file, document,
                              "Exported " +
                                  count_of(static_cast<long long>(document["profiles"].size()),
                                           "weak segment profile", "weak segment profiles") +
                                  " to " + platform::path_text(file) + ".\n");
    }
    // import
    SettingsImport incoming;
    try {
        incoming = read_settings_import(file);
    } catch (const std::runtime_error& error) {
        print_error(error.what());
        return exit_input;
    }
    if (arguments.profiles_only) {  // the window's Import profiles...
        incoming.settings = nlohmann::ordered_json::object();
        incoming.kind.reset();
    }
    const std::vector<std::string> conflicts = profile_conflicts(chosen.settings, incoming);
    if (!conflicts.empty() && !arguments.on_conflict) {
        std::string names;
        for (const std::string& name : conflicts) {
            names += (names.empty() ? "" : ", ") + name;
        }
        throw UsageError("settings import: " +
                         std::string(conflicts.size() == 1 ? "a profile named " : "profiles named ") + names +
                         (conflicts.size() == 1 ? " is" : " are") +
                         " here with other rules: say what to do with --on-conflict replace, keep-both or skip "
                         "(nothing was imported)");
    }
    const std::map<std::string, ProfileConflict> answers{{"replace", ProfileConflict::replace},
                                                         {"keep-both", ProfileConflict::keep_both},
                                                         {"skip", ProfileConflict::skip}};
    const ProfileConflict answer = answers.at(arguments.on_conflict.value_or("skip"));
    const SettingsImported imported =
        apply_settings_import(chosen.settings, incoming, [answer](const std::string&) { return answer; });
    const std::filesystem::path target = chosen.file.value_or(Settings::file());
    if (const std::optional<std::string> failure = imported.settings.save_to(target)) {
        print_error("The settings could not be written: " + *failure);
        return exit_failed;
    }
    std::string said = "Imported " + platform::path_text(file) + " into " + platform::path_text(target) + ": ";
    if (incoming.kind) {
        said += count_of(imported.settings_changed, "setting", "settings") + " changed; ";
    }
    said += "weak segment profiles: " + with_thousands(imported.profiles_added) + " added, " +
            with_thousands(imported.profiles_replaced) + " replaced, " + with_thousands(imported.profiles_skipped) +
            " skipped.\n";
    for (const std::string& name : imported.renamed) {
        said += "Kept both: the file's profile is named " + name + " here.\n";
    }
    for (const auto& [key, folder] : imported.missing_folders) {
        said += "Not on this PC: " + key + " " + folder + ".\n";
    }
    return print_results(said) ? exit_ok : exit_failed;
}

}  // namespace vml::cli

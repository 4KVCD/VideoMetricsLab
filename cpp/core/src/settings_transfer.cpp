#include "vml/settings_transfer.h"
#include "settings_parts.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <system_error>

#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/weak_frames.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view default_name = "Default";

// Folder-path settings checked for existence on the target machine after complete imports.
constexpr std::array<std::string_view, 3> folder_keys{"ffmpeg_dir", "cache_dir", "export_dir"};

bool same_name(std::string_view a, std::string_view b) {
    return ascii_lower(python_strip(a)) == ascii_lower(python_strip(b));
}

bool is_default(std::string_view name) { return python_strip(name).empty() || same_name(name, default_name); }

bool same_rules(const SegmentRules& a, const SegmentRules& b) {
    return condition_texts(a.conditions) == condition_texts(b.conditions) && a.all == b.all &&
           a.min_frames == b.min_frames && a.merge_frames == b.merge_frames;
}

Json profile_json(const SegmentProfile& profile) {
    return Json{{"name", profile.name.empty() ? std::string(default_name) : profile.name},
                {"conditions", condition_texts(profile.rules.conditions)},
                {"all", profile.rules.all},
                {"min_frames", profile.rules.min_frames},
                {"merge_frames", profile.rules.merge_frames}};
}

// Parses an exported JSON array of weak-segment profiles (including "Default") via Settings.
std::vector<SegmentProfile> profiles_of(const Json& list) {
    // Delegate validation/deduplication to segment_profiles(); handle "Default" separately.
    Settings reader;
    Json named = Json::array();
    std::vector<SegmentProfile> profiles;
    for (const Json& item : list) {
        if (!item.is_object()) {
            continue;
        }
        const auto name = item.find("name");
        if (name != item.end() && name->is_string() && is_default(name->get<std::string>())) {
            Json fields = item;
            fields["name"] = "x";  // temporarily name so segment_profiles() parses it, then restore as Default
            Settings one;
            one.weak_segment_profiles_json = Json::array({fields}).dump();
            const std::vector<SegmentProfile> read = segment_profiles(one);
            if (read.size() > 1 && std::none_of(profiles.begin(), profiles.end(),
                                                [](const SegmentProfile& p) { return p.name.empty(); })) {
                profiles.insert(profiles.begin(), SegmentProfile{"", read[1].rules});
            }
            continue;
        }
        named.push_back(item);
    }
    reader.weak_segment_profiles_json = named.dump();
    const std::vector<SegmentProfile> read = segment_profiles(reader);
    profiles.insert(profiles.end(), read.begin() + 1, read.end());  // skip reader's synthetic Default
    return profiles;
}

// Generates a unique profile name ("Name (2)", "Name (3)", ...), replacing commas
// with spaces first since profile names disallow commas.
std::string free_name(const std::vector<SegmentProfile>& profiles, const std::string& name) {
    std::string base = is_default(name) ? std::string(default_name) : name;
    std::replace(base.begin(), base.end(), ',', ' ');
    for (int n = 2;; ++n) {
        std::string candidate = base + " (" + std::to_string(n) + ")";
        if (segment_profile_name_free(profiles, candidate)) {
            return candidate;
        }
    }
}

}  // namespace

bool never_exported(std::string_view key) {
    const SettingScope scope = scope_of(key);
    return scope == SettingScope::service || scope == SettingScope::secret;
}

bool this_pcs_setting(std::string_view key) { return scope_of(key) == SettingScope::this_pc; }

nlohmann::ordered_json export_settings(const Settings& settings, SettingsExport kind) {
    // Keep empty key/mouse binding maps so importing {} explicitly resets bindings to defaults.
    const Json all = settings_object(settings, EmptyObjects::kept);
    Json kept = Json::object();
    for (auto item = all.begin(); item != all.end(); ++item) {
        if (never_exported(item.key()) || (kind == SettingsExport::scrubbed && this_pcs_setting(item.key()))) {
            continue;
        }
        kept[item.key()] = item.value();
    }
    Json document = document_head(settings_export_format);
    document["export"] = kind == SettingsExport::scrubbed ? "scrubbed" : "complete";
    document["settings"] = std::move(kept);
    return document;
}

nlohmann::ordered_json export_segment_profiles(const Settings& settings, const std::vector<std::string>& names) {
    const std::vector<SegmentProfile> profiles = segment_profiles(settings);
    Json list = Json::array();
    if (names.empty()) {
        for (const SegmentProfile& profile : profiles) {
            list.push_back(profile_json(profile));
        }
    }
    for (const std::string& name : names) {
        const std::optional<SegmentProfile> found = segment_profile_named(settings, name);
        if (!found) {
            throw std::invalid_argument("No weak segment profile is named " + name + ".");
        }
        list.push_back(profile_json(*found));
    }
    Json document = document_head(segment_profiles_format);
    document["profiles"] = std::move(list);
    return document;
}

SettingsImport read_settings_import(const std::filesystem::path& file) {
    const std::optional<std::string> text = platform::read_file(file);
    if (!text) {
        throw std::runtime_error(platform::path_text(file) + ": it could not be read (no such file, or no access)");
    }
    return read_settings_import_text(*text, platform::path_text(file));
}

SettingsImport read_settings_import_text(const std::string& text, const std::string& name) {
    const Json data = Json::parse(python_json_readable(text), nullptr, false);
    if (data.is_discarded() || !data.is_object()) {
        throw std::runtime_error(name + ": it is not JSON");
    }
    const auto format = data.find("format");
    const std::string kind = format != data.end() && format->is_string() ? format->get<std::string>() : "";
    SettingsImport imported;
    imported.settings = Json::object();
    const auto newer = [&](std::string_view ours) {
        // Detect a newer schema version of the same format family (e.g. "settings-export-2").
        return kind.starts_with(std::string(ours.substr(0, ours.rfind('-') + 1))) && kind != ours;
    };
    if (kind == settings_export_format) {
        const auto settings = data.find("settings");
        if (settings == data.end() || !settings->is_object()) {
            throw std::runtime_error(name + ": it holds no settings");
        }
        const auto export_kind = data.find("export");
        imported.kind = export_kind != data.end() && *export_kind == "complete" ? SettingsExport::complete
                                                                                : SettingsExport::scrubbed;
        // Parse profiles through Settings so validation matches normal loading.
        const Settings read = Settings::from_object_text(settings->dump());
        imported.profiles = segment_profiles(read);
        // Only include Default if the export explicitly contained weak_segment_conditions.
        if (!settings->contains("weak_segment_conditions")) {
            imported.profiles.erase(imported.profiles.begin());
        }
        imported.profile_in_use = read.weak_segment_profile;
        const Json typed = with_written_keys(*settings, false);  // (from_object_text above logs a key given twice)
        for (auto item = typed.begin(); item != typed.end(); ++item) {
            // Scrubbed exports ignore machine-specific settings even if hand-edited in.
            const bool this_pc = *imported.kind == SettingsExport::scrubbed && this_pcs_setting(item.key());
            if (!never_exported(item.key()) && !this_pc && scope_of(item.key()) != SettingScope::profile) {
                imported.settings[item.key()] = item.value();
            }
        }
        return imported;
    }
    if (kind == segment_profiles_format) {
        const auto profiles = data.find("profiles");
        if (profiles == data.end() || !profiles->is_array()) {
            throw std::runtime_error(name + ": it holds no profiles");
        }
        imported.profiles = profiles_of(*profiles);
        return imported;
    }
    if (newer(settings_export_format) || newer(segment_profiles_format)) {
        throw std::runtime_error(name + ": it was written by a newer version of VideoMetricsLab (" + kind + ")");
    }
    throw std::runtime_error(name + ": it is not a settings export or weak segment profiles file");
}

std::vector<std::string> profile_conflicts(const Settings& current, const SettingsImport& incoming) {
    std::vector<std::string> names;
    for (const SegmentProfile& profile : incoming.profiles) {
        const std::optional<SegmentProfile> there = segment_profile_named(current, profile.name);
        if (there && !same_rules(there->rules, profile.rules)) {
            names.push_back(profile.name.empty() ? std::string(default_name) : profile.name);
        }
    }
    return names;
}

SettingsImported apply_settings_import(const Settings& current, const SettingsImport& incoming,
                                       const std::function<ProfileConflict(const std::string&)>& conflict) {
    SettingsImported done;
    // Overlay imported non-profile settings onto current settings.
    Json merged = settings_object(current, EmptyObjects::kept);
    for (auto item = incoming.settings.begin(); item != incoming.settings.end(); ++item) {
        if (never_exported(item.key()) || !merged.contains(item.key())) {
            continue;  // skip secrets and settings unknown to this app version
        }
        // Skip wrong-typed values so they don't overwrite local settings with defaults.
        if (!setting_fits(item.key(), item.value())) {
            continue;
        }
        if (merged[item.key()] != item.value()) {
            ++done.settings_changed;
        }
        merged[item.key()] = item.value();
        done.taken.insert(item.key());
    }
    done.settings = Settings::from_object_text(merged.dump());
    // Merge weak-segment profiles, consulting `conflict` on name collisions with different rules.
    std::vector<SegmentProfile> profiles = segment_profiles(current);
    // Final local name of the imported active profile (nullopt if skipped).
    std::optional<std::string> in_use_here;
    const auto in_use = [&incoming](const SegmentProfile& profile) {
        return incoming.kind && (profile.name.empty() ? is_default(incoming.profile_in_use)
                                                      : same_name(profile.name, incoming.profile_in_use));
    };
    for (const SegmentProfile& profile : incoming.profiles) {
        const auto there = std::find_if(profiles.begin(), profiles.end(), [&profile](const SegmentProfile& p) {
            return profile.name.empty() ? p.name.empty() : !p.name.empty() && same_name(p.name, profile.name);
        });
        if (there == profiles.end()) {
            profiles.push_back(profile);
            ++done.profiles_added;
            if (in_use(profile)) {
                in_use_here = profile.name;
            }
            continue;
        }
        if (same_rules(there->rules, profile.rules)) {
            if (in_use(profile)) {
                in_use_here = there->name;
            }
            continue;  // identical profile already exists locally
        }
        switch (conflict(profile.name.empty() ? std::string(default_name) : profile.name)) {
            case ProfileConflict::replace:
                there->rules = profile.rules;
                ++done.profiles_replaced;
                if (in_use(profile)) {
                    in_use_here = there->name;
                }
                break;
            case ProfileConflict::keep_both: {
                SegmentProfile copy{free_name(profiles, profile.name), profile.rules};
                done.renamed.push_back(copy.name);
                if (in_use(profile)) {
                    in_use_here = copy.name;
                }
                profiles.push_back(std::move(copy));
                ++done.profiles_added;
                break;
            }
            case ProfileConflict::skip:
                ++done.profiles_skipped;
                break;
        }
    }
    if (incoming.profiles.size() > static_cast<std::size_t>(done.profiles_skipped)) {
        for (const auto& [key, value] : merged.items()) {
            if (scope_of(key) == SettingScope::profile) {
                done.taken.insert(key);
            }
        }
    }
    store_segment_profiles(done.settings, profiles);
    done.settings.weak_segment_profile = in_use_here.value_or(current.weak_segment_profile);
    // Report any imported folder paths that do not exist on this machine.
    for (const std::string_view key : folder_keys) {
        const auto found = incoming.settings.find(std::string(key));
        if (found == incoming.settings.end() || !found->is_string() || found->get<std::string>().empty()) {
            continue;
        }
        std::error_code error;
        if (!std::filesystem::is_directory(platform::path_from_text(found->get<std::string>()), error)) {
            done.missing_folders.emplace_back(key, found->get<std::string>());
        }
    }
    return done;
}

}  // namespace vml

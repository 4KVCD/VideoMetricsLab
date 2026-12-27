#include "vml/settings_transfer.h"
#include "settings_parts.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <system_error>

#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/weak_frames.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// Folder-path settings checked for existence on the target machine after complete imports.
constexpr std::array<std::string_view, 3> folder_keys{"ffmpeg_dir", "cache_dir", "export_dir"};

bool same_rules(const SegmentRules& a, const SegmentRules& b) {
    return condition_texts(a.conditions) == condition_texts(b.conditions) && a.all == b.all &&
           a.min_frames == b.min_frames && a.merge_frames == b.merge_frames;
}

// Generates a unique profile name ("Name (2)", "Name (3)", ...), replacing commas
// with spaces first since profile names disallow commas.
std::string free_name(const std::vector<SegmentProfile>& profiles, const std::string& name) {
    std::string base = name.empty() ? std::string(default_segment_name) : name;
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
            list.push_back(segment_profile_json(profile));
        }
    }
    for (const std::string& name : names) {
        const auto found = segment_profile_index(profiles, name);
        if (!found) {
            throw std::invalid_argument("No weak segment profile is named " + name + ".");
        }
        list.push_back(segment_profile_json(profiles[*found]));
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
        read_segment_profiles(*profiles, imported.profiles);
        return imported;
    }
    if (newer(settings_export_format) || newer(segment_profiles_format)) {
        throw std::runtime_error(name + ": it was written by a newer version of VideoMetricsLab (" + kind + ")");
    }
    throw std::runtime_error(name + ": it is not a settings export or weak segment profiles file");
}

std::vector<std::string> profile_conflicts(const Settings& current, const SettingsImport& incoming) {
    std::vector<std::string> names;
    if (incoming.profiles.empty()) return names;
    const auto profiles = segment_profiles(current);
    for (const auto& profile : incoming.profiles) {
        const auto there = segment_profile_index(profiles, profile.name);
        if (there && !same_rules(profiles[*there].rules, profile.rules)) {
            names.push_back(profile.name.empty() ? std::string(default_segment_name) : profile.name);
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
    const auto active = incoming.kind ? segment_profile_index(incoming.profiles, incoming.profile_in_use) : std::nullopt;
    done.settings.weak_segment_profile = current.weak_segment_profile;
    for (std::size_t i = 0; i < incoming.profiles.size(); ++i) {
        const auto& profile = incoming.profiles[i];
        auto local = segment_profile_index(profiles, profile.name);
        if (!local) {
            local = profiles.size();
            profiles.push_back(profile);
            ++done.profiles_added;
        } else if (!same_rules(profiles[*local].rules, profile.rules)) {
            switch (conflict(profile.name.empty() ? std::string(default_segment_name) : profile.name)) {
                case ProfileConflict::replace:
                    profiles[*local].rules = profile.rules;
                    ++done.profiles_replaced;
                    break;
                case ProfileConflict::keep_both:
                    done.renamed.push_back(free_name(profiles, profile.name));
                    local = profiles.size();
                    profiles.push_back({done.renamed.back(), profile.rules});
                    ++done.profiles_added;
                    break;
                case ProfileConflict::skip:
                    ++done.profiles_skipped;
                    continue;
            }
        }
        if (active == i) done.settings.weak_segment_profile = profiles[*local].name;
    }
    if (incoming.profiles.size() > static_cast<std::size_t>(done.profiles_skipped)) {
        for (const auto& [key, value] : merged.items()) {
            if (scope_of(key) == SettingScope::profile) {
                done.taken.insert(key);
            }
        }
    }
    store_segment_profiles(done.settings, profiles);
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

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

// This PC's settings: what a scrubbed export leaves out.
// The looks picked by hand are kept by this PC's paths.
constexpr std::array<std::string_view, 13> this_pc_keys{
    "ffmpeg_dir",     "cache_dir",       "export_dir",          "gpu",
    "window_width",   "window_height",   "window_geometry",     "window_place",
    "last_reference_dir", "last_test_dir", "remembered_reference", "remembered_tests", "graph_video_looks"};

// The settings that are the weak segment profiles: taken in as profiles,
// each name asked about where it is taken, never as settings.
constexpr std::array<std::string_view, 6> profile_keys{
    "weak_segment_conditions",   "weak_segments_all",     "weak_segment_min_frames",
    "weak_segment_merge_frames", "weak_segment_profiles", "weak_segment_profile"};

// Each notification service's switch and where it sends (its server, chat,
// device, who it mentions): they go with the service's key, which never
// leaves this PC. Taken from another PC beside this one's key, a token would
// be sent to the other PC's server; so a service stays as this PC set it up.
constexpr std::array<std::string_view, 13> notification_service_keys{
    "pushover_enabled", "discord_enabled", "discord_mention",    "gotify_enabled",    "gotify_url",
    "ntfy_enabled",     "ntfy_url",        "pushbullet_enabled", "pushbullet_device", "slack_enabled",
    "telegram_enabled", "telegram_chat",   "webhook_enabled"};

// The changed keys and mouse gestures: settings.json holds them only once one
// is changed (Settings::text), so a PC on the default shortcuts has neither.
// Named here as settings this version has, and an export writes them empty
// for the defaults: imported, an empty one puts the defaults back.
constexpr std::array<std::string_view, 2> binding_keys{"key_bindings", "mouse_bindings"};

// The settings as settings.json writes them, with the bindings always there
// (empty for the defaults), after keyboard_shortcuts as text() puts them.
Json settings_json(const Settings& settings) {
    const Json written = Json::parse(settings.text());
    Json all = Json::object();
    const auto add_bindings = [&] {
        for (const std::string_view key : binding_keys) {
            const auto found = written.find(std::string(key));
            all[std::string(key)] = found != written.end() ? *found : Json::object();
        }
    };
    for (auto item = written.begin(); item != written.end(); ++item) {
        if (std::find(binding_keys.begin(), binding_keys.end(), item.key()) != binding_keys.end()) {
            continue;  // added below, in their place
        }
        all[item.key()] = item.value();
        if (item.key() == "keyboard_shortcuts") {
            add_bindings();
        }
    }
    if (!all.contains(std::string(binding_keys[0]))) {
        add_bindings();  // no keyboard_shortcuts written: at the end
    }
    return all;
}

// The folders a complete export names, said where they are not on this PC.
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

// The profiles a list of them holds (as profile_json writes them), read as
// Settings reads its own: Default by its name.
std::vector<SegmentProfile> profiles_of(const Json& list) {
    // Read through Settings, which reads the named ones and leaves out a
    // nameless or doubled one; Default apart.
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
            fields["name"] = "x";  // read as a named one, then made Default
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
    profiles.insert(profiles.end(), read.begin() + 1, read.end());  // past the reader's own Default
    return profiles;
}

// A name for `name` that none of `profiles` has: "Name (2)", "Name (3)"...
// A name saved with a comma (read, though no new name may hold one) loses
// its commas first, or no number would ever make it free.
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
    const auto& secrets = secret_settings();
    return key == "notify_secrets_encrypted" ||
           std::find(notification_service_keys.begin(), notification_service_keys.end(), key) !=
               notification_service_keys.end() ||
           std::any_of(secrets.begin(), secrets.end(), [key](const auto& secret) { return secret.first == key; });
}

bool this_pcs_setting(std::string_view key) {
    return std::find(this_pc_keys.begin(), this_pc_keys.end(), key) != this_pc_keys.end();
}

nlohmann::ordered_json export_settings(const Settings& settings, SettingsExport kind) {
    const Json all = settings_json(settings);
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
        // A later version of the same file ("settings-export-2"): not read.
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
        // Read as Settings reads them, for the profiles; the rest as written.
        const Settings read = Settings::from_object_text(settings->dump());
        imported.profiles = segment_profiles(read);
        // Default only where the file holds its rules: one without them (cut
        // by hand) would read as the built-in rules and stand against this PC's.
        if (!settings->contains("weak_segment_conditions")) {
            imported.profiles.erase(imported.profiles.begin());
        }
        imported.profile_in_use = read.weak_segment_profile;
        for (auto item = settings->begin(); item != settings->end(); ++item) {
            // A scrubbed file brings none of this PC's settings, whatever it holds.
            const bool this_pc = *imported.kind == SettingsExport::scrubbed && this_pcs_setting(item.key());
            if (!never_exported(item.key()) && !this_pc &&
                std::find(profile_keys.begin(), profile_keys.end(), item.key()) == profile_keys.end()) {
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
    // The settings: the file's over this PC's, as settings.json keeps them
    // (with the bindings, which it leaves out while they are the defaults).
    Json merged = settings_json(current);
    for (auto item = incoming.settings.begin(); item != incoming.settings.end(); ++item) {
        if (never_exported(item.key()) || !merged.contains(item.key())) {
            continue;  // a secret, or a setting this version doesn't have
        }
        // A value the setting cannot hold (a number for a folder, a fraction
        // for a whole number) is left out: Settings would read it as the
        // default, losing this PC's.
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
    // The profiles: this PC's kept, the file's added or asked about.
    std::vector<SegmentProfile> profiles = segment_profiles(current);
    // The file's profile in use as it is named here after: taken, the same
    // already, or kept both under another name; none where it was skipped.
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
            continue;  // already here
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
        done.taken.insert(profile_keys.begin(), profile_keys.end());
    }
    store_segment_profiles(done.settings, profiles);
    done.settings.weak_segment_profile = in_use_here.value_or(current.weak_segment_profile);
    // Folders named that this PC doesn't have.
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

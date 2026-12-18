// Settings and weak-segment profile export/import for GUI (Settings > General)
// and CLI (`vml-cli settings`).
//
// Whole-settings exports support two modes: `scrubbed` (omits machine-specific
// paths, GPU choice, window geometry, and remembered videos) and `complete`
// (keeps them for machines sharing storage). Neither mode ever exports
// notification secrets, encryption flags, or notification service addresses.
// Weak-segment profiles can also be exported/imported standalone.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/segment_profiles.h"
#include "vml/settings.h"

namespace vml {

// Export file format identifiers.
inline constexpr const char* settings_export_format = "settings-export-1";
inline constexpr const char* segment_profiles_format = "segment-profiles-1";

enum class SettingsExport { scrubbed, complete };

// True for keys never exported or imported (notification secrets, storage flag,
// and service toggles/addresses).
bool never_exported(std::string_view key);
// True for machine-specific keys omitted by scrubbed exports/imports.
bool this_pcs_setting(std::string_view key);

// Exports `settings` to JSON (omitting forbidden keys and, if scrubbed,
// machine-specific keys; key/mouse bindings are always included).
nlohmann::ordered_json export_settings(const Settings& settings, SettingsExport kind);

// Exports the named weak-segment profiles (case-insensitive; "Default" for
// Default; all profiles when `names` is empty). Throws std::invalid_argument
// if any requested name is not found.
nlohmann::ordered_json export_segment_profiles(const Settings& settings, const std::vector<std::string>& names = {});

// Parsed contents of a settings or weak-segment-profiles import file.
struct SettingsImport {
    std::optional<SettingsExport> kind;  // nullopt for profiles-only files
    nlohmann::ordered_json settings;     // settings object with secrets stripped (empty for profiles-only)
    std::vector<SegmentProfile> profiles;
    std::string profile_in_use;          // active profile from a settings export
};

// Reads and validates an import file (settings export or standalone profiles).
// Throws std::runtime_error on I/O, JSON, format, or version errors.
SettingsImport read_settings_import(const std::filesystem::path& file);
// Same as read_settings_import() from in-memory JSON text (`name` used in error messages).
SettingsImport read_settings_import_text(const std::string& text, const std::string& name);

// Returns incoming profile names that exist in `current` with different rules
// (profiles with identical rules are not conflicts).
std::vector<std::string> profile_conflicts(const Settings& current, const SettingsImport& incoming);

// Resolution for a conflicting profile name: overwrite, rename incoming ("Name (2)"), or skip.
enum class ProfileConflict { replace, keep_both, skip };

struct SettingsImported {
    Settings settings;
    // Keys present in the import (passed to Settings::save_changes() to override concurrent edits).
    std::set<std::string> taken;
    int settings_changed = 0;  // changed settings.json keys (excluding profiles)
    int profiles_added = 0;
    int profiles_replaced = 0;
    int profiles_skipped = 0;  // skipped by conflict resolution (identical profiles not counted)
    std::vector<std::string> renamed;  // new names assigned for keep_both conflicts
    // Configured folders from a complete import that do not exist on this PC: (key, path).
    std::vector<std::pair<std::string, std::string>> missing_folders;
};

// Applies `incoming` onto `current` (ignoring secrets/storage flags and
// machine-specific keys for scrubbed imports). `conflict` is called once per
// conflicting profile name. Updates `weak_segment_profile` if the imported
// active profile is present after merging.
SettingsImported apply_settings_import(const Settings& current, const SettingsImport& incoming,
                                       const std::function<ProfileConflict(const std::string&)>& conflict);

}  // namespace vml

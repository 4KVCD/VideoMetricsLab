// Settings carried from one PC (or profile) to another (PF-18): exported to
// a file and imported from one, by the window (Settings > General, and the
// weak segment profiles' Export and Import) and by `vml-cli settings`.
//
// Two exports of the whole settings: scrubbed, without what belongs to this
// PC (its folders and paths, FFmpeg's folder, the GPU chosen, the window's
// size and place, the videos it reopens); and complete, with those, for PCs
// that share their storage and keep FFmpeg in the same place. Neither ever
// holds a notification service's key, webhook or token (secret_settings),
// how this PC stores them (notify_secrets_encrypted), nor which services are
// on and where they send (a server, a chat): a service stays as the PC it
// was set up on has it, its token never sent to another PC's server. A
// scrubbed file's import takes none of this PC's settings, whatever it holds.
//
// And the weak segment profiles alone, all or some of them, to share one
// without anyone's other settings. An import of either takes the profiles
// in: a profile whose name is taken (with other rules) is asked about.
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

// The files' formats.
inline constexpr const char* settings_export_format = "settings-export-1";
inline constexpr const char* segment_profiles_format = "segment-profiles-1";

enum class SettingsExport { scrubbed, complete };

// The settings.json keys no export holds and no import takes: the secrets,
// how they are stored, and each notification service's switch and address.
bool never_exported(std::string_view key);
// The keys a scrubbed export leaves out: this PC's.
bool this_pcs_setting(std::string_view key);

// The whole settings as a file holds them: {"app", "version", "commit",
// "format", "export": "scrubbed"|"complete", "settings": {...}}, the
// settings as settings.json writes them, less what the export leaves out;
// the key and mouse bindings always, empty ({}) where they are the defaults.
nlohmann::ordered_json export_settings(const Settings& settings, SettingsExport kind);

// The profiles named in `names` (any case; "Default" for Default; all where
// empty) as a file holds them: {"app", ..., "format", "profiles": [{"name",
// "conditions", "all", "min_frames", "merge_frames"}]}. Throws
// std::invalid_argument naming one there is none of.
nlohmann::ordered_json export_segment_profiles(const Settings& settings, const std::vector<std::string>& names = {});

// What a file to import holds: its settings (none for a file of profiles
// alone) and its weak segment profiles, Default named "Default".
struct SettingsImport {
    std::optional<SettingsExport> kind;  // a settings export's; none for profiles alone
    nlohmann::ordered_json settings;     // its settings, the secrets dropped (an object; empty for profiles alone)
    std::vector<SegmentProfile> profiles;
    std::string profile_in_use;          // the file's weak_segment_profile, for a settings export
};

// Reads `file`: a settings export or a file of profiles. Throws
// std::runtime_error saying why it can't be imported (no such file, not
// JSON, another kind of file, a newer format).
SettingsImport read_settings_import(const std::filesystem::path& file);
// The same from the file's text, `name` its name in the messages.
SettingsImport read_settings_import_text(const std::string& text, const std::string& name);

// The incoming profiles whose name a profile of `current` has, with other
// rules: what an import asks about (the same rules: nothing to ask).
std::vector<std::string> profile_conflicts(const Settings& current, const SettingsImport& incoming);

// What to do with a profile whose name is taken: replace the one there,
// keep both (the incoming one renamed "Name (2)"), or skip it.
enum class ProfileConflict { replace, keep_both, skip };

struct SettingsImported {
    Settings settings;
    // The keys taken from the file, also those it has as this PC does: for
    // Settings::save_changes, as another program may have changed them.
    std::set<std::string> taken;
    int settings_changed = 0;  // settings.json keys whose value changed (the profiles counted apart)
    int profiles_added = 0;
    int profiles_replaced = 0;
    int profiles_skipped = 0;  // skipped as asked; one with the same rules there counts as neither
    std::vector<std::string> renamed;  // kept both: the new names
    // Folders the import names that are not on this PC (a complete export
    // from another): FFmpeg's, the saved results', the exports'.
    std::vector<std::pair<std::string, std::string>> missing_folders;  // key, folder
};

// `current` with `incoming` taken in: each setting the file holds (never a
// secret, nor how secrets are stored) replaces this one's, the key and mouse
// bindings too, which settings.json leaves out on the defaults (an empty one
// puts the defaults back; a file without them leaves them as they are); the
// profiles are added, each conflict answered by `conflict` (asked once per
// name). The profile in use becomes the file's where it is among them after.
SettingsImported apply_settings_import(const Settings& current, const SettingsImport& incoming,
                                       const std::function<ProfileConflict(const std::string&)>& conflict);

}  // namespace vml

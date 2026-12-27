#pragma once
// Internal helpers shared by settings.cpp, settings_transfer.cpp, and segment_profiles.cpp.
// Private to vml_core.

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace vml {

struct Settings;
struct SegmentProfile;

// Local settings already supply Default. Standalone exports include it only if requested.
inline constexpr std::string_view default_segment_name = "Default";
void read_segment_profiles(const nlohmann::ordered_json& list, std::vector<SegmentProfile>& profiles);
nlohmann::ordered_json segment_profile_json(const SegmentProfile& profile);

// Export/privacy classification for each setting in settings.cpp's table (settings_transfer.h).
enum class SettingScope {
    everywhere,  // included in all exports
    this_pc,     // machine-specific (paths, GPU, window geometry): complete exports only
    profile,     // weak-segment profiles: imported separately with per-name conflict prompts
    service,     // notification service enable/endpoint/encryption flags: never exported
                 // (pairing an imported URL with local secrets would leak tokens to another host)
    secret,      // notification tokens, webhooks, and auth headers: never exported or logged
};
// Returns the scope of `key` (defaults to SettingScope::everywhere for unknown keys).
SettingScope scope_of(std::string_view key);

// Serializes `settings` in canonical settings.json key order.
// EmptyObjects controls whether empty key/mouse-binding maps are omitted or written as {}.
enum class EmptyObjects { left_out, kept };
nlohmann::ordered_json settings_object(const Settings& settings, EmptyObjects empty_objects);

// Returns true if `value` is an integer that fits in `int` without narrowing.
bool fits_int(const nlohmann::ordered_json& value);

// Returns true if `value` has the expected JSON type for setting `key` (true for unknown keys).
bool setting_fits(const std::string& key, const nlohmann::ordered_json& value);

// Returns `data` (a settings object) with each key typed in American spelling (accent_color, notify_canceled,
// recognize_test_remuxes) renamed to the key written (accent_colour, notify_cancelled, recognise_test_remuxes).
// Where both are there, the written key's value counts and the other is dropped (logged when `log`).
nlohmann::ordered_json with_written_keys(nlohmann::ordered_json data, bool log);

}  // namespace vml

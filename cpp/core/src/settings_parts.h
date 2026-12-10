#pragma once
// What settings.cpp shares with settings_transfer.cpp and
// segment_profiles.cpp. Private to vml_core.

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>

namespace vml {

struct Settings;

// Where a setting goes when the settings are taken to another PC
// (settings_transfer.h). Each one's is on its line of settings.cpp's table.
enum class SettingScope {
    everywhere,  // with every export
    this_pc,     // this PC's (folders, GPU, window, looks picked for this PC's paths): with a complete export alone
    profile,     // the weak segment profiles: imported as profiles, each name asked about, never as settings
    service,     // a notification service's switch and where it sends, and how its key is stored: with no export.
                 // They go with its key: taken from another PC beside this one's key, a token would be sent to the
                 // other PC's server
    secret,      // a notification service's key, or an address or header with one in it: with no export, never logged
};
// The setting `key`'s; everywhere for a key that is no setting.
SettingScope scope_of(std::string_view key);

// The settings as settings.json holds them, by key, in its order. The
// changed keys and mouse gestures are objects it holds only once one is
// changed: left out while empty, or kept as {}.
enum class EmptyObjects { left_out, kept };
nlohmann::ordered_json settings_object(const Settings& settings, EmptyObjects empty_objects);

// Whether `value` is a whole number an int holds. A larger one would be read
// as another number.
bool fits_int(const nlohmann::ordered_json& value);

// Whether the setting `key` can hold `value`, as its value in a settings
// file: what Settings::from_object_text takes, rather than leave the default.
// True for a key that is no setting.
bool setting_fits(const std::string& key, const nlohmann::ordered_json& value);

}  // namespace vml

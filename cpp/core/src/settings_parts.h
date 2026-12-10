#pragma once
// What settings.cpp shares with settings_transfer.cpp and
// segment_profiles.cpp. Private to vml_core.

#include <nlohmann/json.hpp>

#include <string>

namespace vml {

// Whether `value` is a whole number an int holds. A larger one would be read
// as another number.
bool fits_int(const nlohmann::ordered_json& value);

// Whether the setting `key` can hold `value`, as its value in a settings
// file: what Settings::from_object_text takes, rather than leave the default.
// True for a key that is no setting.
bool setting_fits(const std::string& key, const nlohmann::ordered_json& value);

}  // namespace vml

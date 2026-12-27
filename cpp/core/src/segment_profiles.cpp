#include "vml/segment_profiles.h"
#include "settings_parts.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "vml/python_text.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

bool same_name(std::string_view a, std::string_view b) {
    return ascii_lower(python_strip(a)) == ascii_lower(python_strip(b));
}

SegmentRules rules_of(const Json& profile) {
    std::vector<std::string> conditions;
    if (const auto found = profile.find("conditions"); found != profile.end() && found->is_array()) {
        for (const Json& condition : *found) {
            if (condition.is_string()) {
                conditions.push_back(condition.get<std::string>());
            }
        }
    }
    const auto boolean = [&profile](const char* key) {
        const auto found = profile.find(key);
        return found != profile.end() && found->is_boolean() && found->get<bool>();
    };
    const auto number = [&profile](const char* key, int otherwise) {
        const auto found = profile.find(key);
        return found != profile.end() && fits_int(*found) ? found->get<int>() : otherwise;
    };
    return saved_segment_rules(conditions, boolean("all"), number("min_frames", 1), number("merge_frames", 0));
}

SegmentProfile default_profile(const Settings& settings) {
    return {"", saved_segment_rules(settings.weak_segment_conditions, settings.weak_segments_all,
                                    settings.weak_segment_min_frames, settings.weak_segment_merge_frames)};
}

bool is_default(std::string_view name) {
    return python_strip(name).empty() || same_name(name, default_segment_name);
}

}  // namespace

std::vector<SegmentProfile> segment_profiles(const Settings& settings) {
    std::vector<SegmentProfile> profiles;
    profiles.push_back(default_profile(settings));
    read_segment_profiles(Json::parse(settings.weak_segment_profiles_json, nullptr, false), profiles);
    return profiles;
}

void read_segment_profiles(const Json& list, std::vector<SegmentProfile>& profiles) {
    if (!list.is_array()) return;
    std::unordered_set<std::string> named;
    for (const auto& item : list) {
        const auto field = item.find("name");
        if (field == item.end() || !field->is_string()) continue;
        const auto name = python_strip(field->get_ref<const std::string&>());
        if (is_default(name)) {
            if (profiles.empty() || !profiles.front().name.empty()) {
                profiles.insert(profiles.begin(), SegmentProfile{"", rules_of(item)});
            }
        } else if (named.insert(ascii_lower(name)).second) {
            profiles.push_back({std::string(name), rules_of(item)});
        }
    }
}

Json segment_profile_json(const SegmentProfile& profile) {
    return Json{{"name", profile.name.empty() ? std::string(default_segment_name) : profile.name},
                {"conditions", condition_texts(profile.rules.conditions)},
                {"all", profile.rules.all},
                {"min_frames", profile.rules.min_frames},
                {"merge_frames", profile.rules.merge_frames}};
}

std::optional<std::size_t> segment_profile_index(const std::vector<SegmentProfile>& profiles, std::string_view name) {
    if (is_default(name)) name = {};
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (same_name(profiles[i].name, name)) return i;
    }
    return std::nullopt;
}

std::pair<std::vector<SegmentProfile>, std::size_t> selected_segment_profiles(const Settings& settings) {
    auto profiles = segment_profiles(settings);
    const auto active = segment_profile_index(profiles, settings.weak_segment_profile).value_or(0);
    return {std::move(profiles), active};
}

std::optional<SegmentProfile> segment_profile_named(const Settings& settings, std::string_view name) {
    if (is_default(name)) return default_profile(settings);
    auto profiles = segment_profiles(settings);
    if (auto index = segment_profile_index(profiles, name)) return std::move(profiles[*index]);
    return std::nullopt;
}

SegmentProfile segment_profile_in_use(const Settings& settings) {
    if (is_default(settings.weak_segment_profile)) return default_profile(settings);
    auto [profiles, active] = selected_segment_profiles(settings);
    return std::move(profiles[active]);
}

void store_segment_profiles(Settings& settings, const std::vector<SegmentProfile>& profiles) {
    Json list = Json::array();
    for (const SegmentProfile& profile : profiles) {
        if (profile.name.empty()) {
            settings.weak_segment_conditions = condition_texts(profile.rules.conditions);
            settings.weak_segments_all = profile.rules.all;
            settings.weak_segment_min_frames = profile.rules.min_frames;
            settings.weak_segment_merge_frames = profile.rules.merge_frames;
            continue;
        }
        list.push_back(segment_profile_json(profile));
    }
    settings.weak_segment_profiles_json = list.dump();
}

void store_segment_profile(Settings& settings, const std::string& name, const SegmentRules& rules) {
    std::vector<SegmentProfile> profiles = segment_profiles(settings);
    const auto found = segment_profile_index(profiles, name);
    SegmentRules kept = rules;
    kept.ranges.clear();
    if (found) {
        profiles[*found].rules = std::move(kept);
    } else {
        profiles.push_back({name, std::move(kept)});
    }
    store_segment_profiles(settings, profiles);
}

void rename_segment_profile(Settings& settings, const std::string& from, const std::string& to) {
    auto [profiles, active] = selected_segment_profiles(settings);
    const bool in_use = profiles[active].name == from;
    const auto renamed = std::ranges::find(profiles, from, &SegmentProfile::name);
    if (from.empty() || renamed == profiles.end()) {
        return;
    }
    renamed->name = to;
    store_segment_profiles(settings, profiles);
    if (in_use) {
        settings.weak_segment_profile = to;
    }
}

void delete_segment_profile(Settings& settings, const std::string& name) {
    if (name.empty()) {
        return;
    }
    auto [profiles, active] = selected_segment_profiles(settings);
    const bool in_use = profiles[active].name == name;
    std::erase_if(profiles, [&name](const SegmentProfile& profile) { return profile.name == name; });
    store_segment_profiles(settings, profiles);
    if (in_use) {
        settings.weak_segment_profile.clear();
    }
}

bool segment_profile_name_free(const std::vector<SegmentProfile>& profiles, std::string_view name) {
    return !python_strip(name).empty() && name.find(',') == std::string_view::npos &&
           !same_name(name, default_segment_name) &&
           std::none_of(profiles.begin(), profiles.end(),
                        [name](const SegmentProfile& profile) { return same_name(profile.name, name); });
}

}  // namespace vml

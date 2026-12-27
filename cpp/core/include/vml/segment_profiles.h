// Named weak-segment rule profiles stored in Settings: the Default profile
// lives in `weak_segment_*`, additional profiles in `weak_segment_profiles`,
// and the active selection in `weak_segment_profile` (used by reports,
// post-run exports, and CLI `--segments saved`).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/settings.h"
#include "vml/weak_frames.h"

namespace vml {

struct SegmentProfile {
    std::string name;  // "" for Default
    SegmentRules rules;
};

// Returns all profiles (Default first, then saved custom profiles). Drops
// unnamed or duplicate-named entries (case-insensitive, including "Default").
std::vector<SegmentProfile> segment_profiles(const Settings& settings);

// The selected index falls back to Default if the named profile no longer exists.
std::pair<std::vector<SegmentProfile>, std::size_t> selected_segment_profiles(const Settings& settings);

// Search a parsed list without a fallback. Standalone imports may omit Default.
std::optional<std::size_t> segment_profile_index(const std::vector<SegmentProfile>& profiles, std::string_view name);

// Looks up a profile by name (case-insensitive; "" or "Default" returns Default), or nullopt.
std::optional<SegmentProfile> segment_profile_named(const Settings& settings, std::string_view name);

// Returns the active profile (`weak_segment_profile`), falling back to Default.
SegmentProfile segment_profile_in_use(const Settings& settings);

// Writes `profiles` into `settings` ("" into `weak_segment_*`, others into
// `weak_segment_profiles` in order, without ranges).
void store_segment_profiles(Settings& settings, const std::vector<SegmentProfile>& profiles);

// Updates or appends profile `name` ("" for Default) with `rules` in `settings`.
void store_segment_profile(Settings& settings, const std::string& name, const SegmentRules& rules);

// Renames profile `from`, or deletes profile `name`, neither of them Default. One in use stays so under its new
// name; Default is used in place of one deleted.
void rename_segment_profile(Settings& settings, const std::string& from, const std::string& to);
void delete_segment_profile(Settings& settings, const std::string& name);

// True if `name` is valid and unused among `profiles`: non-blank, contains no
// comma (CLI `--segments profile:NAME,...` delimits on commas), and does not
// collide with "Default" or an existing profile (case-insensitive). Existing
// profiles with commas remain readable and renameable.
bool segment_profile_name_free(const std::vector<SegmentProfile>& profiles, std::string_view name);

}  // namespace vml

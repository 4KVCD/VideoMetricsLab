#include "vml/settings.h"
#include "settings_parts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

#include "vml/app_log.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"
#include "vml/notifications.h"
#include "vml/options.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/settings_keys.h"
#include "vml/stored_file.h"
#include "vml/temp_files.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml {

Settings::Settings()
    : hidden_metrics(metrics_hidden_at_first()),
      notify_title(standard_notification_title),
      notify_message(standard_notification_message),
      notify_video_line(standard_notification_video_line) {
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane()) {
            // vmaf_hdr is off by default because it only scores PQ (HDR10) videos and fails on SDR.
            default_compute_metrics.emplace(std::string(metric.key), metric.key != "vmaf_hdr");
        }
    }
}

namespace {

using Json = nlohmann::ordered_json;

// Raw JSON string wrappers stored on Settings: JsonList serializes as a JSON array of objects,
// and JsonObject serializes as a JSON object (omitted from settings.json while empty).
struct JsonList {
    std::string Settings::*text;
    bool operator==(const JsonList&) const = default;
};
struct JsonObject {
    std::string Settings::*text;
    bool operator==(const JsonObject&) const = default;
};
// Every persistable Settings field.
using Field =
    std::variant<bool Settings::*, int Settings::*, std::string Settings::*, std::vector<std::string> Settings::*,
                 std::vector<int> Settings::*, JsonList, JsonObject, DeviceChoices Settings::*>;

// Schema table mapping settings.json keys (in output order) to Settings members and export scopes.
struct KeyedField {
    std::string_view key;
    Field field;
    SettingScope scope = SettingScope::everywhere;
};
using enum SettingScope;
constexpr const char* devices_key = "metric_devices";
constexpr KeyedField saved_fields[] = {
    {"ffmpeg_dir", &Settings::ffmpeg_dir, this_pc},
    {"cache_dir", &Settings::cache_dir, this_pc},
    {"export_dir", &Settings::export_dir, this_pc},
    {"export_items", &Settings::export_items},
    {"export_formats", &Settings::export_formats},
    {"export_zip", &Settings::export_zip},
    {"quick_save_formats", &Settings::quick_save_formats},
    {"after_run_export", &Settings::after_run_export},
    {"after_run_place", &Settings::after_run_place},
    {"default_gpu_decode", &Settings::default_gpu_decode},
    {devices_key, &Settings::default_devices},
    {"film_grain_default", &Settings::film_grain_default},
    {"graph_metric", &Settings::graph_metric},
    {"graph_worst_frames", &Settings::graph_worst_frames},
    {"sync_metric_across_tabs", &Settings::sync_metric_across_tabs},
    {"graph_readout", &Settings::graph_readout},
    {"graph_readout_corner", &Settings::graph_readout_corner},
    {"graph_readout_flip", &Settings::graph_readout_flip},
    {"readout_text", &Settings::readout_text},
    {"readout_text_custom", &Settings::readout_text_custom},
    {"graph_palette", &Settings::graph_palette},
    {"graph_line_width", &Settings::graph_line_width},
    {"graph_video_looks", &Settings::graph_video_looks, this_pc},
    {"weak_segment_conditions", &Settings::weak_segment_conditions, profile},
    {"weak_segments_all", &Settings::weak_segments_all, profile},
    {"weak_segment_min_frames", &Settings::weak_segment_min_frames, profile},
    {"weak_segment_merge_frames", &Settings::weak_segment_merge_frames, profile},
    {"weak_segment_profiles", JsonList{&Settings::weak_segment_profiles_json}, profile},
    {"weak_segment_profile", &Settings::weak_segment_profile, profile},
    {"more_gpu_metrics_at_once", &Settings::more_gpu_metrics_at_once},
    {"gpu", &Settings::gpu, this_pc},
    {"vvc_decode_on_gpu", &Settings::vvc_decode_on_gpu},
    {"recognise_test_remuxes", &Settings::recognise_test_remuxes},
    {"use_cache", &Settings::use_cache},
    {"check_frame_counts", &Settings::check_frame_counts},
    {"align_by_content", &Settings::align_by_content},
    {"align_whole_video", &Settings::align_whole_video},
    {"check_for_updates", &Settings::check_for_updates},
    {"confirm_close_during_run", &Settings::confirm_close_during_run},
    {"keyboard_shortcuts", &Settings::keyboard_shortcuts},
    {"key_bindings", JsonObject{&Settings::key_bindings_json}},
    {"mouse_bindings", JsonObject{&Settings::mouse_bindings_json}},
    {"skipped_update_version", &Settings::skipped_update_version},
    {"opened_update_notice", &Settings::opened_update_notice},
    {"metrics_hint_shown", &Settings::metrics_hint_shown},
    {"language", &Settings::language},
    {"theme", &Settings::theme},
    {"accent_colour", &Settings::accent_colour},
    {"light_look", &Settings::light_look},
    {"dark_look", &Settings::dark_look},
    {"video_names", &Settings::video_names},
    {"video_name_start", &Settings::video_name_start},
    {"video_name_end", &Settings::video_name_end},
    {"remember_window_position", &Settings::remember_window_position},
    {"remember_window_size", &Settings::remember_window_size},
    {"window_width", &Settings::window_width, this_pc},
    {"window_height", &Settings::window_height, this_pc},
    {"window_geometry", &Settings::window_geometry, this_pc},
    {"window_place", &Settings::window_place, this_pc},
    {"last_reference_dir", &Settings::last_reference_dir, this_pc},
    {"last_test_dir", &Settings::last_test_dir, this_pc},
    {"remember_videos", &Settings::remember_videos},
    {"remembered_reference", &Settings::remembered_reference, this_pc},
    {"remembered_tests", &Settings::remembered_tests, this_pc},
    {"highlight_best_worst", &Settings::highlight_best_worst},
    {"frame_preview_color_mode", &Settings::frame_preview_color_mode},
    {"compare_decoded_videos", &Settings::compare_decoded_videos},
    {"compare_loop", &Settings::compare_loop},
    {"compare_loop_before_ms", &Settings::compare_loop_before_ms},
    {"compare_loop_after_ms", &Settings::compare_loop_after_ms},
    {"export_graph_theme", &Settings::export_graph_theme},
    {"export_graph_background", &Settings::export_graph_background},
    {"export_graph_text", &Settings::export_graph_text},
    {"hidden_metrics", &Settings::hidden_metrics},
    {"show_yuv_planes", &Settings::show_yuv_planes},
    {"listed_metrics", &Settings::listed_metrics},
    {"metric_order", &Settings::metric_order},
    {"cvvdp_presets", JsonList{&Settings::cvvdp_presets_json}},
    {"cvvdp_default_preset", &Settings::cvvdp_default_preset},
    {"notify_finished", &Settings::notify_finished},
    {"notify_with_failures", &Settings::notify_with_failures},
    {"notify_cancelled", &Settings::notify_cancelled},
    {"notify_min_minutes", &Settings::notify_min_minutes},
    {"notify_title", &Settings::notify_title},
    {"notify_message", &Settings::notify_message},
    {"notify_video_line", &Settings::notify_video_line},
    {"notify_secrets_encrypted", &Settings::notify_secrets_encrypted, service},
    {"pushover_enabled", &Settings::pushover_enabled, service},
    {"pushover_user", &Settings::pushover_user, secret},
    {"pushover_token", &Settings::pushover_token, secret},
    {"pushover_priority", &Settings::pushover_priority},
    {"discord_enabled", &Settings::discord_enabled, service},
    {"discord_webhook", &Settings::discord_webhook, secret},
    {"discord_mention", &Settings::discord_mention, service},
    {"discord_mention_when", &Settings::discord_mention_when},
    {"discord_silent", &Settings::discord_silent},
    {"gotify_enabled", &Settings::gotify_enabled, service},
    {"gotify_url", &Settings::gotify_url, service},
    {"gotify_token", &Settings::gotify_token, secret},
    {"gotify_priority", &Settings::gotify_priority},
    {"ntfy_enabled", &Settings::ntfy_enabled, service},
    {"ntfy_url", &Settings::ntfy_url, service},
    {"ntfy_topic", &Settings::ntfy_topic, secret},
    {"ntfy_token", &Settings::ntfy_token, secret},
    {"ntfy_priority", &Settings::ntfy_priority},
    {"pushbullet_enabled", &Settings::pushbullet_enabled, service},
    {"pushbullet_token", &Settings::pushbullet_token, secret},
    {"pushbullet_device", &Settings::pushbullet_device, service},
    {"slack_enabled", &Settings::slack_enabled, service},
    {"slack_webhook", &Settings::slack_webhook, secret},
    {"telegram_enabled", &Settings::telegram_enabled, service},
    {"telegram_token", &Settings::telegram_token, secret},
    {"telegram_chat", &Settings::telegram_chat, service},
    {"telegram_silent", &Settings::telegram_silent},
    {"webhook_enabled", &Settings::webhook_enabled, service},
    {"webhook_url", &Settings::webhook_url, secret},
    {"webhook_header", &Settings::webhook_header, secret},
    {"saved_results_column_widths", &Settings::saved_results_column_widths},
    {"saved_results_hidden_columns", &Settings::saved_results_hidden_columns},
    {"saved_score_versions", &Settings::saved_score_versions},
    {"saved_score_pick", &Settings::saved_score_pick},
    {"saved_score_device", &Settings::saved_score_device},
    {"saved_score_engine", &Settings::saved_score_engine},
    {"saved_details_columns", &Settings::saved_details_columns},
};

// Compile-time check ensuring no JSON key or Settings member is registered twice.
constexpr bool each_once(std::span<const KeyedField> fields) {
    for (std::size_t i = 0; i < fields.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (fields[i].key == fields[j].key || fields[i].field == fields[j].field) {
                return false;
            }
        }
    }
    return true;
}
static_assert(each_once(saved_fields), "a key or a member stands twice in saved_fields");

// Looks up the Field descriptor for `key`, or nullptr if unknown.
const Field* field_of(std::string_view key) {
    const auto found = std::ranges::find(saved_fields, key, &KeyedField::key);
    return found != std::end(saved_fields) ? &found->field : nullptr;
}

// Returns true if `value` is a JSON array whose elements all satisfy `fits`.
bool is_list_of(const Json& value, bool (*fits)(const Json&)) {
    return value.is_array() && std::all_of(value.begin(), value.end(), fits);
}

// If `key` is "default_compute_<metric>" for a non-plane metric, returns `<metric>`.
std::optional<std::string_view> default_compute_metric(std::string_view key) {
    if (!key.starts_with(default_compute_prefix)) {
        return std::nullopt;
    }
    const std::string_view suffix = key.substr(default_compute_prefix.size());
    const MetricDefinition* metric = find_metric(suffix);
    if (metric == nullptr || metric->is_plane()) {
        return std::nullopt;
    }
    return metric->key;
}

// Output order for "default_compute_<key>" in settings.json: preserves the historical
// order of the original 23 metrics, followed by any newly registered non-plane metrics.
const std::vector<std::string_view>& default_compute_order() {
    static const std::vector<std::string_view> order = [] {
        constexpr std::string_view legacy[] = {
            "psnr",       "ssim",        "xpsnr",      "psnr_yuv", "psnr_yuv_mse", "vmaf_yuv",
            "ssim_yuv",   "ms_ssim",     "ms_ssim_yuv", "psnr_hvs", "cambi",        "ciede2000",
            "vmaf",       "vmaf_neg",    "vmaf_v1",    "vmaf_hdr", "3ssim",        "hdr_psnr",
            "hdr_ssim",   "hdr_ms_ssim", "ssimulacra2", "butteraugli", "cvvdp",
        };
        std::vector<std::string_view> keys;
        for (const std::string_view key : legacy) {
            if (const MetricDefinition* metric = find_metric(key); metric != nullptr && !metric->is_plane()) {
                keys.push_back(metric->key);
            }
        }
        for (const MetricDefinition& metric : metrics()) {
            if (!metric.is_plane() && std::ranges::find(keys, metric.key) == keys.end()) {
                keys.push_back(metric.key);
            }
        }
        return keys;
    }();
    return order;
}

// Returns the expected type name (Python style, rejecting bool as int) if `value` has
// the wrong type for `key`, or nullopt if valid or `key` is unknown.
std::optional<std::string> misfit(const std::string& key, const Json& value) {
    if (default_compute_metric(key).has_value()) {
        return value.is_boolean() ? std::nullopt : std::optional<std::string>("<class 'bool'>");
    }
    const Field* const found = field_of(key);
    if (found == nullptr) {
        return std::nullopt;
    }
    const Field& field = *found;
    if (std::holds_alternative<JsonList>(field)) {
        const bool fits = is_list_of(value, [](const Json& item) { return item.is_object(); });
        return fits ? std::nullopt : std::optional<std::string>("list[dict]");
    }
    if (std::holds_alternative<JsonObject>(field)) {
        return value.is_object() ? std::nullopt : std::optional<std::string>("dict");
    }
    if (std::holds_alternative<DeviceChoices Settings::*>(field)) {
        const bool fits = value.is_object() && std::ranges::all_of(value, &Json::is_string);
        return fits ? std::nullopt : std::optional<std::string>("dict[str, str]");
    }
    if (std::holds_alternative<bool Settings::*>(field)) {
        return value.is_boolean() ? std::nullopt : std::optional<std::string>("<class 'bool'>");
    }
    if (std::holds_alternative<int Settings::*>(field)) {
        if (value.is_number_integer() && !fits_int(value)) {
            return "number this app can hold";
        }
        return fits_int(value) ? std::nullopt : std::optional<std::string>("<class 'int'>");
    }
    if (std::holds_alternative<std::string Settings::*>(field)) {
        return value.is_string() ? std::nullopt : std::optional<std::string>("<class 'str'>");
    }
    if (std::holds_alternative<std::vector<std::string> Settings::*>(field)) {
        const bool fits = is_list_of(value, [](const Json& item) { return item.is_string(); });
        return fits ? std::nullopt : std::optional<std::string>("list[str]");
    }
    return is_list_of(value, fits_int) ? std::nullopt : std::optional<std::string>("list[int]");
}

// Overload set helper for std::visit.
template <typename... Cases>
struct Overloaded : Cases... {
    using Cases::operator()...;
};

// Assigns a pre-validated JSON value into `settings` via `field`.
void set_field(Settings& settings, const Field& field, const Json& value) {
    const auto set = Overloaded{
        [&](JsonList list) { settings.*list.text = value.dump(); },
        [&](JsonObject object) { settings.*object.text = value.dump(); },
        [&](auto member) { value.get_to(settings.*member); },
    };
    std::visit(set, field);
}

// Serializes one field to JSON (returns nullopt for empty JsonObject maps).
std::optional<Json> saved_value(const Settings& settings, const Field& field) {
    const auto value = Overloaded{
        [&](JsonList list) -> std::optional<Json> {
            Json items = Json::parse(settings.*list.text, nullptr, false);
            return items.is_array() ? std::move(items) : Json::array();
        },
        [&](JsonObject object) -> std::optional<Json> {
            Json changed = Json::parse(settings.*object.text, nullptr, false);
            return changed.is_object() && !changed.empty() ? std::optional(std::move(changed)) : std::nullopt;
        },
        [&](auto member) -> std::optional<Json> { return Json(settings.*member); },
    };
    return std::visit(value, field);
}

// Logs a warning for a mistyped setting; redacts secret values to their JSON type only.
void log_unfit(const std::string& name, const Json& value, const std::string& kind) {
    const std::string held = scope_of(name) == SettingScope::secret ? std::string("a JSON ") + value.type_name()
                                                                    : python_repr_of(value);
    app_log::write(app_log::Level::warning, "vml.settings",
                   "Settings: " + name + " is " + held + ", not a " + kind + "; left out");
}

// Calls `act` with what `field` holds in each of `settings`.
auto with_values(const Field& field, const auto& act, auto&... settings) {
    const auto values = Overloaded{
        [&](JsonList list) { return act(settings.*list.text...); },
        [&](JsonObject object) { return act(settings.*object.text...); },
        [&](auto member) { return act(settings.*member...); },
    };
    return std::visit(values, field);
}

bool differs(const Settings& a, const Settings& b, const Field& field) {
    return with_values(field, [](const auto& in_a, const auto& in_b) { return in_a != in_b; }, a, b);
}

void copy_setting(const Settings& from, Settings& into, const Field& field) {
    with_values(field, [](const auto& value, auto& copy) { copy = value; }, from, into);
}

// Drops click="play_pause" when double_click is still bound, returning true if modified.
bool drop_click_play_pause(Json& bindings) {
    const auto click = bindings.find("click");
    if (click == bindings.end() || *click != "play_pause") {
        return false;
    }
    const auto double_click = bindings.find("double_click");
    if (double_click != bindings.end() && *double_click == "") {
        return false;
    }
    bindings.erase("click");
    return true;
}

void log_click_dropped() {
    app_log::write(app_log::Level::warning, "vml.settings",
                   "Mouse bindings: the click's play_pause left out, as the double-click has an action");
}

}  // namespace

bool fits_int(const nlohmann::ordered_json& value) {
    if (value.is_number_unsigned()) {
        return std::in_range<int>(value.get<std::uint64_t>());
    }
    return value.is_number_integer() && std::in_range<int>(value.get<std::int64_t>());
}

bool setting_fits(const std::string& key, const nlohmann::ordered_json& value) { return !misfit(key, value); }

// The keys written in British spelling, by the American spelling a person may type for them.
constexpr std::pair<std::string_view, std::string_view> typed_keys[] = {
    {"accent_color", "accent_colour"},
    {"notify_canceled", "notify_cancelled"},
    {"recognize_test_remuxes", "recognise_test_remuxes"},
};

namespace {

// Migrates legacy per-metric GPU settings (up to v3.3: default_<key>_on_gpu and default_vship_build)
// into the unified `devices` map. Metrics without an explicit entry inherit from MetricDefinition::chosen_with.
void complete_metric_devices(Json& data) {
    constexpr const char* older_vship_key = "default_vship_build";
    const auto older_key = [](std::string_view key) { return "default_" + std::string(key) + "_on_gpu"; };
    const std::vector<std::string_view>& keys = metrics_with_a_device();
    const auto there = data.find(devices_key);
    const bool chosen = there != data.end();
    if (chosen ? misfit(devices_key, *there).has_value()
               : !data.contains(older_vship_key) && std::ranges::none_of(keys, [&](std::string_view key) {
                     return data.contains(older_key(key));
                 })) {
        return;  // nothing chosen yet, or not to be read
    }
    const Json written = chosen ? *there : Json::object();
    const auto older_vship = data.find(older_vship_key);
    DeviceChoices devices;
    written.get_to(devices);
    for (const std::string_view key : keys) {
        if (written.contains(key)) {
            continue;
        }
        const std::string_view with = metric_definition(key).chosen_with;
        MetricDevice device = with.empty() ? MetricDevice::gpu : devices.of(with);
        if (const auto older = data.find(older_key(key)); older != data.end() && older->is_boolean()) {
            device = older->get<bool>() ? MetricDevice::gpu : MetricDevice::cpu;
        }
        if (is_vship_metric(key) && device == MetricDevice::gpu && older_vship != data.end() &&
            older_vship->is_string()) {
            device = device_of_build(vship_build_from(older_vship->get<std::string>()));
        }
        devices.set(key, device);
    }
    data[devices_key] = devices;
}

// When both spellings occur, the written key wins.
void migrate_keys(Json& data, bool log) {
    for (const auto& [typed, written] : typed_keys) {
        const std::string typed_key(typed);
        const std::string written_key(written);
        const auto found = data.find(typed_key);
        if (found == data.end()) continue;
        Json value = std::move(*found);
        data.erase(found);
        if (!data.contains(written_key)) {
            data[written_key] = std::move(value);
        } else if (log) {
            app_log::write(app_log::Level::warning, "vml.settings",
                           "Settings: " + typed_key + " is left out: " + written_key +
                               ", its name as written, is there too");
        }
    }
    complete_metric_devices(data);
}

}  // namespace

std::string mouse_bindings_without_clash(const std::string& json) {
    Json data = Json::parse(json, nullptr, false);
    if (!data.is_object() || !drop_click_play_pause(data)) {
        return json;
    }
    log_click_dropped();
    return data.dump();
}

SettingScope scope_of(std::string_view key) {
    const auto* const found = std::ranges::find(saved_fields, key, &KeyedField::key);
    return found != std::end(saved_fields) ? found->scope : SettingScope::everywhere;
}

const std::vector<std::pair<std::string_view, std::string Settings::*>>& secret_settings() {
    static const std::vector<std::pair<std::string_view, std::string Settings::*>> secrets = [] {
        std::vector<std::pair<std::string_view, std::string Settings::*>> list;
        for (const KeyedField& setting : saved_fields) {
            if (setting.scope == SettingScope::secret) {
                list.emplace_back(setting.key, std::get<std::string Settings::*>(setting.field));
            }
        }
        return list;
    }();
    return secrets;
}

const std::vector<std::string>& export_item_keys() {
    static const std::vector<std::string> items{"results",      "frames",       "score_summary", "graphs",
                                                "worst_frames", "weak_segments"};
    return items;
}

const std::vector<std::string>& export_format_keys() {
    static const std::vector<std::string> formats{"json", "csv"};
    return formats;
}

std::vector<std::string> exported_items(const Settings& settings) {
    const bool written = !settings.export_formats.empty();
    std::vector<std::string> items;
    for (const std::string& item : settings.export_items) {
        if (written || item == "graphs") {  // graphs are PNGs; all other items need a JSON/CSV format
            items.push_back(item);
        }
    }
    return items;
}

namespace {

// Hides newly added opt-in metrics (not yet in listed_metrics) and enables their
// default compute flag so unhiding them in Add/Remove Metrics starts scoring them.
void hide_new_metrics(Settings& settings) {
    const auto has = [](const std::vector<std::string>& keys, std::string_view key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };
    for (const std::string& key : metrics_hidden_at_first()) {
        if (has(settings.listed_metrics, key)) {
            continue;
        }
        if (!has(settings.hidden_metrics, key)) {
            settings.hidden_metrics.push_back(key);
        }
        if (bool* compute = settings.default_compute(key)) {
            *compute = true;
        }
    }
}

// Restricts the settings directory to owner-only permissions (0700 on POSIX) because
// notification secrets are stored in plaintext where OS encryption is unavailable.
// On Windows, user profile ACLs already enforce privacy.
void keep_folder_private(const std::filesystem::path& folder) {
    std::error_code ignored;
    std::filesystem::permissions(folder, std::filesystem::perms::group_all | std::filesystem::perms::others_all,
                                 std::filesystem::perm_options::remove, ignored);
}

// Formats a JSON parse error as line/column without quoting file text (nlohmann's
// "last read" snippet could leak plaintext notification keys or webhook URLs into logs).
std::string where_unreadable(const std::string& text, const Json::exception& error) {
    const auto* parse = dynamic_cast<const Json::parse_error*>(&error);
    if (parse == nullptr || parse->byte == 0) {
        return "it isn't JSON";
    }
    // parse->byte is 1-based, matching nlohmann's line/column reporting.
    const std::size_t end = std::min<std::size_t>(parse->byte - 1, text.size());
    const auto before = text.begin() + static_cast<std::ptrdiff_t>(end);
    const auto lines = static_cast<std::size_t>(std::count(text.begin(), before, '\n'));
    const std::size_t line_start = lines == 0 ? 0 : text.rfind('\n', end - 1) + 1;
    return "it isn't JSON at line " + std::to_string(lines + 1) + ", column " + std::to_string(end - line_start + 1);
}

// Parses `file_text` as a JSON object; throws std::runtime_error with a redacted location on failure.
Json object_in(const std::string& file_text) {
    const std::string text = python_json_readable(file_text);
    try {
        if (Json data = Json::parse(text); data.is_object()) {
            return data;
        }
    } catch (const Json::exception& error) {
        throw std::runtime_error(where_unreadable(text, error));
    }
    throw std::runtime_error("it is not a settings file (no JSON object)");
}

Settings read_settings_text(const std::string& text) {
    Json data = object_in(text);
    return read_settings_object(data);
}

}  // namespace

Settings read_settings_object(Json& data, bool log) {
    migrate_keys(data, log);
    Settings settings = Settings::defaults();
    for (auto item = data.begin(); item != data.end(); ++item) {
        if (const std::optional<std::string> kind = misfit(item.key(), item.value())) {
            if (log) {
                log_unfit(item.key(), item.value(), *kind);
            }
        } else if (const std::optional<std::string_view> metric = default_compute_metric(item.key())) {
            settings.set_default_compute(*metric, item.value().get<bool>());
        } else if (const Field* field = field_of(item.key())) {
            if (item.key() == "mouse_bindings") {
                // Import conflict reporting still needs the original binding.
                Json bindings = item.value();
                if (drop_click_play_pause(bindings) && log) log_click_dropped();
                set_field(settings, *field, bindings);
            } else {
                set_field(settings, *field, item.value());
            }
        }
    }
    if (!data.contains("remember_window_position")) {
        // Legacy migration: window position and size previously shared one toggle.
        settings.remember_window_position = settings.remember_window_size;
    }
    if (settings.theme == "mocha") {  // legacy migration: Mocha became a dark look
        settings.theme = "dark";
        settings.dark_look = "mocha";
    }
    hide_new_metrics(settings);
    return settings;
}

namespace {

// Returns true if `file_text` contains only whitespace or NUL bytes (e.g. power-loss truncation).
bool holds_nothing(const std::string& file_text) {
    constexpr std::string_view nothing(" \t\r\n\0", 5);
    return file_text.find_first_not_of(nothing) == std::string::npos;
}

// Result of backing up a corrupt settings.json beside the original.
enum class DamagedCopy {
    kept,          // saved to settings.json.unreadable
    none_to_keep,  // file was empty / all-NUL
    earlier_kept,  // preserved an existing settings.json.unreadable backup
    failed,        // no backup made; do not overwrite original
};

// Backs up a corrupt settings.json to `settings.json.unreadable` (preserving any earlier
// non-empty backup so the user's original settings aren't overwritten by a second failure).
DamagedCopy keep_damaged(const std::filesystem::path& path, const std::string& file_text, const std::string& why) {
    const app_log::Logger log("vml.settings");
    if (holds_nothing(file_text)) {
        log.warning("The settings could not be read, and the defaults are used: the file is empty");
        return DamagedCopy::none_to_keep;
    }
    std::filesystem::path copy = path;
    copy += ".unreadable";
    const StoredText earlier = read_stored_text(copy);
    if (earlier.state == StoredState::read && !holds_nothing(earlier.text) && earlier.text != file_text) {
        log.warning("The settings could not be read, and the defaults are used (no copy kept, as " +
                    platform::path_text(copy) + " has an earlier one's): " + why);
        return DamagedCopy::earlier_kept;
    }
    try {
        if (earlier.state == StoredState::unreadable) {
            throw std::runtime_error(platform::path_text(copy) + " could not be read, and may hold an earlier one's");
        }
        replace_private_file(copy, [&file_text] { return file_text; });
    } catch (const std::runtime_error& error) {
        log.warning("The settings could not be read, and the defaults are used: " + why +
                    "; the file is left as it is, as no copy of it could be kept: " + error.what());
        return DamagedCopy::failed;
    }
    log.warning("The settings could not be read, and the defaults are used (copy kept as " +
                platform::path_text(copy) + "): " + why);
    return DamagedCopy::kept;
}

}  // namespace

std::filesystem::path app_data_folder() {
    const std::optional<std::string> chosen = platform::environment_variable(app_data_variable);
    if (chosen && !chosen->empty()) {
        std::error_code ignored;
        const std::filesystem::path folder = platform::path_from_text(*chosen);
        const std::filesystem::path whole = std::filesystem::absolute(folder, ignored);
        return whole.empty() ? folder : whole;
    }
    return platform::home_directory() / ".videometricslab";
}

std::filesystem::path Settings::file() { return app_data_folder() / "settings.json"; }

Settings Settings::defaults() { return Settings{}; }

Settings Settings::load_checked(const std::filesystem::path& path) {
    const StoredText file = read_stored_text(path);
    if (file.state != StoredState::read) {
        std::error_code error;
        const bool other = std::filesystem::exists(path, error) && !std::filesystem::is_regular_file(path, error);
        throw std::runtime_error(platform::path_text(path) +
                                 (other ? ": it is not a settings file (a folder or a device)"
                                        : ": it could not be read (no such file, or no access)"));
    }
    try {
        return read_settings_text(file.text);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(platform::path_text(path) + ": " + error.what());
    }
}

Settings Settings::load() {
    const std::filesystem::path path = file();
    std::error_code ignored;
    std::filesystem::create_directories(path.parent_path(), ignored);
    keep_folder_private(path.parent_path());
    return load_from(path);
}

Settings Settings::load_from(const std::filesystem::path& path, std::chrono::milliseconds patience) {
    constexpr const char* unopened_text =
        "settings.json could not be read as VideoMetricsLab started: the defaults are used, and it is not saved "
        "over until VideoMetricsLab is started again";
    Settings settings = defaults();
    const StoredText file = read_stored_text(path, patience);
    if (file.state == StoredState::missing) {
        return settings;
    }
    if (file.state == StoredState::unreadable) {
        settings.unopened = unopened_text;
        app_log::Logger("vml.settings")
            .warning(platform::path_text(path) +
                     " is there but could not be opened (in use by another program, or no access): the "
                     "defaults are used, and the file is not saved over");
        return settings;
    }
    try {
        return read_settings_text(file.text);
    } catch (const std::runtime_error& error) {
        switch (keep_damaged(path, file.text, error.what())) {
        case DamagedCopy::kept:
            settings.damaged = "settings.json is corrupted: using default settings (corrupted file backed up as "
                               "settings.json.unreadable)";
            break;
        case DamagedCopy::none_to_keep:
            settings.damaged = "settings.json was empty: using default settings";
            break;
        case DamagedCopy::earlier_kept:
            settings.damaged = "settings.json is corrupted again: using default settings (existing "
                               "settings.json.unreadable backup was kept)";
            break;
        case DamagedCopy::failed:
            settings.unopened = unopened_text;
            break;
        }
        return settings;
    }
}

Settings Settings::from_object_text(const std::string& text) {
    try {
        return read_settings_text(text);
    } catch (const std::runtime_error&) {
        return defaults();
    }
}

std::string folder_setting_text(std::string_view text) {
    const auto trimmed = [](std::string_view part) {
        constexpr std::string_view spaces = " \t\r\n";
        const std::size_t start = part.find_first_not_of(spaces);
        if (start == std::string_view::npos) {
            return std::string_view();
        }
        return part.substr(start, part.find_last_not_of(spaces) - start + 1);
    };
    return std::string(trimmed(platform::pasted_path(trimmed(text))));
}

namespace {

// Parses a folder path setting, returning nullopt if blank.
std::optional<std::filesystem::path> folder_of_setting(const std::string& setting) {
    const std::string text = folder_setting_text(setting);
    if (text.empty()) {
        return std::nullopt;
    }
    return platform::path_from_text(text);
}

}  // namespace

std::optional<std::filesystem::path> Settings::ffmpeg_dir_path() const { return folder_of_setting(ffmpeg_dir); }

bool* Settings::default_compute(std::string_view key) {
    const auto found = default_compute_metrics.find(key);
    return found != default_compute_metrics.end() ? &found->second : nullptr;
}

const bool* Settings::default_compute(std::string_view key) const {
    const auto found = default_compute_metrics.find(key);
    return found != default_compute_metrics.end() ? &found->second : nullptr;
}

bool Settings::computes_by_default(std::string_view key) const {
    const bool* const found = default_compute(key);
    return found != nullptr && *found;
}

void Settings::set_default_compute(std::string_view key, bool on) {
    if (bool* const found = default_compute(key)) {
        *found = on;
    }
}

std::optional<std::filesystem::path> Settings::cache_dir_path() const { return folder_of_setting(cache_dir); }

nlohmann::ordered_json settings_object(const Settings& settings, EmptyObjects empty_objects) {
    Json data = Json::object();
    for (const KeyedField& setting : saved_fields) {
        if (std::optional<Json> value = saved_value(settings, setting.field)) {
            data[std::string(setting.key)] = std::move(*value);
        } else if (empty_objects == EmptyObjects::kept) {
            data[std::string(setting.key)] = Json::object();
        }
        if (setting.key == "default_gpu_decode") {
            for (const std::string_view metric : default_compute_order()) {
                data[std::string(default_compute_prefix) + std::string(metric)] = settings.computes_by_default(metric);
            }
        }
    }
    // Extend only the serialized list. Keep unknown entries in their original order.
    auto& listed = data.at("listed_metrics");
    for (const auto& metric : metrics()) {
        if (!metric.is_plane() && std::ranges::find(settings.listed_metrics, metric.key) == settings.listed_metrics.end()) {
            listed.emplace_back(std::string(metric.key));
        }
    }
    return data;
}

std::string Settings::text() const {
    return python_json_dumps(settings_object(*this, EmptyObjects::left_out), 2);
}

namespace {

// Returns true if `written[key]` still equals what `as_read` produced (i.e. unchanged by this save).
bool written_as_read(const Json& written, const std::string& key, const Settings& as_read, const Field& field) {
    const std::optional<Json> read = saved_value(as_read, field);
    const auto found = written.find(key);
    return read.has_value() ? found != written.end() && *found == *read : found == written.end();
}

// Merges changed/imported settings from `now` (relative to `before`) onto the current
// on-disk `path`, preserving unknown keys and untouched mistyped values.
std::string changed_text(const std::filesystem::path& path, const Settings& before, const Settings& now,
                         const std::set<std::string>& imported) {
    const std::runtime_error unread("settings.json could not be read");
    const StoredText found = read_stored_text(path, std::chrono::seconds(1));
    if (found.state == StoredState::missing) {
        return now.text();
    }
    if (found.state == StoredState::unreadable) {
        throw unread;
    }
    Json file;
    try {
        file = object_in(found.text);
    } catch (const std::runtime_error& error) {
        if (keep_damaged(path, found.text, error.what()) == DamagedCopy::failed) {
            throw unread;
        }
        return now.text();
    }
    // A key typed in American spelling is written as its own name (and not kept beside it as an unknown key)
    const Settings as_read = read_settings_object(file, false);
    Settings merged = as_read;
    std::set<std::string> changed = imported;
    for (const KeyedField& setting : saved_fields) {
        if (differs(before, now, setting.field)) {
            changed.emplace(setting.key);
        }
        if (changed.contains(std::string(setting.key))) {
            copy_setting(now, merged, setting.field);
        }
    }
    for (const std::string_view metric : default_compute_order()) {
        const std::string key = std::string(default_compute_prefix) + std::string(metric);
        if (before.computes_by_default(metric) != now.computes_by_default(metric)) {
            changed.insert(key);
        }
        if (changed.contains(key)) {
            merged.set_default_compute(metric, now.computes_by_default(metric));
        }
    }
    Json written = settings_object(merged, EmptyObjects::left_out);
    // Preserve unknown keys (from newer versions) and untouched mistyped values from disk.
    for (const auto& [key, value] : file.items()) {
        if (const std::optional<std::string_view> metric = default_compute_metric(key)) {
            if (misfit(key, value) && !changed.contains(key) &&
                written.contains(key) && written[key] == as_read.computes_by_default(*metric)) {
                written[key] = value;
            }
            continue;
        }
        const Field* const field = field_of(key);
        if (field == nullptr) {
            written[key] = value;
        } else if (misfit(key, value) && !changed.contains(key) && written_as_read(written, key, as_read, *field)) {
            written[key] = value;
        }
    }
    return python_json_dumps(written, 2);
}

// Atomically writes `text()` to `path` with private permissions; returns error message on failure.
std::optional<std::string> save_text(const std::filesystem::path& path, const std::function<std::string()>& text) {
    if (path == Settings::file()) {
        std::error_code ignored;  // directory creation errors surface on the write below
        std::filesystem::create_directories(path.parent_path(), ignored);
        keep_folder_private(path.parent_path());
    }
    try {
        replace_private_file(path, text);
    } catch (const std::exception& error) {
        return std::string("Could not save settings: ") + error.what();
    }
    return std::nullopt;
}

}  // namespace

std::optional<std::string> Settings::save_changes(const Settings& before, const std::filesystem::path& path,
                                                  const std::set<std::string>& imported) const {
    if (!unopened.empty()) {
        return save_to(path);  // delegates refusal when initial load failed
    }
    return save_text(path, [&] { return changed_text(path, before, *this, imported); });
}

std::optional<std::string> Settings::save_to(const std::filesystem::path& path) const {
    if (!unopened.empty()) {
        return "Could not save settings: " + unopened;  // refuse to clobber unread settings with defaults
    }
    return save_text(path, [this] { return text(); });
}

std::set<std::string> Settings::default_extra_metrics() const {
    std::set<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.ffmpeg_binding && *default_compute(metric.key)) {
            keys.emplace(metric.key);
        }
    }
    return keys;
}

long long listed_metric_count() {
    return std::ranges::count_if(metrics(), [](const MetricDefinition& metric) { return !metric.is_plane(); });
}

std::set<std::string> hidden_metrics_of(const Settings& settings) {
    std::set<std::string> hidden;
    for (const std::string& key : settings.hidden_metrics) {
        if (const MetricDefinition* metric = find_metric(key); metric != nullptr && !metric->is_plane()) {
            hidden.insert(key);
        }
    }
    if (static_cast<long long>(hidden.size()) >= listed_metric_count()) {
        hidden.clear();
    }
    return hidden;
}

bool metric_listed(std::string_view key, const std::set<std::string>& hidden, bool show_yuv_planes) {
    const MetricDefinition& metric = metric_definition(key);
    if (metric.is_plane()) {
        return show_yuv_planes && !hidden.contains(std::string(metric.plane_of));
    }
    return !hidden.contains(std::string(key));
}

std::vector<std::string> default_metric_keys(const Settings& settings) {
    VmafOptions options;
    settings.take_default_metrics(options);
    const std::set<std::string> hidden = hidden_metrics_of(settings);
    std::vector<std::string> keys = ticked_metrics(options, settings.default_extra_metrics());
    std::erase_if(keys, [&](const std::string& key) { return !metric_listed(key, hidden, settings.show_yuv_planes); });
    return keys;
}

void Settings::take_default_routes(VmafOptions& options) const {
    options.gpu_decode = default_gpu_decode;
    options.devices = with_bundled_vships(default_devices);
}

void Settings::take_default_metrics(VmafOptions& options) const {
    for (const std::string_view key : switched_metrics()) {
        if (const bool* ticked = default_compute(key)) {
            options.set_metric_enabled(key, *ticked);
        }
    }
}

void take_changed_defaults(VmafOptions& options, const VmafOptions& was, const VmafOptions& now) {
    const auto take = [](auto& option, const auto& was_value, const auto& now_value) {
        if (was_value != now_value) {
            option = now_value;
        }
    };
    take(options.gpu_decode, was.gpu_decode, now.gpu_decode);
    for (const std::string_view key : metrics_with_a_device()) {
        if (was.devices.of(key) != now.devices.of(key)) {
            options.devices.set(key, now.devices.of(key));
        }
    }
    for (const std::string_view key : switched_metrics()) {
        if (was.metric_enabled(key) != now.metric_enabled(key)) {
            options.set_metric_enabled(key, now.metric_enabled(key));
        }
    }
}

std::set<std::string> changed_settings(const Settings& before, const Settings& after) {
    // Diff serialized JSON so keys match settings.json names (a few KB, parsed once per edit).
    const Json old_values = Json::parse(before.text());
    const Json new_values = Json::parse(after.text());
    std::set<std::string> changed;
    for (const auto& [key, value] : old_values.items()) {
        const auto found = new_values.find(key);
        if (found == new_values.end() || *found != value) {
            changed.insert(key);
        }
    }
    for (const auto& [key, value] : new_values.items()) {
        if (!old_values.contains(key)) {
            changed.insert(key);
        }
    }
    return changed;
}

bool changed_any(const std::set<std::string>& changed, std::span<const std::string_view> keys) {
    return std::ranges::any_of(keys, [&changed](std::string_view key) { return changed.contains(std::string(key)); });
}

}  // namespace vml

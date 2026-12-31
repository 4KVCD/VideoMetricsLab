#include "../device_groups.h"
#include "vml/settings.h"
#include "vml/settings_keys.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "reference.h"
#include "test_scopes.h"
#include "vml/app_log.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/platform/system.h"
#include "vml/settings_transfer.h"
#include "vml/vship.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/locking.h>
#endif

namespace vml {
namespace {

using Json = nlohmann::json;
using Names = std::vector<std::string>;
using Keys = std::set<std::string>;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

// Check members independently of the serializer. Four legacy fields have different storage.
Json reference_fields(const Settings& s) {
#define FIELD(name) {#name, s.name}
    return {
        FIELD(ffmpeg_dir), FIELD(cache_dir), FIELD(export_dir), FIELD(export_items), FIELD(export_formats),
        FIELD(export_zip), FIELD(after_run_export), FIELD(after_run_place), FIELD(default_gpu_decode),
        {"default_compute_psnr", s.computes_by_default("psnr")},
        {"default_compute_ssim", s.computes_by_default("ssim")},
        {"default_compute_xpsnr", s.computes_by_default("xpsnr")},
        {"default_compute_vmaf", s.computes_by_default("vmaf")},
        {"default_compute_vmaf_neg", s.computes_by_default("vmaf_neg")},
        {"default_compute_vmaf_v1", s.computes_by_default("vmaf_v1")},
        {"default_compute_ssimulacra2", s.computes_by_default("ssimulacra2")},
        {"default_compute_butteraugli", s.computes_by_default("butteraugli")},
        {"default_compute_cvvdp", s.computes_by_default("cvvdp")},
        {"default_vmaf_on_gpu", s.default_devices.on_gpu("vmaf")},
        {"default_vship_build", vship_build_value(s.default_devices.vship_build("cvvdp"))},
        FIELD(film_grain_default), FIELD(graph_metric), FIELD(weak_segment_conditions), FIELD(weak_segments_all),
        FIELD(weak_segment_min_frames), FIELD(weak_segment_merge_frames), FIELD(weak_segment_profile),
        {"weak_segment_profiles", s.weak_segment_profiles_json},
        FIELD(more_gpu_metrics_at_once), FIELD(vvc_decode_on_gpu), FIELD(use_cache), FIELD(check_frame_counts),
        FIELD(align_by_content), FIELD(align_whole_video), FIELD(check_for_updates), FIELD(skipped_update_version),
        FIELD(opened_update_notice), FIELD(language), FIELD(theme), FIELD(light_look), FIELD(dark_look),
        FIELD(remember_window_size), FIELD(window_width), FIELD(window_height), FIELD(last_reference_dir),
        FIELD(last_test_dir), FIELD(remember_videos), FIELD(remembered_reference), FIELD(remembered_tests),
        FIELD(highlight_best_worst), FIELD(frame_preview_color_mode), FIELD(compare_decoded_videos),
        FIELD(hidden_metrics), {"cvvdp_presets", s.cvvdp_presets_json}, FIELD(cvvdp_default_preset),
        FIELD(saved_results_column_widths), FIELD(saved_results_hidden_columns),
    };
#undef FIELD
}

TEST(Settings, LoadsAndSavesThePythonReferenceFiles) {
    const auto reference = test::load_reference("settings.json");
    const test::Folder folder;
    bool saved = false;
    test::check_rows(reference, "cases", 8, [&](const nlohmann::json& item) {
        const auto file = item.at("file").is_null() ? folder / "missing.json"
                                                    : folder.write("read.json", item.at("file").get<std::string>());
        const Settings read = Settings::load_from(file, 0ms);
        const Json values = reference_fields(read);
        for (const auto& [key, expected] : item.at("expected").items()) {
            EXPECT_EQ(values.at(key), expected) << key;
        }
        if (!item.at("saved").is_null()) {
            ASSERT_FALSE(read.save_to(folder / "saved.json"));
            EXPECT_EQ(platform::read_file(folder / "saved.json"), item.at("saved").get<std::string>());
            saved = true;
        }
    });
    EXPECT_TRUE(saved);
}

TEST(Settings, EverySettingRoundTripsAndReportsItsOwnKey) {
    const Settings before;
    const Json defaults = Json::parse(before.text());
    Json changes = defaults;
    for (auto& value : changes) {
        if (value.is_boolean()) value = !value.get<bool>();
        else if (value.is_number_integer()) value = value.get<int>() + 7;
        else if (value.is_string()) value = "changed";
        else value = Json::array({"changed"});
    }
    changes["metric_devices"] = defaults.at("metric_devices");
    changes["metric_devices"]["cvvdp"] = "vship-hip";
    changes["listed_metrics"] = defaults.at("listed_metrics");
    changes["listed_metrics"].insert(changes["listed_metrics"].begin(), "future_metric");
    changes["weak_segment_profiles"] = changes["cvvdp_presets"] = Json::parse(R"([{"name":"changed"}])");
    changes["saved_results_column_widths"] = Json::array({123});
    changes["key_bindings"] = {{"run", "Ctrl+R"}};
    changes["mouse_bindings"] = {{"middle_click", "play_pause"}};

    // Each key gets a unique bit pattern, so every pair differs in at least one round.
    EXPECT_TRUE(changed_settings(before, before).empty());
    for (std::size_t bit = 1; bit <= changes.size(); bit *= 2) {
        Json file = defaults;
        Keys expected;
        std::size_t number = 1;
        for (const auto& [key, value] : changes.items()) {
            if ((number++ & bit) && value != defaults.value(key, Json())) {
                file[key] = value;
                expected.insert(key);
            }
        }
        const Settings read = Settings::from_object_text(file.dump());
        EXPECT_EQ(Json::diff(file, Json::parse(read.text())), Json::array());
        EXPECT_EQ(changed_settings(before, read), expected);
        EXPECT_EQ(changed_settings(read, before), expected);
    }
}

TEST(Settings, LegacyAppearanceDefaultsAndExplicitChoices) {
    const auto fresh = Settings::from_object_text("{}");
    EXPECT_TRUE(fresh.remember_window_position && fresh.remember_window_size);
    EXPECT_EQ(fresh.light_look, "light");
    EXPECT_EQ(fresh.dark_look, "dark");
    EXPECT_EQ(fresh.graph_readout, "full");
    EXPECT_EQ(fresh.graph_readout_corner, "upper_left");
    EXPECT_FALSE(fresh.graph_readout_flip);

    const auto old = Settings::from_object_text(R"({"theme":"mocha","remember_window_size":false})");
    EXPECT_FALSE(old.remember_window_position || old.remember_window_size);
    EXPECT_EQ(old.theme, "dark");
    EXPECT_EQ(old.dark_look, "mocha");
    EXPECT_EQ(old.light_look, "light");

    const auto read = Settings::from_object_text(R"({
        "theme":"", "light_look":"paper", "dark_look":"joker",
        "remember_window_position":true, "remember_window_size":false,
        "graph_readout":"compact", "graph_readout_corner":"lower_right", "graph_readout_flip":true})");
    EXPECT_TRUE(read.remember_window_position);
    EXPECT_FALSE(read.remember_window_size);
    EXPECT_EQ(read.theme, "");
    EXPECT_EQ(read.light_look, "paper");
    EXPECT_EQ(read.dark_look, "joker");
    EXPECT_EQ(read.graph_readout, "compact");
    EXPECT_EQ(read.graph_readout_corner, "lower_right");
    EXPECT_TRUE(read.graph_readout_flip);
    EXPECT_TRUE(changed_any(changed_settings(fresh, read), graph_readout_keys));
    EXPECT_FALSE(changed_any(changed_settings(fresh, old), graph_readout_keys));
}

TEST(Settings, NewMetricsStartHiddenAndListedChoicesSurvive) {
    const Settings fresh;
    EXPECT_EQ(fresh.hidden_metrics, metrics_hidden_at_first());
    for (const auto& key : metrics_hidden_at_first()) {
        ASSERT_NE(fresh.default_compute(key), nullptr) << key;
        EXPECT_TRUE(*fresh.default_compute(key)) << key;
    }
    EXPECT_FALSE(fresh.computes_by_default("vmaf_hdr"));
    auto old = Settings::from_object_text(R"({"hidden_metrics":["xpsnr"],"default_compute_cambi":false})");
    Names expected{"xpsnr","psnr_yuv","psnr_yuv_mse","ssim_yuv","ms_ssim","ms_ssim_yuv","psnr_hvs","cambi",
                   "ciede2000","vmaf_yuv","3ssim","hdr_psnr","hdr_ssim","hdr_ms_ssim"};
    EXPECT_EQ(old.hidden_metrics, expected);
    EXPECT_TRUE(old.computes_by_default("cambi"));
    old = Settings::from_object_text(
        R"({"hidden_metrics":[],"listed_metrics":["vmaf","cambi"],"default_compute_cambi":false})");
    std::erase(expected, "xpsnr");
    std::erase(expected, "cambi");
    EXPECT_EQ(old.hidden_metrics, expected);
    EXPECT_FALSE(old.computes_by_default("cambi"));
    old.hidden_metrics.clear();
    EXPECT_TRUE(Settings::from_object_text(old.text()).hidden_metrics.empty());

    const auto saved = Settings::from_object_text(R"({
        "default_compute_psnr_yuv":false,"default_compute_ssim_yuv":false,"default_compute_vmaf_hdr":false,
        "hidden_metrics":["ms_ssim","ms_ssim_yuv","psnr_hvs","cambi","ciede2000"],
        "listed_metrics":["vmaf","vmaf_neg","vmaf_v1","vmaf_hdr","psnr","ssim","psnr_yuv","ssim_yuv","xpsnr",
                       "ms_ssim","ms_ssim_yuv","psnr_hvs","cambi","ciede2000","ssimulacra2","butteraugli","cvvdp"]})");
    EXPECT_FALSE(saved.computes_by_default("psnr_yuv") || saved.computes_by_default("ssim_yuv") ||
                 saved.computes_by_default("vmaf_hdr"));
    EXPECT_EQ(saved.hidden_metrics, (Names{"ms_ssim","ms_ssim_yuv","psnr_hvs","cambi","ciede2000","psnr_yuv_mse",
                                           "vmaf_yuv","3ssim","hdr_psnr","hdr_ssim","hdr_ms_ssim"}));
}

TEST(Settings, TheDefaultMetricsLeaveOutTheHiddenOnes) {
    Settings settings;
    for (const MetricDefinition& metric : metrics()) {
        if (bool* ticked = settings.default_compute(metric.key)) {
            *ticked = false;
        }
    }
    settings.set_default_compute("vmaf", true);
    settings.set_default_compute("ssim_yuv", true);
    settings.set_default_compute("ssimulacra2", true);
    settings.show_yuv_planes = true;
    settings.hidden_metrics.clear();  // the metrics hidden at first
    const Names all{"vmaf", "ssimulacra2", "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"};
    EXPECT_EQ(default_metric_keys(settings), all);

    settings.hidden_metrics = {"ssim_yuv_u", "no_such_metric"};  // a plane and an unknown key: not hidden
    EXPECT_TRUE(hidden_metrics_of(settings).empty());
    EXPECT_EQ(default_metric_keys(settings), all);

    settings.hidden_metrics = {"ssim_yuv"};  // its planes go with it
    EXPECT_EQ(default_metric_keys(settings), (Names{"vmaf", "ssimulacra2"}));

    settings.show_yuv_planes = false;
    settings.hidden_metrics.clear();
    EXPECT_EQ(default_metric_keys(settings), (Names{"vmaf", "ssimulacra2", "ssim_yuv"}));

    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane()) {
            settings.hidden_metrics.emplace_back(metric.key);
        }
    }
    EXPECT_TRUE(hidden_metrics_of(settings).empty());  // every one hidden: none is
    std::erase(settings.hidden_metrics, "vmaf");
    EXPECT_EQ(default_metric_keys(settings), (Names{"vmaf"}));  // all but VMAF hidden
}

TEST(Settings, PlaneDevicesFollowTheirParentAcrossBulkChanges) {
    auto choices = Settings::from_object_text("{}").default_devices;
    EXPECT_EQ(choices, DeviceChoices());
    ASSERT_TRUE(choices.set("psnr_yuv_y", MetricDevice::cpu));
    EXPECT_FALSE(choices.on_gpu("psnr_yuv"));
    EXPECT_FALSE(choices.on_gpu("psnr_yuv_u"));
    EXPECT_TRUE(choices.on_gpu("psnr"));
    EXPECT_FALSE(choices.set("unknown", MetricDevice::cpu));
    EXPECT_TRUE(devices_of_metric("unknown").empty());
    choices.set_all(MetricDevice::cpu);
    EXPECT_TRUE(choices.on_gpu("cvvdp"));
    EXPECT_EQ(Json(choices).get<DeviceChoices>(), choices);

    const auto legacy = Settings::from_object_text(
        R"({"default_vmaf_on_gpu":false,"default_ciede2000_on_gpu":true})").default_devices;
    EXPECT_FALSE(legacy.on_gpu("cambi"));
    EXPECT_TRUE(legacy.on_gpu("ciede2000"));
    EXPECT_FALSE(legacy.on_gpu("ms_ssim"));
}

TEST(Settings, EachChangedDefaultReachesTheOptions) {
    const Settings before;
    VmafOptions was;
    before.take_default_metrics(was);
    const auto check = [&](const Json& saved, VmafOptions expected, std::string_view other = "xpsnr") {
        SCOPED_TRACE(saved.begin().key());
        const auto changed = Settings::from_object_text(saved.dump());
        VmafOptions now;
        changed.take_default_routes(now);
        changed.take_default_metrics(now);
        if (expected.devices.of("cvvdp") == MetricDevice::vship && !vship_build_bundled(VshipBuild::stock)) {
            EXPECT_EQ(now, was);
            now.devices = changed.default_devices;  // Exercise the merge even where only Vship-fast ships.
        }
        EXPECT_EQ(now, expected);
        auto edited = was;
        edited.n_subsample = expected.n_subsample = 5;
        for (auto* row : {&edited, &expected}) EXPECT_TRUE(row->devices.set(other, MetricDevice::cpu));
        take_changed_defaults(edited, was, now);
        EXPECT_EQ(edited, expected);
        return changed.default_extra_metrics();
    };
    auto expected = was;
    expected.gpu_decode = false;
    check({{"default_gpu_decode", false}}, expected);
    for (const auto& metric : metrics()) {
        if (metric.is_plane()) continue;
        const std::string key(metric.key);
        SCOPED_TRACE(key);
        const bool enabled = key == "vmaf_hdr";  // The only metric off by default.
        expected = was;
        auto extras = before.default_extra_metrics();
        if (metric.has_switch()) expected.set_metric_enabled(key, enabled);
        else EXPECT_EQ(extras.erase(key), 1u);
        EXPECT_EQ(check({{"listed_metrics", {key}}, {"default_compute_" + key, enabled}}, expected), extras);

        Json devices = before.default_devices;
        devices.at(key) = key == "cvvdp" ? "vship" : "cpu";
        expected = was;
        EXPECT_TRUE(expected.devices.set(key, key == "cvvdp" ? MetricDevice::vship : MetricDevice::cpu));
        check({{"metric_devices", devices}}, expected, key == "xpsnr" ? "cambi" : "xpsnr");
    }
}

TEST(Settings, ConcurrentSavesMergeEditsAndOverrideImportedKeys) {
    const test::Folder folder;
    const auto file = folder / "settings.json";
    const Settings start;
    ASSERT_FALSE(start.save_to(file));
    Settings other = start;
    other.theme = "dark";
    other.language = "de";
    other.graph_worst_frames = 37;
    other.hidden_metrics.clear();
    other.key_bindings_json = R"({"play_pause":["P"]})";
    ASSERT_FALSE(other.save_changes(start, file));
    Settings mine = start;
    mine.theme = "light";
    mine.highlight_best_worst = !start.highlight_best_worst;
    ASSERT_FALSE(mine.save_changes(start, file));
    other.theme = mine.theme;
    other.highlight_best_worst = mine.highlight_best_worst;
    EXPECT_EQ(Settings::load_checked(file).text(), other.text());

    ASSERT_FALSE(mine.save_changes(mine, file, {"language"}));
    other.language = mine.language;
    EXPECT_EQ(Settings::load_checked(file).text(), other.text());
    Settings reset = other;
    reset.key_bindings_json = "{}";
    ASSERT_FALSE(reset.save_changes(other, file));
    EXPECT_FALSE(Json::parse(platform::read_file(file).value()).contains("key_bindings"));
    fs::remove(file);
    ASSERT_FALSE(mine.save_changes(mine, file));
    EXPECT_EQ(Settings::load_checked(file).text(), mine.text());
}

TEST(Settings, ASaveIntoAnOlderVersionsFileChangesNothingElse) {
    const test::Folder folder;
    const auto saved_into = [&folder](const std::string& text, const auto& change) {
        const auto file = folder.write("settings.json", text);
        const Settings before = Settings::load_from(file);
        Settings now = before;
        change(now);
        EXPECT_EQ(now.save_changes(before, file), std::nullopt);
        EXPECT_EQ(Settings::load_from(file).text(), now.text()) << text;
    };
    const std::string v26 = R"({"hidden_metrics": ["xpsnr"], "default_vmaf_on_gpu": true})";
    saved_into(v26, [](Settings& now) { now.hidden_metrics.clear(); });
    saved_into(v26, [](Settings& now) { test::put(now.default_devices, "vmaf", MetricDevice::cpu); });
    saved_into(R"({"theme": "mocha", "remember_window_size": false})", [](Settings& now) { now.theme = "light"; });
}

struct SettingsLog {
    Names lines;
    SettingsLog() {
        app_log::forward_lines([this](int, std::string_view, std::string_view text) { lines.emplace_back(text); });
    }
    ~SettingsLog() { app_log::forward_lines({}); }
};

TEST(Settings, MergePreservesUnknownAndInvalidValuesUntilEdited) {
    const test::Folder folder;
    const auto file = folder.write("settings.json", R"({
        "new_service_token":"theirs", "new_list":[1,{"a":null}], "graph_worst_frames":"all",
        "notify_title":{"de":"x"}, "key_bindings":[], "listed_metrics":5, "mouse_bindings":{"click":"play_pause"}})");
    const Settings before = Settings::load_checked(file);
    Settings now = before;
    now.theme = "light";
    SettingsLog log;
    ASSERT_FALSE(now.save_changes(before, file));
    EXPECT_TRUE(log.lines.empty());
    const auto saved = Json::parse(platform::read_file(file).value());
    EXPECT_EQ(saved.at("new_service_token"), "theirs");
    EXPECT_EQ(saved.at("new_list").dump(), R"([1,{"a":null}])");
    EXPECT_EQ(saved.at("graph_worst_frames"), "all");
    EXPECT_EQ(saved.at("notify_title").dump(), R"({"de":"x"})");
    EXPECT_EQ(saved.at("key_bindings"), Json::array());
    EXPECT_EQ(saved.at("theme"), "light");
    EXPECT_EQ(static_cast<long long>(saved.at("listed_metrics").size()), listed_metric_count());

    const Settings last = now;
    now.graph_worst_frames = 12;
    ASSERT_FALSE(now.save_changes(last, file));
    const auto edited = Json::parse(platform::read_file(file).value());
    EXPECT_EQ(edited.at("graph_worst_frames"), 12);
    EXPECT_EQ(edited.at("new_service_token"), "theirs");
}

TEST(Settings, SpellingAliasesAreReadAndOnlyCanonicalNamesAreSaved) {
    const test::Folder folder;
    const auto file = folder.write("settings.json",
        R"({"accent_color":"#123abc","notify_canceled":false,"recognize_test_remuxes":true})");
    const Settings typed = Settings::load_checked(file);
    EXPECT_EQ(typed.accent_colour, "#123abc");
    EXPECT_FALSE(typed.notify_cancelled);
    EXPECT_TRUE(typed.recognise_test_remuxes);
    ASSERT_FALSE(typed.save_changes(typed, file));
    const auto saved = Json::parse(platform::read_file(file).value());
    EXPECT_EQ(saved.at("accent_colour"), "#123abc");
    EXPECT_FALSE(saved.contains("accent_color"));

    SettingsLog log;
    for (auto text : {R"({"accent_colour":"#4f8fe8","accent_color":"#123abc"})",
                      R"({"accent_color":"#123abc","accent_colour":"#4f8fe8"})"}) {
        EXPECT_EQ(Settings::from_object_text(text).accent_colour, "#4f8fe8");
    }
    ASSERT_EQ(log.lines.size(), 2u);
    EXPECT_EQ(log.lines.front(),
              "Settings: accent_color is left out: accent_colour, its name as written, is there too");
    const auto incoming = read_settings_import_text(
        R"({"format":"settings-export-1","settings":{"notify_canceled":false}})", "import.json");
    const auto imported = apply_settings_import({}, incoming, [](const auto&) { return ProfileConflict::skip; });
    EXPECT_FALSE(imported.settings.notify_cancelled);
    EXPECT_EQ(imported.taken, Keys{"notify_cancelled"});
}

TEST(Settings, UnreadableFilesStayProtectedAfterAccessReturns) {
    const test::Folder folder;
    const std::string text = R"({"theme":"light","language":"de"})";
    const auto file = folder.write("settings.json", text);
    Settings read;
    {
        const test::ReadingDenied held(file);
        if (!held.denied()) GTEST_SKIP() << "The current user bypasses access restrictions";
        read = Settings::load_from(file, 0ms);
        ASSERT_FALSE(read.unopened.empty());
        EXPECT_EQ(read.theme, Settings{}.theme);
        EXPECT_EQ(read.save_to(file), "Could not save settings: " + read.unopened);
    }
    EXPECT_TRUE(read.save_to(file));
    EXPECT_EQ(read.save_changes({}, file), "Could not save settings: " + read.unopened);
    EXPECT_EQ(platform::read_file(file), text);
    EXPECT_EQ(Settings::load_checked(file).language, "de");
}

#ifdef _WIN32
TEST(Settings, OneReadInPartIsNotADamagedOne) {
    const test::Folder folder;
    const auto file = folder / "settings.json";
    ASSERT_EQ(Settings().save_to(file), std::nullopt);
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, file.c_str(), _O_RDWR | _O_BINARY, _SH_DENYNO, 0), 0);
    EXPECT_EQ(_lseek(held, 4096, SEEK_SET), 4096);
    EXPECT_EQ(_locking(held, _LK_NBLCK, 100), 0);
    const Settings settings = Settings::load_from(file, 0ms);
    _close(held);
    EXPECT_FALSE(settings.unopened.empty());
    EXPECT_FALSE(fs::exists(folder / "settings.json.unreadable"));
}
#endif

TEST(Settings, StrictReadsRejectMissingMalformedAndNonFileInputs) {
    const test::Folder folder;
    const auto missing = folder / "missing" / "settings.json";
    EXPECT_THROW(Settings::load_checked(missing), std::runtime_error);
    EXPECT_THROW(Settings::load_checked(folder.write("bad", "null")), std::runtime_error);
    const auto fresh = Settings::load_from(missing, 0ms);
    EXPECT_TRUE(fresh.unopened.empty() && fresh.damaged.empty());
    EXPECT_FALSE(fresh.save_to(missing));
    try {
        Settings::load_checked(folder.path());
        FAIL() << "a folder was read";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(std::string(error.what()).ends_with(": it is not a settings file (a folder or a device)"))
            << error.what();
    }
    EXPECT_FALSE(Settings::load_from(folder.path(), 0ms).unopened.empty());
}

TEST(Settings, DamagedFilesAreBackedUpBeforeLoadingOrSaving) {
    const test::Folder folder;
    const auto file = folder / "settings.json";
    const auto copy = folder / "settings.json.unreadable";
    const auto read = [&](const std::string& text) {
        return Settings::load_from(folder.write("settings.json", text), 0ms);
    };
    const std::string broken = R"({"theme":"light","langu)";
    const Settings defaults;
    for (const auto& text : {std::string("null"), broken}) {
        fs::remove(copy);
        const auto settings = read(text);
        EXPECT_TRUE(settings.damaged.ends_with("backed up as settings.json.unreadable)"));
        EXPECT_EQ(settings.text(), defaults.text());
        EXPECT_EQ(platform::read_file(copy), text);
    }
    for (const auto& empty : {std::string(), std::string(300, '\0')}) {
        EXPECT_EQ(read(empty).damaged, "settings.json was empty: using default settings");
        EXPECT_EQ(platform::read_file(copy), broken);
    }
    EXPECT_TRUE(read("{}").damaged.empty());
    EXPECT_TRUE(read("null").damaged.ends_with("settings.json.unreadable backup was kept)"));
    {
        const test::ReadingDenied held(copy);
        EXPECT_EQ(read("null").unopened.empty(), !held.denied());
    }
    EXPECT_EQ(platform::read_file(copy), broken);
    fs::remove(copy);
    Settings now;
    now.theme = "light";
    ASSERT_FALSE(now.save_changes(defaults, file));
    EXPECT_EQ(Settings::load_checked(file).text(), now.text());
    EXPECT_EQ(platform::read_file(copy), "null");

    fs::remove(copy);
    fs::create_directory(copy);
    const auto unkept = read("null");
    EXPECT_FALSE(unkept.unopened.empty());
    EXPECT_TRUE(unkept.save_to(file));
    EXPECT_EQ(now.save_changes(defaults, file), "Could not save settings: settings.json could not be read");
    EXPECT_EQ(platform::read_file(file), "null");
}

TEST(Settings, KeptFromOtherUsers) {
    const test::Folder folder;
    const fs::path profile = folder / "profile";
    const fs::path file = profile / "settings.json";
    const test::ScopedVariable home("VML_HOME", platform::path_text(profile));
    ASSERT_EQ(Settings().save_to(Settings::file()), std::nullopt);
    ASSERT_TRUE(fs::exists(file));
    fs::remove(file);
    folder.write("profile/settings.json", R"({"discord_webhook":"https://discord.com/api/webh)");
    EXPECT_FALSE(Settings::load().damaged.empty());
    const fs::path copy = profile / "settings.json.unreadable";
    ASSERT_TRUE(fs::exists(copy));
    ASSERT_EQ(Settings().save_to(file), std::nullopt);
    ASSERT_EQ(Settings().save_to(file), std::nullopt);  // replaces it
    using fs::perms;
    const auto permissions = [](const fs::path& path) {
        return fs::status(path).permissions() & perms::all;
    };
    const fs::path own_folder = folder / "scripts";
    fs::create_directory(own_folder);
    const perms as_it_was = permissions(own_folder);
    const fs::path mine = own_folder / "mine.json";
    ASSERT_EQ(Settings().save_to(mine), std::nullopt);
    EXPECT_EQ(permissions(own_folder), as_it_was);
#ifdef _WIN32
    EXPECT_NE(permissions(file) & perms::owner_write, perms::none);
    EXPECT_NE(permissions(copy) & perms::owner_write, perms::none);
#else
    EXPECT_EQ(permissions(profile), perms::owner_all);
    EXPECT_EQ(permissions(file), perms::owner_read | perms::owner_write);
    EXPECT_EQ(permissions(copy), perms::owner_read | perms::owner_write);
    EXPECT_EQ(permissions(mine), perms::owner_read | perms::owner_write);
#endif
}

TEST(Settings, DiagnosticsIdentifyInvalidValuesWithoutLeakingSecrets) {
    const test::Folder folder;
    SettingsLog log;
    Settings::load_from(folder.write("bad.json", "{\n  \"pushover_enabled\": true,\n  \"pushover_token\": \"made-up"));
    ASSERT_EQ(log.lines.size(), 1u);
    EXPECT_NE(log.lines.front().find("it isn't JSON at line 3, column "), std::string::npos);
    Settings::from_object_text(R"({"pushover_user":123456789,"slack_webhook":["https://made-up"],
                                  "weak_segment_min_frames":"four"})");
    std::string all;
    for (const auto& line : log.lines) all += line + "\n";
    EXPECT_EQ(log.lines.size(), 4u) << all;
    EXPECT_EQ(all.find("123456789"), std::string::npos) << all;
    EXPECT_EQ(all.find("made-up"), std::string::npos) << all;
    EXPECT_NE(all.find("pushover_user is a JSON number, not a <class 'str'>"), std::string::npos) << all;
    EXPECT_NE(all.find("slack_webhook is a JSON array, not a <class 'str'>"), std::string::npos) << all;
    EXPECT_NE(all.find("weak_segment_min_frames is 'four'"), std::string::npos) << all;
}

}  // namespace
}  // namespace vml

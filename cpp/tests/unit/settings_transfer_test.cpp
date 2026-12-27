#include "vml/settings_transfer.h"

#include <gtest/gtest.h>

#include <set>
#include <string>
#include <vector>

#include "vml/segment_profiles.h"
#include "vml/weak_frames.h"

namespace vml {
namespace {

SegmentRules rules(const std::string& condition, int min_frames = 1) {
    return saved_segment_rules({condition}, false, min_frames, 0);
}

TEST(SettingsTransfer, OnlyAnExplicitDefaultIsTakenFromAProfilesFile) {
    const auto read = read_settings_import_text(R"({"format":"segment-profiles-1","profiles":[
        {"min_frames":10}, {"name":null}, {"name":" Film, HD ","min_frames":3},
        {"name":" dEfAuLt ","min_frames":5}, {"name":" ","min_frames":9},
        {"name":"film, hd","min_frames":7}, {"name":"x","min_frames":2}]})", "profiles.json");
    ASSERT_EQ(read.profiles.size(), 3U);
    EXPECT_TRUE(read.profiles[0].name.empty());
    EXPECT_EQ(read.profiles[0].rules.min_frames, 5);
    EXPECT_EQ(read.profiles[1].name, "Film, HD");
    EXPECT_EQ(read.profiles[1].rules.min_frames, 3);
    EXPECT_EQ(read.profiles[2].name, "x");

    Settings settings;
    store_segment_profiles(settings, read.profiles);
    const auto selected = export_segment_profiles(settings, {"x", "film, HD", "x"});
    ASSERT_EQ(selected["profiles"].size(), 3U);
    const auto again = read_settings_import_text(selected.dump(), "named.json");
    ASSERT_EQ(again.profiles.size(), 2U);
    EXPECT_EQ(again.profiles[0].name, "x");
    EXPECT_EQ(again.profiles[1].name, "Film, HD");
}

// PF-18: a scrubbed export leaves out this PC's folders, GPU and window; a
// complete one keeps them; neither ever holds a notification key, webhook or
// token, nor how this PC stores them.
TEST(SettingsTransfer, NoExportHoldsSecretsAndAScrubbedOneLeavesThisPcOut) {
    Settings settings;
    settings.ffmpeg_dir = "C:/ffmpeg/bin";
    settings.gpu = "0";
    settings.window_width = 1500;
    settings.theme = "dark";
    settings.pushover_token = "secret token";
    settings.discord_webhook = "https://discord.example/secret";
    for (const SettingsExport kind : {SettingsExport::scrubbed, SettingsExport::complete}) {
        const nlohmann::ordered_json document = export_settings(settings, kind);
        const nlohmann::ordered_json& kept = document["settings"];
        EXPECT_EQ(document["format"], settings_export_format);
        EXPECT_EQ(kept["theme"], "dark");
        for (const auto& [key, member] : secret_settings()) {
            EXPECT_FALSE(kept.contains(std::string(key))) << key;
        }
        EXPECT_FALSE(kept.contains("notify_secrets_encrypted"));
        const bool complete = kind == SettingsExport::complete;
        EXPECT_EQ(kept.contains("ffmpeg_dir"), complete);
        EXPECT_EQ(kept.contains("gpu"), complete);
        EXPECT_EQ(kept.contains("window_width"), complete);
        EXPECT_TRUE(kept.contains("weak_segment_profiles"));
    }
}

// An import takes the file's settings over these, never touching this PC's
// secrets; its profiles are added, one with the same rules as one here
// passed over, and one whose name is taken with other rules asked about
// (here: kept both, renamed). A profile file alone changes no setting.
TEST(SettingsTransfer, AnImportKeepsTheSecretsAndAsksAboutProfileNamesTaken) {
    Settings here;
    here.pushover_token = "mine";
    here.theme = "light";
    store_segment_profile(here, "Anime", rules("vmaf<90"));
    store_segment_profile(here, "Film", rules("vmaf<85"));
    Settings there;
    there.pushover_token = "theirs";
    there.theme = "dark";
    store_segment_profile(there, "Anime", rules("vmaf<80"));  // the same name, other rules
    store_segment_profile(there, "Film", rules("vmaf<85"));   // the same
    store_segment_profile(there, "Sports", rules("ssimulacra2<60", 5));
    there.weak_segment_profile = "Sports";

    const SettingsImport incoming = read_settings_import_text(
        export_settings(there, SettingsExport::scrubbed).dump(), "exported.json");
    EXPECT_EQ(profile_conflicts(here, incoming), std::vector<std::string>{"Anime"});
    std::vector<std::string> asked;
    const SettingsImported imported = apply_settings_import(here, incoming, [&](const std::string& name) {
        asked.push_back(name);
        return ProfileConflict::keep_both;
    });
    EXPECT_EQ(asked, std::vector<std::string>{"Anime"});
    EXPECT_EQ(imported.settings.theme, "dark");
    EXPECT_EQ(imported.settings.pushover_token, "mine");
    EXPECT_TRUE(imported.taken.contains("theme") && imported.taken.contains("language"));  // one the same here too
    EXPECT_TRUE(imported.taken.contains("weak_segment_profiles"));
    EXPECT_FALSE(imported.taken.contains("pushover_token") || imported.taken.contains("ffmpeg_dir"));
    EXPECT_EQ(imported.renamed, std::vector<std::string>{"Anime (2)"});
    EXPECT_EQ(imported.profiles_added, 2);  // Sports, and Anime (2)
    EXPECT_EQ(segment_profile_named(imported.settings, "Anime")->rules.conditions.size(), 1u);
    EXPECT_EQ(condition_texts(segment_profile_named(imported.settings, "Anime")->rules.conditions),
              std::vector<std::string>{"vmaf<90"});  // this PC's kept
    EXPECT_EQ(condition_texts(segment_profile_named(imported.settings, "Anime (2)")->rules.conditions),
              std::vector<std::string>{"vmaf<80"});
    EXPECT_EQ(segment_profile_named(imported.settings, "Sports")->rules.min_frames, 5);
    EXPECT_EQ(imported.settings.weak_segment_profile, "Sports");  // the file's in use

    // A profile alone, Default by its name: replaced where asked; no setting changes.
    store_segment_profile(there, "", rules("psnr<30"));
    const SettingsImport profile = read_settings_import_text(
        export_segment_profiles(there, {"Default"}).dump(), "default.json");
    ASSERT_EQ(profile.profiles.size(), 1u);
    EXPECT_TRUE(profile.profiles[0].name.empty());
    const SettingsImported replaced =
        apply_settings_import(here, profile, [](const std::string&) { return ProfileConflict::replace; });
    EXPECT_EQ(replaced.settings_changed, 0);
    EXPECT_EQ(changed_settings(here, replaced.settings), std::set<std::string>{"weak_segment_conditions"});
    EXPECT_EQ(replaced.profiles_replaced, 1);
    EXPECT_EQ(condition_texts(segment_profiles(replaced.settings).front().rules.conditions),
              std::vector<std::string>{"psnr<30"});
    EXPECT_THROW(export_segment_profiles(there, {"No such"}), std::invalid_argument);
    EXPECT_THROW(read_settings_import_text(R"({"format": "settings-export-2"})", "newer.json"), std::runtime_error);
    EXPECT_THROW(read_settings_import_text("[1]", "list.json"), std::runtime_error);
}

// The break-it pass (2026-12-02): an import never pairs this PC's token with
// another PC's server, a scrubbed file never changes this PC's own settings
// whatever it holds, a value of the wrong type keeps this PC's, a file
// without Default's rules leaves Default alone, Keep both ends for a name
// saved with a comma, and the profile in use follows the file's only where
// that profile was taken.
TEST(SettingsTransfer, AnImportTakesOnlyWhatTheFileMayChange) {
    Settings here;
    here.gotify_enabled = true;
    here.gotify_url = "https://gotify.here";
    here.gotify_token = "mine";
    here.cache_dir = "D:/saved";
    store_segment_profile(here, "", rules("vmaf<90"));
    store_segment_profile(here, "a,b", rules("vmaf<80"));
    store_segment_profile(here, "Film", rules("vmaf<85"));
    Settings there = here;
    there.gotify_url = "https://gotify.elsewhere";
    there.ntfy_enabled = true;
    const nlohmann::ordered_json exported = export_settings(there, SettingsExport::complete);
    for (const char* key : {"gotify_url", "gotify_enabled", "ntfy_enabled", "telegram_chat"}) {
        EXPECT_FALSE(exported["settings"].contains(key)) << key;
    }
    // A hand-made "scrubbed" file holding a server, a folder and a value of the
    // wrong type, without Default's rules; its profile in use is skipped.
    nlohmann::ordered_json file = exported;
    file["export"] = "scrubbed";
    file["settings"]["gotify_url"] = "https://gotify.elsewhere";
    file["settings"]["cache_dir"] = "E:/elsewhere";
    file["settings"]["theme"] = 5;
    file["settings"].erase("weak_segment_conditions");
    file["settings"]["weak_segment_profiles"] = nlohmann::ordered_json::array(
        {{{"name", "a,b"}, {"conditions", {"psnr<30"}}}, {{"name", "Film"}, {"conditions", {"psnr<35"}}}});
    file["settings"]["weak_segment_profile"] = "Film";
    const SettingsImport incoming = read_settings_import_text(file.dump(), "hand-made.json");
    EXPECT_EQ(profile_conflicts(here, incoming), (std::vector<std::string>{"a,b", "Film"}));  // not Default
    const SettingsImported skipped =
        apply_settings_import(here, incoming, [](const std::string&) { return ProfileConflict::skip; });
    EXPECT_EQ(skipped.settings.gotify_url, "https://gotify.here");
    EXPECT_EQ(skipped.settings.cache_dir, "D:/saved");
    EXPECT_EQ(skipped.settings.theme, here.theme);
    EXPECT_EQ(skipped.settings.weak_segment_profile, here.weak_segment_profile);
    const SettingsImported both =
        apply_settings_import(here, incoming, [](const std::string&) { return ProfileConflict::keep_both; });
    EXPECT_EQ(both.renamed, (std::vector<std::string>{"a b (2)", "Film (2)"}));
    EXPECT_EQ(both.settings.weak_segment_profile, "Film (2)");
}

// A value its setting cannot hold is left out, this PC's kept: a fraction or a
// number too large for a whole number, a list with an item of another kind,
// another kind altogether. It is not counted as a change.
TEST(SettingsTransfer, AnImportLeavesOutWhatASettingCannotHold) {
    Settings here;
    here.graph_worst_frames = 25;
    here.hidden_metrics = {"psnr"};
    here.saved_results_column_widths = {120, 80};
    here.cvvdp_presets_json = R"([{"name":"mine"}])";
    here.key_bindings_json = R"({"play_pause":["K"]})";
    here.default_devices.set("vmaf", MetricDevice::cpu);
    const auto import = [&here](const char* settings) {
        const std::string text = R"({"format": ")" + std::string(settings_export_format) +
                                 R"(", "export": "complete", "settings": {)" + settings + "}}";
        return apply_settings_import(here, read_settings_import_text(text, "a.json"),
                                     [](const std::string&) { return ProfileConflict::skip; });
    };
    for (const char* unfit :
         {R"("graph_worst_frames": 12.5)", R"("graph_worst_frames": 99999999999)", R"("graph_worst_frames": "12")",
          R"("hidden_metrics": [1])", R"("saved_results_column_widths": [120, 99999999999])",
          R"("cvvdp_presets": [1])", R"("key_bindings": ["K"])", R"("metric_devices": {"vmaf": 5})",
          R"("metric_devices": "cpu")"}) {
        SCOPED_TRACE(unfit);
        const SettingsImported imported = import(unfit);
        EXPECT_EQ(imported.settings_changed, 0);
        EXPECT_EQ(imported.settings.text(), here.text());
    }
    const SettingsImported fits = import(R"("graph_worst_frames": 12, "cvvdp_presets": [{"name":"theirs"}])");
    EXPECT_EQ(fits.settings_changed, 2);
    EXPECT_EQ(fits.settings.graph_worst_frames, 12);
    // A profile's rule with such a number: that rule's default, as where it is missing.
    const SettingsImport profiles = read_settings_import_text(
        R"({"format": ")" + std::string(segment_profiles_format) +
            R"(", "profiles": [{"name": "Film", "conditions": ["psnr<30"], )"
            R"("min_frames": 99999999999, "merge_frames": 7}]})",
        "b.json");
    ASSERT_EQ(profiles.profiles.size(), 1U);
    EXPECT_EQ(profiles.profiles.front().rules.min_frames, 1);
    EXPECT_EQ(profiles.profiles.front().rules.merge_frames, 7);
    // settings.json read with such a number: the default, not the number cut to fit.
    EXPECT_EQ(Settings::from_object_text(R"({"graph_worst_frames": 99999999999})").graph_worst_frames,
              Settings().graph_worst_frames);
}

// An export from v3.3, which had one choice for several metrics and one for all that Vship scores, over choices made
// for each metric here.
TEST(SettingsTransfer, AnImportOfAnOlderVersionsDevicesReplacesThisPcs) {
    Settings here;
    here.default_devices.set("xpsnr", MetricDevice::cpu);
    const std::string text = R"({"format": ")" + std::string(settings_export_format) +
                             R"(", "export": "complete", "settings": {"default_vmaf_on_gpu": false, )"
                             R"("default_cambi_on_gpu": true, "default_vship_build": "vship-cuda"}})";
    const DeviceChoices devices =
        apply_settings_import(here, read_settings_import_text(text, "v33.json"),
                              [](const std::string&) { return ProfileConflict::skip; })
            .settings.default_devices;
    EXPECT_FALSE(devices.on_gpu("vmaf"));
    EXPECT_FALSE(devices.on_gpu("vmaf_v1"));
    EXPECT_TRUE(devices.on_gpu("cambi"));
    EXPECT_EQ(devices.of("cvvdp"), MetricDevice::vship_cuda);
}

// settings.json holds the changed keys and mouse gestures only once one is
// changed: an import onto a PC on the default shortcuts took none of the
// file's, and said "0 settings changed". The mirror: an export from a PC on
// the defaults holds them empty, which puts this PC's changed ones back to
// the defaults, like any other setting; a file without them (an older
// export) leaves them as they are.
TEST(SettingsTransfer, AnImportTakesTheShortcutsAndAnEmptyOnePutsTheDefaultsBack) {
    Settings defaults;  // no binding changed: settings.json has neither key
    ASSERT_FALSE(nlohmann::ordered_json::parse(defaults.text()).contains("key_bindings"));
    Settings changed;
    changed.key_bindings_json = R"({"play_pause":["K"]})";
    changed.mouse_bindings_json = R"({"click":"next_frame"})";
    const auto keep = [](const std::string&) { return ProfileConflict::skip; };

    const SettingsImported taken = apply_settings_import(
        defaults, read_settings_import_text(export_settings(changed, SettingsExport::scrubbed).dump(), "a.json"), keep);
    EXPECT_EQ(taken.settings_changed, 2);
    EXPECT_EQ(nlohmann::json::parse(taken.settings.key_bindings_json),
              nlohmann::json::parse(changed.key_bindings_json));
    EXPECT_EQ(nlohmann::json::parse(taken.settings.mouse_bindings_json),
              nlohmann::json::parse(changed.mouse_bindings_json));

    const nlohmann::ordered_json plain = export_settings(defaults, SettingsExport::complete);
    EXPECT_EQ(plain["settings"]["key_bindings"], nlohmann::ordered_json::object());
    EXPECT_EQ(plain["settings"]["mouse_bindings"], nlohmann::ordered_json::object());
    const SettingsImported reset =
        apply_settings_import(changed, read_settings_import_text(plain.dump(), "b.json"), keep);
    EXPECT_EQ(reset.settings_changed, 2);
    EXPECT_EQ(reset.settings.key_bindings_json, "{}");
    EXPECT_EQ(reset.settings.mouse_bindings_json, "{}");
    EXPECT_FALSE(nlohmann::ordered_json::parse(reset.settings.text()).contains("key_bindings"));  // as on the defaults
    // Onto the defaults, it changes nothing.
    EXPECT_EQ(apply_settings_import(defaults, read_settings_import_text(plain.dump(), "b.json"), keep).settings_changed,
              0);

    nlohmann::ordered_json older = plain;
    older["settings"].erase("key_bindings");
    older["settings"].erase("mouse_bindings");
    const SettingsImported kept =
        apply_settings_import(changed, read_settings_import_text(older.dump(), "c.json"), keep);
    EXPECT_EQ(kept.settings_changed, 0);
    EXPECT_EQ(kept.settings.key_bindings_json, changed.key_bindings_json);
    EXPECT_EQ(kept.settings.mouse_bindings_json, changed.mouse_bindings_json);
}

}  // namespace
}  // namespace vml

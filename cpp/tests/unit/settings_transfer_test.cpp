#include "vml/settings_transfer.h"

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "reference.h"
#include "test_scopes.h"
#include "vml/platform/system.h"
#include "vml/settings_keys.h"

namespace vml {
namespace {

using Json = nlohmann::ordered_json;
using Names = std::vector<std::string>;

SettingsImported apply_document(const Settings& current, const Json& document,
                                ProfileConflict choice = ProfileConflict::skip) {
    return apply_settings_import(current, read_settings_import_text(document.dump(), "import.json"),
                                 [choice](const auto&) { return choice; });
}

TEST(SettingsTransfer, ProfileFilesRequireAnExplicitDefaultAndKeepTheFirstOfEachName) {
    const auto read = read_settings_import_text(R"({"format":"segment-profiles-1","profiles":[
        {"min_frames":10}, {"name":null}, {"name":" Film, HD ","min_frames":3},
        {"name":" dEfAuLt ","conditions":["psnr<30"],"min_frames":5}, {"name":" ","min_frames":9},
        {"name":"film, hd","min_frames":7}, {"name":"x","min_frames":99999999999,"merge_frames":7}]})",
        "profiles.json");
    ASSERT_EQ(read.profiles.size(), 3U);
    EXPECT_TRUE(read.profiles[0].name.empty());
    EXPECT_EQ(read.profiles[0].rules.min_frames, 5);
    EXPECT_EQ(read.profiles[1].name, "Film, HD");
    EXPECT_EQ(read.profiles[1].rules.min_frames, 3);
    EXPECT_EQ(read.profiles[2].name, "x");
    EXPECT_EQ(read.profiles[2].rules.min_frames, 1);
    EXPECT_EQ(read.profiles[2].rules.merge_frames, 7);

    Settings source;
    store_segment_profiles(source, read.profiles);
    const auto all = export_segment_profiles(source).at("profiles");
    ASSERT_EQ(all.size(), 3U);
    const auto selected = export_segment_profiles(source, {"x", "film, HD", "x"});
    EXPECT_EQ(selected.at("profiles"), Json::array({all.at(2), all.at(1), all.at(2)}));
    const auto again = read_settings_import_text(selected.dump(), "named.json");
    ASSERT_EQ(again.profiles.size(), 2U);
    EXPECT_EQ(again.profiles[0].name, "x");
    EXPECT_EQ(again.profiles[1].name, "Film, HD");

    const Settings here;
    const auto replaced = apply_document(here, export_segment_profiles(source, {"Default"}), ProfileConflict::replace);
    EXPECT_EQ(replaced.settings_changed, 0);
    EXPECT_EQ(replaced.profiles_replaced, 1);
    EXPECT_EQ(replaced.settings.weak_segment_conditions, Names{"psnr<30"});
    EXPECT_EQ(replaced.settings.weak_segment_min_frames, 5);
    EXPECT_EQ(changed_settings(here, replaced.settings),
              (std::set<std::string>{"weak_segment_conditions", "weak_segment_min_frames"}));
    const auto refusal = test::rejection<std::invalid_argument>(
        [&] { export_segment_profiles(source, {"Default", "No such"}); });
    EXPECT_NE(refusal.find("No such"), std::string::npos) << refusal;
}

TEST(SettingsTransfer, ImportErrorsDistinguishNewerFormatsFromMissingData) {
    const auto error = [](const char* text) -> std::string {
        try {
            read_settings_import_text(text, "bad.json");
            return "accepted";
        } catch (const std::runtime_error& e) {
            return e.what();
        }
    };
    EXPECT_EQ(error("{"), "bad.json: it is not JSON");
    for (const auto* value : {"{}", "[1]", "null"}) {
        EXPECT_EQ(error(value), "bad.json: it is not a settings export or weak segment profiles file") << value;
    }
    EXPECT_EQ(error(R"({"format":"settings-export-1"})"), "bad.json: it holds no settings");
    EXPECT_EQ(error(R"({"format":"segment-profiles-1"})"), "bad.json: it holds no profiles");
    EXPECT_EQ(error(R"({"format":"settings-export-2","settings":{"theme":"dark"}})"),
              "bad.json: it was written by a newer version of VideoMetricsLab (settings-export-2)");
    EXPECT_EQ(error(R"({"format":"segment-profiles-2","profiles":[{"name":"Film"}]})"),
              "bad.json: it was written by a newer version of VideoMetricsLab (segment-profiles-2)");
}

TEST(SettingsTransfer, SecretsStayLocalAndOnlyCompleteExportsMoveMachineSettings) {
    const test::Folder folder;
    Settings source;
    source.ffmpeg_dir = platform::path_text(folder / "absent");
    source.gpu = "0";
    source.window_width = 1500;
    source.theme = "dark";
    source.gotify_enabled = source.ntfy_enabled = true;
    source.gotify_url = "https://other.example";
    for (const auto& [key, member] : secret_settings()) source.*member = "secret";
    Settings here;
    here.gotify_url = "https://local.example";
    here.gotify_token = "local";
    here.cache_dir = "local-cache";
    for (auto kind : {SettingsExport::scrubbed, SettingsExport::complete}) {
        auto document = export_settings(source, kind);
        auto& kept = document.at("settings");
        EXPECT_EQ(document.at("format"), settings_export_format);
        EXPECT_EQ(kept.at("theme"), "dark");
        EXPECT_TRUE(kept.contains("weak_segment_profiles"));
        for (const auto& [key, member] : secret_settings()) EXPECT_FALSE(kept.contains(std::string(key))) << key;
        for (auto key : {"notify_secrets_encrypted", "gotify_url", "gotify_enabled", "ntfy_enabled", "telegram_chat"})
            EXPECT_FALSE(kept.contains(key)) << key;
        const bool complete = kind == SettingsExport::complete;
        for (auto key : {"ffmpeg_dir", "gpu", "window_width"}) EXPECT_EQ(kept.contains(key), complete) << key;

        // A hand-edited export must never send this machine's token to another server.
        kept["gotify_url"] = source.gotify_url;
        kept["gotify_token"] = "secret";
        if (!complete) kept["cache_dir"] = "other-cache";
        const auto result = apply_document(here, document);
        EXPECT_EQ(result.settings.gotify_url, here.gotify_url);
        EXPECT_EQ(result.settings.gotify_token, here.gotify_token);
        EXPECT_EQ(result.settings.cache_dir, complete ? source.cache_dir : here.cache_dir);
        EXPECT_EQ(result.taken.contains("ffmpeg_dir"), complete);
        EXPECT_FALSE(result.taken.contains("gotify_token"));
        if (complete) {
            ASSERT_EQ(result.missing_folders.size(), 1U);
            EXPECT_EQ(result.missing_folders.front().second, source.ffmpeg_dir);
        } else {
            EXPECT_TRUE(result.missing_folders.empty());
        }
    }
}

TEST(SettingsTransfer, ActiveProfileFollowsOnlyAcceptedChanges) {
    const auto rules = [](const char* text) { return saved_segment_rules({text}, false, 1, 0); };
    Settings here;
    store_segment_profile(here, "", rules("vmaf<90"));
    store_segment_profile(here, "a,b", rules("vmaf<80"));
    store_segment_profile(here, "Film", rules("vmaf<85"));
    here.weak_segment_profile = "Film";
    Settings source = here;
    source.theme = "dark";
    store_segment_profile(source, "a,b", rules("psnr<30"));
    store_segment_profile(source, "Sports", saved_segment_rules({"ssimulacra2<60"}, false, 5, 0));
    source.weak_segment_profile = "Sports";
    auto document = export_settings(source, SettingsExport::scrubbed);
    document["settings"].erase("weak_segment_conditions");
    const auto incoming = read_settings_import_text(document.dump(), "profiles.json");
    EXPECT_EQ(profile_conflicts(here, incoming), Names{"a,b"});  // Film is unchanged, Default absent.
    Names asked;
    const auto both = apply_settings_import(here, incoming, [&](const std::string& name) {
        asked.push_back(name);
        return ProfileConflict::keep_both;
    });
    EXPECT_EQ(asked, Names{"a,b"});
    EXPECT_EQ(both.settings.theme, "dark");
    for (auto key : {"theme", "language", "weak_segment_profiles"}) EXPECT_TRUE(both.taken.contains(key)) << key;
    EXPECT_EQ(both.renamed, Names{"a b (2)"});
    EXPECT_EQ(both.profiles_added, 2);
    EXPECT_EQ(condition_texts(segment_profile_named(both.settings, "a,b").value().rules.conditions), Names{"vmaf<80"});
    EXPECT_EQ(condition_texts(segment_profile_named(both.settings, "a b (2)").value().rules.conditions),
              Names{"psnr<30"});
    EXPECT_EQ(both.settings.weak_segment_profile, "Sports");
    EXPECT_EQ(segment_profile_in_use(both.settings).rules.min_frames, 5);

    document["settings"]["weak_segment_profile"] = "a,b";
    const auto skip = apply_document(here, document);
    EXPECT_EQ(skip.profiles_skipped, 1);
    EXPECT_EQ(skip.settings.weak_segment_profile, "Film");
    EXPECT_EQ(condition_texts(segment_profile_in_use(skip.settings).rules.conditions), Names{"vmaf<85"});
    const auto renamed = apply_document(both.settings, document, ProfileConflict::keep_both);
    EXPECT_EQ(renamed.settings.weak_segment_profile, "a b (3)");
    EXPECT_EQ(condition_texts(segment_profile_in_use(renamed.settings).rules.conditions), Names{"psnr<30"});
}

TEST(SettingsTransfer, RejectsInvalidValuesAndMigratesLegacyDevices) {
    Settings here;
    here.graph_worst_frames = 25;
    here.hidden_metrics = {"psnr"};
    here.saved_results_column_widths = {120, 80};
    here.cvvdp_presets_json = R"([{"name":"mine"}])";
    here.key_bindings_json = R"({"play_pause":["K"]})";
    here.default_devices.set("xpsnr", MetricDevice::cpu);
    const auto read = [&](const char* text) {
        return apply_document(here, {{"format", settings_export_format}, {"export", "complete"},
                                     {"settings", Json::parse(text)}});
    };
    for (auto bad : {R"({"graph_worst_frames":12.5,"theme":5,"hidden_metrics":[1],"key_bindings":["K"]})",
                     R"({"graph_worst_frames":"12","cvvdp_presets":[1],"metric_devices":{"vmaf":5}})",
                     R"({"graph_worst_frames":99999999999,"saved_results_column_widths":[120,99999999999],
                         "metric_devices":"cpu","unknown":true})"}) {
        SCOPED_TRACE(bad);
        const auto result = read(bad);
        EXPECT_EQ(result.settings_changed, 0);
        EXPECT_TRUE(result.taken.empty());
        EXPECT_EQ(result.settings.text(), here.text());
    }
    EXPECT_EQ(Settings::from_object_text(R"({"graph_worst_frames":99999999999})").graph_worst_frames,
              Settings{}.graph_worst_frames);
    const auto valid = read(R"({"graph_worst_frames":12,"cvvdp_presets":[{"name":"theirs"}]})");
    EXPECT_EQ(valid.settings_changed, 2);
    EXPECT_EQ(valid.settings.graph_worst_frames, 12);
    const auto legacy = read(R"({"default_vmaf_on_gpu":false,"default_cambi_on_gpu":true,
                                 "default_vship_build":"vship-cuda"})").settings.default_devices;
    EXPECT_FALSE(legacy.on_gpu("vmaf"));
    EXPECT_FALSE(legacy.on_gpu("vmaf_v1"));
    EXPECT_TRUE(legacy.on_gpu("cambi"));
    EXPECT_EQ(legacy.of("cvvdp"), MetricDevice::vship_cuda);
}

TEST(SettingsTransfer, EmptyBindingsResetShortcutsAndMissingBindingsPreserveThem) {
    const Settings defaults;
    Settings changed;
    changed.key_bindings_json = R"({"play_pause":["K"]})";
    changed.mouse_bindings_json = R"({"click":"next_frame"})";
    const auto taken = apply_document(defaults, export_settings(changed, SettingsExport::scrubbed));
    EXPECT_EQ(taken.settings_changed, 2);
    EXPECT_EQ(taken.settings.text(), changed.text());
    auto plain = export_settings(defaults, SettingsExport::complete);
    EXPECT_EQ(apply_document(defaults, plain).settings_changed, 0);
    const auto reset = apply_document(changed, plain);
    EXPECT_EQ(reset.settings_changed, 2);
    EXPECT_EQ(reset.settings.text(), defaults.text());
    const auto saved_defaults = Json::parse(defaults.text());
    auto& settings = plain.at("settings");
    for (auto key : {"key_bindings", "mouse_bindings"}) {
        EXPECT_FALSE(saved_defaults.contains(key));
        EXPECT_EQ(settings.at(key), Json::object());
        settings.erase(key);
    }
    const auto kept = apply_document(changed, plain);
    EXPECT_EQ(kept.settings_changed, 0);
    EXPECT_EQ(kept.settings.text(), changed.text());
}

}  // namespace
}  // namespace vml

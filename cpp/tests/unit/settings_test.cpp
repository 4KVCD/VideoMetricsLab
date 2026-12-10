#include "vml/settings.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <optional>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "reference.h"
#include "test_scopes.h"
#include "vml/app_log.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/platform/system.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/locking.h>
#endif

namespace vml {
namespace {

using Json = nlohmann::json;

// Each setting by its key in settings.json, as JSON, to hold to the Python
// app's loaded settings.
const std::map<std::string, std::function<Json(const Settings&)>>& settings_by_key() {
    static const std::map<std::string, std::function<Json(const Settings&)>> by_key{
        {"ffmpeg_dir", [](const Settings& s) { return Json(s.ffmpeg_dir); }},
        {"cache_dir", [](const Settings& s) { return Json(s.cache_dir); }},
        {"export_dir", [](const Settings& s) { return Json(s.export_dir); }},
        {"auto_export", [](const Settings& s) { return Json(s.auto_export); }},
        {"auto_export_segments", [](const Settings& s) { return Json(s.auto_export_segments); }},
        {"export_items", [](const Settings& s) { return Json(s.export_items); }},
        {"export_formats", [](const Settings& s) { return Json(s.export_formats); }},
        {"export_zip", [](const Settings& s) { return Json(s.export_zip); }},
        {"after_run_export", [](const Settings& s) { return Json(s.after_run_export); }},
        {"after_run_place", [](const Settings& s) { return Json(s.after_run_place); }},
        {"default_gpu_decode", [](const Settings& s) { return Json(s.default_gpu_decode); }},
        {"default_compute_psnr", [](const Settings& s) { return Json(s.default_compute_psnr); }},
        {"default_compute_ssim", [](const Settings& s) { return Json(s.default_compute_ssim); }},
        {"default_compute_xpsnr", [](const Settings& s) { return Json(s.default_compute_xpsnr); }},
        {"default_compute_vmaf", [](const Settings& s) { return Json(s.default_compute_vmaf); }},
        {"default_compute_vmaf_neg", [](const Settings& s) { return Json(s.default_compute_vmaf_neg); }},
        {"default_compute_vmaf_v1", [](const Settings& s) { return Json(s.default_compute_vmaf_v1); }},
        {"default_compute_ssimulacra2", [](const Settings& s) { return Json(s.default_compute_ssimulacra2); }},
        {"default_compute_butteraugli", [](const Settings& s) { return Json(s.default_compute_butteraugli); }},
        {"default_compute_cvvdp", [](const Settings& s) { return Json(s.default_compute_cvvdp); }},
        {"default_vmaf_on_gpu", [](const Settings& s) { return Json(s.default_vmaf_on_gpu); }},
        {"default_vship_build", [](const Settings& s) { return Json(s.default_vship_build); }},
        {"film_grain_default", [](const Settings& s) { return Json(s.film_grain_default); }},
        {"graph_metric", [](const Settings& s) { return Json(s.graph_metric); }},
        {"graph_readout", [](const Settings& s) { return Json(s.graph_readout); }},
        {"graph_readout_corner", [](const Settings& s) { return Json(s.graph_readout_corner); }},
        {"graph_readout_flip", [](const Settings& s) { return Json(s.graph_readout_flip); }},
        {"readout_text", [](const Settings& s) { return Json(s.readout_text); }},
        {"readout_text_custom", [](const Settings& s) { return Json(s.readout_text_custom); }},
        {"graph_palette", [](const Settings& s) { return Json(s.graph_palette); }},
        {"graph_line_width", [](const Settings& s) { return Json(s.graph_line_width); }},
        {"graph_video_looks", [](const Settings& s) { return Json(s.graph_video_looks); }},
        {"weak_segment_conditions", [](const Settings& s) { return Json(s.weak_segment_conditions); }},
        {"weak_segments_all", [](const Settings& s) { return Json(s.weak_segments_all); }},
        {"weak_segment_min_frames", [](const Settings& s) { return Json(s.weak_segment_min_frames); }},
        {"weak_segment_merge_frames", [](const Settings& s) { return Json(s.weak_segment_merge_frames); }},
        {"weak_segment_profiles", [](const Settings& s) { return Json(s.weak_segment_profiles_json); }},
        {"weak_segment_profile", [](const Settings& s) { return Json(s.weak_segment_profile); }},
        {"more_gpu_metrics_at_once", [](const Settings& s) { return Json(s.more_gpu_metrics_at_once); }},
        {"vvc_decode_on_gpu", [](const Settings& s) { return Json(s.vvc_decode_on_gpu); }},
        {"use_cache", [](const Settings& s) { return Json(s.use_cache); }},
        {"check_frame_counts", [](const Settings& s) { return Json(s.check_frame_counts); }},
        {"align_by_content", [](const Settings& s) { return Json(s.align_by_content); }},
        {"align_whole_video", [](const Settings& s) { return Json(s.align_whole_video); }},
        {"check_for_updates", [](const Settings& s) { return Json(s.check_for_updates); }},
        {"confirm_close_during_run", [](const Settings& s) { return Json(s.confirm_close_during_run); }},
        {"skipped_update_version", [](const Settings& s) { return Json(s.skipped_update_version); }},
        {"language", [](const Settings& s) { return Json(s.language); }},
        {"theme", [](const Settings& s) { return Json(s.theme); }},
        {"accent_colour", [](const Settings& s) { return Json(s.accent_colour); }},
        {"light_look", [](const Settings& s) { return Json(s.light_look); }},
        {"dark_look", [](const Settings& s) { return Json(s.dark_look); }},
        {"video_names", [](const Settings& s) { return Json(s.video_names); }},
        {"video_name_start", [](const Settings& s) { return Json(s.video_name_start); }},
        {"video_name_end", [](const Settings& s) { return Json(s.video_name_end); }},
        {"remember_window_size", [](const Settings& s) { return Json(s.remember_window_size); }},
        {"window_width", [](const Settings& s) { return Json(s.window_width); }},
        {"window_height", [](const Settings& s) { return Json(s.window_height); }},
        {"last_reference_dir", [](const Settings& s) { return Json(s.last_reference_dir); }},
        {"last_test_dir", [](const Settings& s) { return Json(s.last_test_dir); }},
        {"remember_videos", [](const Settings& s) { return Json(s.remember_videos); }},
        {"remembered_reference", [](const Settings& s) { return Json(s.remembered_reference); }},
        {"remembered_tests", [](const Settings& s) { return Json(s.remembered_tests); }},
        {"highlight_best_worst", [](const Settings& s) { return Json(s.highlight_best_worst); }},
        {"frame_preview_color_mode", [](const Settings& s) { return Json(s.frame_preview_color_mode); }},
        {"compare_decoded_videos", [](const Settings& s) { return Json(s.compare_decoded_videos); }},
        {"hidden_metrics", [](const Settings& s) { return Json(s.hidden_metrics); }},
        {"cvvdp_presets", [](const Settings& s) { return Json(s.cvvdp_presets_json); }},
        {"cvvdp_default_preset", [](const Settings& s) { return Json(s.cvvdp_default_preset); }},
        {"saved_results_column_widths", [](const Settings& s) { return Json(s.saved_results_column_widths); }},
        {"saved_results_hidden_columns", [](const Settings& s) { return Json(s.saved_results_hidden_columns); }},
        {"saved_score_versions", [](const Settings& s) { return Json(s.saved_score_versions); }},
        {"saved_score_pick", [](const Settings& s) { return Json(s.saved_score_pick); }},
        {"saved_score_device", [](const Settings& s) { return Json(s.saved_score_device); }},
        {"saved_score_engine", [](const Settings& s) { return Json(s.saved_score_engine); }},
        {"saved_details_columns", [](const Settings& s) { return Json(s.saved_details_columns); }},
    };
    return by_key;
}

// settings.json is read as the Python app reads it: every setting it has
// (none missing here), each value of the wrong type left at its default
// while the others load, unknown keys ignored, and defaults for a file that
// is missing, not JSON or not an object.
TEST(Settings, LoadsSettingsJsonAsThePythonAppDoes) {
    const nlohmann::json reference = test::load_reference("settings.json");
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    ASSERT_FALSE(reference["cases"].empty());
    for (const nlohmann::json& item : reference["cases"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        std::filesystem::remove(file);
        if (!item["file"].is_null()) {
            std::ofstream(file, std::ios::binary) << item["file"].get<std::string>();
        }
        const Settings settings = Settings::load_from(file);
        for (const auto& [key, value] : item["expected"].items()) {
            const auto found = settings_by_key().find(key);
            if (found == settings_by_key().end()) {
                ADD_FAILURE() << "the C++ Settings has no " << key;
                continue;
            }
            EXPECT_EQ(found->second(settings), value) << key;
        }
    }
}

// What exports include, from a settings.json saved before they were chosen
// one by one (when only after each run exported): results (JSON) and graphs
// in one .zip, weak segments as JSON and CSV files of their own, where each
// was going; both, all in the .zip; neither, the defaults (everything, as
// JSON and CSV, in a .zip, not after each run). A file that has the new
// choice keeps it.
TEST(Settings, ChangedSettingsNamesTheSavedKeysAnEditChanged) {
    const Settings before;
    EXPECT_TRUE(changed_settings(before, before).empty());
    Settings after = before;
    after.graph_metric = "psnr";
    after.weak_segment_profiles_json = R"([{"name": "strict"}])";  // saved as weak_segment_profiles
    after.export_items.push_back("csv");
    EXPECT_EQ(changed_settings(before, after),
              (std::set<std::string>{"export_items", "graph_metric", "weak_segment_profiles"}));
    // A key saved on one side only: key_bindings is left out while empty.
    Settings bound = before;
    bound.key_bindings_json = R"({"run": "Ctrl+R"})";
    EXPECT_EQ(changed_settings(before, bound), std::set<std::string>{"key_bindings"});
    EXPECT_EQ(changed_settings(bound, before), std::set<std::string>{"key_bindings"});
}

// The window's place and size were one choice before they were two: a file
// that has only remember_window_size gives the place the same answer.
TEST(Settings, TheWindowsPlaceTakesTheOldChoiceForPlaceAndSize) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    Settings settings = load(R"({"remember_window_size": false})");
    EXPECT_FALSE(settings.remember_window_position);
    EXPECT_FALSE(settings.remember_window_size);
    settings = load(R"({"remember_window_size": false, "remember_window_position": true})");
    EXPECT_TRUE(settings.remember_window_position);
    EXPECT_FALSE(settings.remember_window_size);
    settings = load("{}");
    EXPECT_TRUE(settings.remember_window_position);
    EXPECT_TRUE(settings.remember_window_size);
}

TEST(Settings, ExportsCarryOverTheOldAfterRunChoices) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    using Items = std::vector<std::string>;
    Settings settings = load(R"({"auto_export": "folder"})");
    EXPECT_EQ(settings.export_items, (Items{"results", "graphs"}));
    EXPECT_EQ(settings.export_formats, Items{"json"});
    EXPECT_TRUE(settings.export_zip);
    EXPECT_TRUE(settings.after_run_export);
    EXPECT_EQ(settings.after_run_place, "folder");
    settings = load(R"({"auto_export_segments": "beside"})");
    EXPECT_EQ(settings.export_items, (Items{"weak_segments"}));
    EXPECT_EQ(settings.export_formats, (Items{"json", "csv"}));
    EXPECT_FALSE(settings.export_zip);
    EXPECT_TRUE(settings.after_run_export);
    EXPECT_EQ(settings.after_run_place, "beside");
    settings = load(R"({"auto_export": "beside", "auto_export_segments": "folder"})");
    EXPECT_EQ(settings.export_items, (Items{"results", "graphs", "weak_segments"}));
    EXPECT_EQ(settings.export_formats, (Items{"json", "csv"}));
    EXPECT_TRUE(settings.export_zip);
    EXPECT_EQ(settings.after_run_place, "beside");
    settings = load(R"({"auto_export": ""})");
    EXPECT_EQ(settings.export_items,
              (Items{"results", "graphs", "worst_frames", "weak_segments"}));  // per-frame: asked for
    EXPECT_EQ(settings.export_formats, export_format_keys());
    EXPECT_TRUE(settings.export_zip);
    EXPECT_FALSE(settings.after_run_export);
    settings = load(R"({"auto_export": "folder", "export_items": ["results"], "export_formats": ["csv"],
                         "export_zip": false})");
    EXPECT_EQ(settings.export_items, (Items{"results"}));
    EXPECT_EQ(settings.export_formats, Items{"csv"});
    EXPECT_FALSE(settings.export_zip);
    EXPECT_FALSE(settings.after_run_export);
    // Saved: the new choice, never the old keys.
    ASSERT_EQ(settings.save_to(folder / "saved.json"), std::nullopt);
    const std::string saved = platform::read_file(folder / "saved.json").value_or("");
    EXPECT_EQ(saved.find("auto_export"), std::string::npos);
    EXPECT_NE(saved.find("\"export_items\": [\n    \"results\"\n  ]"), std::string::npos);
    EXPECT_NE(saved.find("\"export_formats\": [\n    \"csv\"\n  ]"), std::string::npos);
}

// CAMBI, CIEDE2000 and MS-SSIM went where VMAF went before they had their own
// setting: one saved without them takes VMAF's.
TEST(Settings, MetricRoutesSavedBeforeTheirSettingFollowVmaf) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    const Settings fresh = load("{}");
    EXPECT_TRUE(fresh.default_cambi_on_gpu && fresh.default_ciede2000_on_gpu && fresh.default_ms_ssim_on_gpu);
    const Settings cpu = load(R"({"default_vmaf_on_gpu": false, "default_ciede2000_on_gpu": true})");
    EXPECT_FALSE(cpu.default_cambi_on_gpu);
    EXPECT_TRUE(cpu.default_ciede2000_on_gpu);
    EXPECT_FALSE(cpu.default_ms_ssim_on_gpu);
}

// Mocha, a theme before there were looks, is Dark in Mocha's look; the
// looks default to Light's and Dark's own.
TEST(Settings, MochaThemeBecomesDarkInMochasLook) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    EXPECT_EQ(Settings{}.light_look, "light");
    EXPECT_EQ(Settings{}.dark_look, "dark");
    Settings settings = load(R"({"theme": "mocha"})");
    EXPECT_EQ(settings.theme, "dark");
    EXPECT_EQ(settings.dark_look, "mocha");
    EXPECT_EQ(settings.light_look, "light");
    settings = load(R"({"theme": "", "light_look": "paper", "dark_look": "joker"})");
    EXPECT_EQ(settings.theme, "");
    EXPECT_EQ(settings.light_look, "paper");
    EXPECT_EQ(settings.dark_look, "joker");
}

// Exports as the first v2.7 builds saved them, results by format: Results in
// those formats; weak segments alone, in both, as they were written.
TEST(Settings, ExportsCarryOverResultsByFormat) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    using Items = std::vector<std::string>;
    Settings settings = load(R"({"export_items": ["results_json", "graphs", "weak_segments"]})");
    EXPECT_EQ(settings.export_items, (Items{"results", "graphs", "weak_segments"}));
    EXPECT_EQ(settings.export_formats, Items{"json"});
    settings = load(R"({"export_items": ["results_json", "results_csv"]})");
    EXPECT_EQ(settings.export_items, Items{"results"});
    EXPECT_EQ(settings.export_formats, (Items{"json", "csv"}));
    settings = load(R"({"export_items": ["results_csv", "graphs"]})");
    EXPECT_EQ(settings.export_items, (Items{"results", "graphs"}));
    EXPECT_EQ(settings.export_formats, Items{"csv"});
    settings = load(R"({"export_items": ["graphs", "weak_segments"]})");
    EXPECT_EQ(settings.export_items, (Items{"graphs", "weak_segments"}));
    EXPECT_EQ(settings.export_formats, (Items{"json", "csv"}));
    // Already chosen apart: as saved.
    settings = load(R"({"export_items": ["results"], "export_formats": ["csv"]})");
    EXPECT_EQ(settings.export_items, Items{"results"});
    EXPECT_EQ(settings.export_formats, Items{"csv"});
}

// The metrics hidden at first are hidden in settings saved before the window
// had them (no listed_metrics, or a list without them), ticked so that
// showing one calculates it; once listed, the user's choice stays.
TEST(Settings, MetricsAddedSinceTheSaveAreHiddenAtFirst) {
    const test::Folder folder;
    const auto load = [&folder](const std::string& text) {
        std::ofstream(folder / "settings.json", std::ios::binary) << text;
        return Settings::load_from(folder / "settings.json");
    };
    using Keys = std::vector<std::string>;
    Settings settings = load(R"({"hidden_metrics": ["xpsnr"], "default_compute_cambi": false})");
    EXPECT_EQ(settings.hidden_metrics, (Keys{"xpsnr", "psnr_yuv", "psnr_yuv_mse", "ssim_yuv", "ms_ssim", "ms_ssim_yuv",
                                             "psnr_hvs", "cambi", "ciede2000", "vmaf_yuv"}));
    EXPECT_TRUE(settings.default_compute_cambi);
    settings = load(R"({"hidden_metrics": [], "listed_metrics": ["vmaf", "cambi"], "default_compute_cambi": false})");
    EXPECT_EQ(settings.hidden_metrics,
              (Keys{"psnr_yuv", "psnr_yuv_mse", "ssim_yuv", "ms_ssim", "ms_ssim_yuv", "psnr_hvs", "ciede2000",
                    "vmaf_yuv"}));
    EXPECT_FALSE(settings.default_compute_cambi);
    // Saved, every metric is listed: shown ones stay shown when read again.
    settings.hidden_metrics.clear();
    ASSERT_EQ(settings.save_to(folder / "settings.json"), std::nullopt);
    settings = Settings::load_from(folder / "settings.json");
    EXPECT_EQ(settings.hidden_metrics, Keys{});
}

// New settings start with every Specialized metric (metrics_hidden_at_first)
// ticked but hidden, so showing one is enough to calculate it, and HDR VMAF
// shown but unticked (General purpose: ticked, every SDR video would fail
// it); settings saved before PSNR YUV and SSIM YUV were ticked keep them as
// saved: shown and unticked, and hide PSNR YUV (avg. MSE) and VMAF YUV, which
// they did not list yet.
TEST(Settings, SpecializedMetricsStartTickedButHiddenInNewSettingsOnly) {
    using Keys = std::vector<std::string>;
    const Settings fresh;
    EXPECT_EQ(fresh.hidden_metrics, metrics_hidden_at_first());
    for (const std::string& key : metrics_hidden_at_first()) {
        EXPECT_TRUE(*fresh.default_compute(key)) << key;
    }
    EXPECT_FALSE(fresh.default_compute_vmaf_hdr);
    const test::Folder folder;
    std::ofstream(folder / "settings.json", std::ios::binary)
        << R"({"default_compute_psnr_yuv": false, "default_compute_ssim_yuv": false, "default_compute_vmaf_hdr": false,)"
           R"( "hidden_metrics": ["ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi", "ciede2000"],)"
           R"( "listed_metrics": ["vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr", "psnr", "ssim", "psnr_yuv", "ssim_yuv",)"
           R"( "xpsnr", "ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi", "ciede2000", "ssimulacra2", "butteraugli",)"
           R"( "cvvdp"]})";
    const Settings saved = Settings::load_from(folder / "settings.json");
    EXPECT_FALSE(saved.default_compute_psnr_yuv);
    EXPECT_FALSE(saved.default_compute_ssim_yuv);
    EXPECT_FALSE(saved.default_compute_vmaf_hdr);
    EXPECT_EQ(saved.hidden_metrics,
              (Keys{"ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi", "ciede2000", "psnr_yuv_mse", "vmaf_yuv"}));
}

// Settings > Appearance > Readout: read back as saved, and the
// defaults (every metric, upper left, no flipping) for a file without them.
TEST(Settings, TheGraphReadoutsSettingsAreReadBack) {
    const test::Folder folder;
    std::ofstream(folder / "settings.json", std::ios::binary)
        << R"({"graph_readout": "compact", "graph_readout_corner": "lower_right", "graph_readout_flip": true})";
    const Settings read = Settings::load_from(folder / "settings.json");
    EXPECT_EQ(read.graph_readout, "compact");
    EXPECT_EQ(read.graph_readout_corner, "lower_right");
    EXPECT_TRUE(read.graph_readout_flip);
    std::ofstream(folder / "empty.json", std::ios::binary) << "{}";
    const Settings defaults = Settings::load_from(folder / "empty.json");
    EXPECT_EQ(defaults.graph_readout, "full");
    EXPECT_EQ(defaults.graph_readout_corner, "upper_left");
    EXPECT_FALSE(defaults.graph_readout_flip);
}

// The settings read are saved as the Python app saves them, to the byte:
// every setting in its order, indented as json.dumps(indent=2) indents,
// text past ASCII escaped, and the CVVDP presets' keys in their order.
TEST(Settings, SavesSettingsJsonAsThePythonAppDoes) {
    const nlohmann::json reference = test::load_reference("settings.json");
    const test::Folder folder;
    int saved = 0;
    for (const nlohmann::json& item : reference["cases"]) {
        if (item["saved"].is_null()) {
            continue;
        }
        SCOPED_TRACE(item["name"].get<std::string>());
        std::ofstream(folder / "read.json", std::ios::binary) << item["file"].get<std::string>();
        const Settings settings = Settings::load_from(folder / "read.json");
        ASSERT_EQ(settings.save_to(folder / "settings.json"), std::nullopt);
        EXPECT_EQ(platform::read_file(folder / "settings.json"), item["saved"].get<std::string>());
        ++saved;
    }
    EXPECT_GT(saved, 0);
}

// Every setting keeps its value over a save and a start, and keeps it as its own: of a file with some settings changed,
// each is read and saved again as it was. Which are changed goes by the bits of their numbers, a round for each bit:
// each setting is changed in one, and of any two one is changed without the other, so that two mixed up are seen too
// (each alone would be 140 files). A new setting is looked at without a line here, unless it takes no made-up value;
// one that is not saved at all fails SavesSettingsJsonAsThePythonAppDoes.
TEST(Settings, EverySettingIsReadAndSavedAgainAsItself) {
    const Json defaults = Json::parse(Settings().text());
    // The values that cannot be made from the default: lists that are empty by default and not of texts, the key and
    // mouse bindings, which the file holds only once changed, and the list every save fills up with the metrics.
    std::vector<std::string> listed = defaults.at("listed_metrics");
    listed.insert(listed.begin(), "a_metric_of_another_version");
    const std::map<std::string, Json> by_hand{
        {"weak_segment_profiles", Json::parse(R"([{"name": "changed"}])")},
        {"cvvdp_presets", Json::parse(R"([{"name": "changed"}])")},
        {"saved_results_column_widths", Json::array({123})},
        {"listed_metrics", listed},
        {"key_bindings", Json::parse(R"({"run": "Ctrl+R"})")},
        {"mouse_bindings", Json::parse(R"({"middle_click": "play_pause"})")},
    };
    const auto changed = [](const Json& value) {
        return value.is_boolean()          ? Json(!value.get<bool>())
               : value.is_number_integer() ? Json(value.get<int>() + 7)
               : value.is_string()         ? Json("changed")
                                           : Json::array({"changed"});
    };
    std::map<std::string, Json> changes = by_hand;
    for (const auto& [key, value] : defaults.items()) {
        changes.try_emplace(key, changed(value));
    }
    for (std::size_t bit = 1; bit <= changes.size(); bit *= 2) {
        Json file = defaults;
        std::size_t number = 1;
        for (const auto& [key, value] : changes) {
            if ((number++ & bit) != 0) {
                file[key] = value;
            }
        }
        const Json saved = Json::parse(Settings::from_object_text(file.dump()).text());
        EXPECT_EQ(Json::diff(file, saved), Json::array()) << "what the save made of the file";
    }
}

// A settings.json there that can't be opened (held by another program
// without sharing, as a backup may hold it) was read as missing: the
// defaults, saved over the user's settings at the next save. Now it is the
// defaults with `unopened` said, and never saved over. One not there is the
// defaults, saved, as before.
TEST(Settings, OneThereButNotOpenedIsNeverSavedOver) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    const std::string text = R"({"theme": "light", "language": "de"})";
    std::ofstream(file, std::ios::binary) << text;
#ifdef _WIN32
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, file.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    const Settings settings = Settings::load_from(file, std::chrono::milliseconds(0));
    std::optional<std::string> refused = settings.save_to(file);
    _close(held);
#else
    // No access, as to another user's file. (A folder named settings.json stood in for it, but libc++ opens a
    // folder without an error.)
    namespace fs = std::filesystem;
    fs::permissions(file, fs::perms::none);
    if (std::ifstream(file)) {
        fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write);
        GTEST_SKIP() << "run as root, who reads any file";
    }
    const Settings settings = Settings::load_from(file, std::chrono::milliseconds(0));
    std::optional<std::string> refused = settings.save_to(file);
    fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write);
#endif
    EXPECT_FALSE(settings.unopened.empty());
    EXPECT_EQ(settings.theme, Settings::defaults().theme);
    ASSERT_TRUE(refused.has_value());
    EXPECT_TRUE(refused->starts_with("Could not save settings: settings.json could not be read")) << *refused;
    refused = settings.save_to(file);  // no longer held: still not saved over
    EXPECT_TRUE(refused.has_value());
    EXPECT_EQ(platform::read_file(file), text);
    EXPECT_EQ(Settings::load_from(file).language, "de");

    const std::filesystem::path missing = folder / "missing" / "settings.json";
    const Settings fresh = Settings::load_from(missing, std::chrono::milliseconds(0));
    EXPECT_TRUE(fresh.unopened.empty());
    EXPECT_TRUE(fresh.damaged.empty());
    EXPECT_EQ(fresh.save_to(missing), std::nullopt);
}

#ifdef _WIN32
// A part of the file locked by another program is a read that fails on the
// way: what came before it was taken for the whole file, a damaged one.
TEST(Settings, OneReadInPartIsNotADamagedOne) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    ASSERT_EQ(Settings().save_to(file), std::nullopt);
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, file.c_str(), _O_RDWR | _O_BINARY, _SH_DENYNO, 0), 0);
    ASSERT_EQ(_lseek(held, 4096, SEEK_SET), 4096);
    ASSERT_EQ(_locking(held, _LK_NBLCK, 100), 0);
    const Settings settings = Settings::load_from(file, std::chrono::milliseconds(0));
    _close(held);
    EXPECT_FALSE(settings.unopened.empty());
    EXPECT_FALSE(std::filesystem::exists(folder / "settings.json.unreadable"));
}
#endif

// --settings naming a folder: said as such. (Linux opens one, and gives the
// largest number there is as its size.)
TEST(Settings, AFolderIsNoSettingsFile) {
    const test::Folder folder;
    try {
        Settings::load_checked(folder.path());
        FAIL() << "a folder was read";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(std::string(error.what()).ends_with(": it is not a settings file (a folder or a device)"))
            << error.what();
    }
    EXPECT_FALSE(Settings::load_from(folder.path(), std::chrono::milliseconds(0)).unopened.empty());
}

// Each default changed in Settings reaches the options new videos start with,
// and alone: the rest, what the user chose in Options, stays.
TEST(Settings, EachChangedDefaultReachesTheOptions) {
    const auto options_of = [](const Settings& settings) {
        VmafOptions options;
        settings.take_default_routes(options);
        settings.take_default_metrics(options);
        return options;
    };
    const Settings before;
    const auto defaults = nlohmann::ordered_json::parse(before.text());
    int changes = 0;
    for (const auto& [key, value] : defaults.items()) {
        if (!key.starts_with("default_")) {
            continue;
        }
        auto file = defaults;
        file[key] = value.is_boolean() ? nlohmann::ordered_json(!value.get<bool>())
                                       : nlohmann::ordered_json("another build");
        const VmafOptions was = options_of(before);
        const VmafOptions now = options_of(Settings::from_object_text(file.dump()));
        VmafOptions options = was;
        options.n_subsample = 5;
        VmafOptions expected = now;
        expected.n_subsample = 5;
        take_changed_defaults(options, was, now);
        EXPECT_TRUE(options == expected) << key;
        changes += was == now ? 0 : 1;
    }
    EXPECT_GE(changes, 20);
}

// Two programs with the same settings.json: each saves what was changed in it,
// and the other's changes stay. A setting changed in both is the last one's.
TEST(Settings, ASaveKeepsWhatAnotherProgramChanged) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    ASSERT_EQ(Settings().save_to(file), std::nullopt);
    const Settings started = Settings::load_from(file);
    Settings other = started;
    other.theme = "dark";
    other.graph_worst_frames = 37;
    other.hidden_metrics.clear();
    other.key_bindings_json = R"({"play_pause": ["P"]})";
    ASSERT_EQ(other.save_changes(started, file), std::nullopt);
    Settings mine = started;
    mine.theme = "light";
    mine.highlight_best_worst = !started.highlight_best_worst;
    ASSERT_EQ(mine.save_changes(started, file), std::nullopt);

    Settings both = other;
    both.theme = "light";
    both.highlight_best_worst = mine.highlight_best_worst;
    EXPECT_EQ(Settings::load_from(file).text(), both.text());

    // Back to the standard keys: the setting is then not in the file at all.
    Settings reset = Settings::load_from(file);
    const Settings before = reset;
    reset.key_bindings_json = "{}";
    ASSERT_EQ(reset.save_changes(before, file), std::nullopt);
    EXPECT_EQ(Settings::load_from(file).key_bindings_json, Settings().key_bindings_json);

    // Gone meanwhile: all of these, not the defaults with the last change.
    std::filesystem::remove(file);
    ASSERT_EQ(mine.save_changes(mine, file), std::nullopt);
    EXPECT_EQ(Settings::load_from(file).text(), mine.text());
}

// A file an older version saved lacks settings whose absence is read as
// something (a metric it did not have is hidden; CAMBI, CIEDE2000 and MS-SSIM
// follow VMAF's place). A save of one change leaves all of that as the window
// has it.
TEST(Settings, ASaveIntoAnOlderVersionsFileChangesNothingElse) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    const auto saved_into = [&file](const std::string& text, const auto& change) {
        std::ofstream(file, std::ios::binary) << text;
        const Settings before = Settings::load_from(file);
        Settings now = before;
        change(now);
        EXPECT_EQ(now.save_changes(before, file), std::nullopt);
        EXPECT_EQ(Settings::load_from(file).text(), now.text()) << text;
    };
    const std::string v26 = R"({"hidden_metrics": ["xpsnr"], "default_vmaf_on_gpu": true})";
    saved_into(v26, [](Settings& now) { now.hidden_metrics.clear(); });
    saved_into(v26, [](Settings& now) { now.default_vmaf_on_gpu = false; });
    saved_into(R"({"auto_export": "folder"})", [](Settings& now) { now.after_run_export = false; });
    saved_into(R"({"theme": "mocha", "remember_window_size": false})", [](Settings& now) { now.theme = "light"; });
}

// What this version does not know, or can't read, stays in the file: a newer
// version's settings, a service's token among them, went at every save of an
// older one beside it. A value it can't read is replaced once the user
// changes that setting. The old after-run choices, carried over, go.
TEST(Settings, ASaveKeepsWhatThisVersionCannotRead) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    std::ofstream(file, std::ios::binary)
        << R"({"new_service_token": "theirs", "new_list": [1, {"a": null}], "graph_worst_frames": "all",)"
        << R"( "notify_title": {"de": "x"}, "key_bindings": [], "listed_metrics": 5, "auto_export": "folder"})";
    const Settings before = Settings::load_from(file);
    Settings now = before;
    now.theme = "light";
    ASSERT_EQ(now.save_changes(before, file), std::nullopt);
    const auto saved = [&file] { return nlohmann::ordered_json::parse(platform::read_file(file).value()); };
    EXPECT_EQ(saved()["new_service_token"], "theirs");
    EXPECT_EQ(saved()["new_list"].dump(), R"([1,{"a":null}])");
    EXPECT_EQ(saved()["graph_worst_frames"], "all");
    EXPECT_EQ(saved()["notify_title"].dump(), R"({"de":"x"})");
    EXPECT_EQ(saved()["key_bindings"].dump(), "[]");
    EXPECT_EQ(saved()["theme"], "light");
    // The metrics this version has, or the new ones would hide again at each start.
    EXPECT_EQ(static_cast<long long>(saved()["listed_metrics"].size()), listed_metric_count());
    EXPECT_FALSE(saved().contains("auto_export"));

    const Settings last = now;
    now.graph_worst_frames = 12;
    ASSERT_EQ(now.save_changes(last, file), std::nullopt);
    EXPECT_EQ(saved()["graph_worst_frames"], 12);
    EXPECT_EQ(saved()["new_service_token"], "theirs");
}

// An import writes every setting it takes, also one it has as this program
// does, which another has changed since.
TEST(Settings, AnImportsSettingsAreAllWritten) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    Settings other;
    other.theme = "light";
    other.language = "de";
    ASSERT_EQ(other.save_to(file), std::nullopt);
    const Settings here;
    EXPECT_EQ(here.save_changes(here, file, {"theme"}), std::nullopt);
    EXPECT_EQ(Settings::load_from(file).theme, here.theme);
    EXPECT_EQ(Settings::load_from(file).language, "de");
}

// The file can't be read as it is saved: left as it is, and said. Damaged
// meanwhile, its copy is kept and every setting written. What is left out of
// it is not logged again at every save.
TEST(Settings, ASaveIntoAFileNotReadOrDamaged) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    const Settings before;
    Settings now;
    now.theme = "light";
    std::ofstream(file, std::ios::binary) << R"({"language": "de)";
    ASSERT_EQ(now.save_changes(before, file), std::nullopt);
    EXPECT_EQ(Settings::load_from(file).text(), now.text());
    EXPECT_EQ(platform::read_file(folder / "settings.json.unreadable"), R"({"language": "de)");

    std::filesystem::remove(folder / "settings.json.unreadable");
    std::filesystem::create_directory(folder / "settings.json.unreadable");
    std::ofstream(file, std::ios::binary) << "null";
    EXPECT_EQ(now.save_changes(before, file), "Could not save settings: settings.json could not be read");
    EXPECT_EQ(platform::read_file(file), "null");

    std::ofstream(file, std::ios::binary) << R"({"language": 5, "mouse_bindings": {"click": "play_pause"}})";
    std::vector<std::string> logged;
    app_log::forward_lines([&logged](int, std::string_view, std::string_view text) { logged.emplace_back(text); });
    EXPECT_EQ(now.save_changes(before, file), std::nullopt);
    app_log::forward_lines({});
    EXPECT_EQ(logged, std::vector<std::string>());

    now.unopened = "not read as the window started";
    std::ofstream(file, std::ios::binary) << R"({"language": "de"})";
    EXPECT_EQ(now.save_changes(before, file), "Could not save settings: not read as the window started");
    EXPECT_EQ(platform::read_file(file), R"({"language": "de"})");
}

// A damaged settings.json is the defaults, said, with what it held kept
// beside it; one of nothing (a power cut's) has nothing to keep, and leaves
// an earlier one's copy. Where no copy can be kept, it is not saved over.
TEST(Settings, ADamagedOneIsSaidAndKept) {
    const test::Folder folder;
    const std::filesystem::path file = folder / "settings.json";
    const std::filesystem::path copy = folder / "settings.json.unreadable";
    const auto read = [&file](const std::string& text) {
        std::ofstream(file, std::ios::binary) << text;
        return Settings::load_from(file, std::chrono::milliseconds(0));
    };
    for (const std::string text : {"null", R"({"theme": "light", "langu)"}) {
        std::filesystem::remove(copy);
        const Settings settings = read(text);
        EXPECT_TRUE(settings.damaged.ends_with("kept as settings.json.unreadable")) << text << ": " << settings.damaged;
        EXPECT_EQ(settings.text(), Settings().text());
        EXPECT_EQ(platform::read_file(copy), text);
    }
    for (const std::string& nothing : {std::string(), std::string(300, '\0')}) {
        EXPECT_EQ(read(nothing).damaged, "settings.json was empty: the defaults are used");
        EXPECT_EQ(platform::read_file(copy), R"({"theme": "light", "langu)");
    }
    EXPECT_TRUE(read(R"({"theme": "light"})").damaged.empty());

    // Damaged again: the first copy stays, as the defaults were in use since.
    EXPECT_TRUE(read(R"({"theme": "da)").damaged.ends_with("stays the copy of the one damaged first"));
    EXPECT_EQ(platform::read_file(copy), R"({"theme": "light", "langu)");

    std::filesystem::remove(copy);
    std::filesystem::create_directory(copy);
    const Settings unkept = read("null");
    EXPECT_FALSE(unkept.unopened.empty());
    EXPECT_TRUE(unkept.save_to(file).has_value());
    EXPECT_EQ(platform::read_file(file), "null");
}

// The settings can hold Settings > Notifications' keys as plain text (on
// Linux and macOS, where they cannot be encrypted), so they are the user's
// alone, whatever the umask: the app's folder 0700, the file and the copy
// kept of one that could not be read 0600, and a file elsewhere (--settings)
// 0600 too, its folder left as it is. On Windows (where the
// profile folder's ACL does this) none is left read-only, which would stop
// the next save.
TEST(Settings, KeptFromOtherUsers) {
    const test::Folder folder;
    const std::filesystem::path profile = folder / "profile";
    const std::filesystem::path file = profile / "settings.json";
    const test::ScopedVariable home("VML_HOME", platform::path_text(profile));
    ASSERT_EQ(Settings().save_to(Settings::file()), std::nullopt);
    ASSERT_TRUE(std::filesystem::exists(file));
    std::filesystem::remove(file);
    std::ofstream(file, std::ios::binary) << R"({"discord_webhook": "https://discord.com/api/webh)";
    Settings::load_from(file);
    const std::filesystem::path copy = profile / "settings.json.unreadable";
    ASSERT_TRUE(std::filesystem::exists(copy));
    ASSERT_EQ(Settings().save_to(file), std::nullopt);
    ASSERT_EQ(Settings().save_to(file), std::nullopt);  // replaces it
    using std::filesystem::perms;
    const auto permissions = [](const std::filesystem::path& path) {
        return std::filesystem::status(path).permissions() & perms::all;
    };
    const std::filesystem::path own_folder = folder / "scripts";
    std::filesystem::create_directory(own_folder);
    const perms as_it_was = permissions(own_folder);
    const std::filesystem::path mine = own_folder / "mine.json";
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

// A settings file cut off in a key is logged by where it stops being JSON,
// never by the text there (nlohmann's "last read: '...'"), part of the key.
TEST(Settings, UnreadableFileLoggedWithoutItsText) {
    const test::Folder folder;
    std::ofstream(folder / "settings.json", std::ios::binary)
        << "{\n  \"pushover_enabled\": true,\n  \"pushover_token\": \"made-up-token-1234";
    std::vector<std::string> logged;
    app_log::forward_lines([&logged](int, std::string_view, std::string_view text) { logged.emplace_back(text); });
    Settings::load_from(folder / "settings.json");
    app_log::forward_lines({});
    ASSERT_EQ(logged.size(), 1u);
    EXPECT_EQ(logged[0].find("made-up"), std::string::npos) << logged[0];
    EXPECT_NE(logged[0].find("it isn't JSON at line 3, column "), std::string::npos) << logged[0];
}

// A key typed in as something else (a number, a list of webhook URLs) is
// logged by its type, never its value; another setting by its value.
TEST(Settings, AKeyOfTheWrongTypeLoggedWithoutIt) {
    const test::Folder folder;
    std::ofstream(folder / "settings.json", std::ios::binary)
        << R"({"pushover_user": 123456789, "slack_webhook": ["https://hooks.slack.com/services/T0/B0/made-up"],)"
        << R"( "weak_segment_min_frames": "four"})";
    std::vector<std::string> logged;
    app_log::forward_lines([&logged](int, std::string_view, std::string_view text) { logged.emplace_back(text); });
    Settings::load_from(folder / "settings.json");
    app_log::forward_lines({});
    std::string all;
    for (const std::string& line : logged) {
        all += line + "\n";
    }
    EXPECT_EQ(logged.size(), 3u) << all;
    EXPECT_EQ(all.find("123456789"), std::string::npos) << all;
    EXPECT_EQ(all.find("made-up"), std::string::npos) << all;
    EXPECT_NE(all.find("pushover_user is a JSON number, not a <class 'str'>"), std::string::npos) << all;
    EXPECT_NE(all.find("slack_webhook is a JSON array, not a <class 'str'>"), std::string::npos) << all;
    EXPECT_NE(all.find("weak_segment_min_frames is 'four'"), std::string::npos) << all;
}

// What a new video calculates: its default ticks in the registry's order,
// a plane with its metric while planes are shown, less the metrics hidden.
// Only listed metrics count as hidden, and hiding every one hides none.
TEST(Settings, TheDefaultMetricsLeaveOutTheHiddenOnes) {
    Settings settings;
    for (const MetricDefinition& metric : metrics()) {
        if (bool* ticked = settings.default_compute(metric.key)) {
            *ticked = false;
        }
    }
    settings.default_compute_vmaf = true;
    settings.default_compute_ssim_yuv = true;
    settings.default_compute_ssimulacra2 = true;
    settings.show_yuv_planes = true;
    settings.hidden_metrics.clear();  // the metrics hidden at first
    const std::vector<std::string> all{"vmaf", "ssimulacra2", "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"};
    EXPECT_EQ(default_metric_keys(settings), all);

    settings.hidden_metrics = {"ssim_yuv_u", "no_such_metric"};  // a plane and an unknown key: not hidden
    EXPECT_TRUE(hidden_metrics_of(settings).empty());
    EXPECT_EQ(default_metric_keys(settings), all);

    settings.hidden_metrics = {"ssim_yuv"};  // its planes go with it
    EXPECT_EQ(default_metric_keys(settings), (std::vector<std::string>{"vmaf", "ssimulacra2"}));

    settings.show_yuv_planes = false;
    settings.hidden_metrics.clear();
    EXPECT_EQ(default_metric_keys(settings), (std::vector<std::string>{"vmaf", "ssimulacra2", "ssim_yuv"}));

    settings.hidden_metrics.clear();
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane()) {
            settings.hidden_metrics.emplace_back(metric.key);
        }
    }
    EXPECT_TRUE(hidden_metrics_of(settings).empty());  // every one hidden: none is
    settings.hidden_metrics.erase(std::find(settings.hidden_metrics.begin(), settings.hidden_metrics.end(), "vmaf"));
    EXPECT_EQ(default_metric_keys(settings), (std::vector<std::string>{"vmaf"}));  // all but VMAF hidden
}

}  // namespace
}  // namespace vml

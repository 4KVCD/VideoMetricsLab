// Legacy cache compatibility uses the pre-v2.1 comparison files and metric_cache.json.
#include "../device_groups.h"
#include "run_saves.h"
#include "vml/metric_cache.h"
#include "vml/colour.h"
#include "vml/cvvdp.h"
#include "vml/film_grain_detect.h"
#include "vml/metrics.h"

#include <gtest/gtest.h>
#include <miniz.h>
#include <sqlite3.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <windows.h>
#include <sddl.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "folder_edit.h"
#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "reference.h"
#include "saved_identity.h"
#include "saved_scores.h"
#include "test_scopes.h"
#include "vml/build_info.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_choice.h"
#include "vml/npz.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/result_json.h"
#include "vml/saved_index.h"
#include "vml/saved_audit.h"
#include "vml/saved_relocation.h"
#include "vml/saved_results.h"
#include "vml/bitrate_store.h"
#include "vml/file_fingerprint.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "vml/sha256.h"
#include "vml/speed_history.h"

namespace vml {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using Strings = std::vector<std::string>;

// Parse the legacy fixture once. Every writer still gets its own copy of the result and fresh files.
const json& legacy_fixture() {
    static const auto data = test::load_reference("metric_cache.json");
    return data;
}

std::string comparison_hash(const std::string& source, const std::string& test, const json& recipe) {
    const auto bytes = python_json_compact({{"source", source}, {"distorted", test}, {"recipe", recipe}});
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hexdigest();
}

MetricResultSet only_metric(const FrameMetricResult& frame) {
    MetricResultSet metrics;
    metrics.add(frame);
    return metrics;
}

std::size_t metric_count(const std::optional<CachedComparison>& loaded) {
    return loaded ? loaded->first.metric_results.keys().size() : 0U;
}

std::vector<fs::path> npz_files(const fs::path& directory) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() == ".npz") files.push_back(entry.path());
    }
    return files;
}

std::optional<Device> device_or_none(const json& data) {
    if (data.is_null()) {
        return std::nullopt;
    }
    return data.get<Device>();
}

void touch(const fs::path& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; }

void change_time(const fs::path& file, std::chrono::seconds delta) {
    fs::last_write_time(file, fs::last_write_time(file) + delta);
}

void change_score_times(const fs::path& directory, std::chrono::seconds delta) {
    for (const auto& file : fs::directory_iterator(directory)) change_time(file.path(), delta);
}

// copy_file preserves timestamps on Windows but may change them on macOS.
void copy_keeping_time(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to);
    fs::last_write_time(to, fs::last_write_time(from));
}

// Use the current identity, as the Bitrate tab does.
std::optional<SavedBitrate> saved_bitrate_of_file(const fs::path& base, const std::string& hash,
                                                  const fs::path& path) {
    return load_saved_bitrate(base, hash, path, {file_identity(path)});
}

// Give the file a non-round NTFS/APFS timestamp, precise to 100 ns.
fs::file_time_type fine_time(const fs::path& file) {
    using Duration = fs::file_time_type::duration;
    const auto whole = std::chrono::time_point_cast<Duration>(
        std::chrono::floor<std::chrono::seconds>(fs::last_write_time(file)));
    const fs::file_time_type time =
        whole + std::chrono::duration_cast<Duration>(std::chrono::nanoseconds(123'456'700));
    fs::last_write_time(file, time);
    return time;
}

// `time` as a FAT disk keeps it: up to the next whole 2 s.
fs::file_time_type on_fat(fs::file_time_type time) {
    using Duration = fs::file_time_type::duration;
    return std::chrono::time_point_cast<Duration>(std::chrono::floor<std::chrono::seconds>(time)) +
           std::chrono::seconds(2);
}

// Copy the old app's scores into the current comparison directory.
void lay_saved_scores(const test::Folder& folder, const fs::path& base,
                      const ComparisonRecipe& recipe) {
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const auto directory = recipe_directory(base, folder / "s.mp4", folder / "t.mp4", recipe);
    fs::create_directories(directory);
    const auto from = fs::path(VML_REFERENCE_DIR) / "metric_cache";
    for (const fs::directory_entry& entry : fs::directory_iterator(from)) {
        fs::copy_file(entry.path(), directory / entry.path().filename());
    }
}

// Each YUV score also exposes Y under the plain metric key.
void expect_loaded(const std::optional<CachedComparison>& loaded,
                   const json& expected, const std::string& label) {
    if (expected.empty()) {
        EXPECT_FALSE(loaded.has_value());
        return;
    }
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(loaded->second, label);
    const MetricResultSet& results = loaded->first.metric_results;
    std::size_t luma_planes = 0;
    for (const std::string& key : results.keys()) {
        if (const std::string plain(saved_as(key)); plain != key) {
            SCOPED_TRACE(key);
            ASSERT_NE(results.frame(plain), nullptr);
            EXPECT_EQ(results.frame(key)->values, results.frame(plain)->values);
            ++luma_planes;
        }
    }
    ASSERT_EQ(results.keys().size(), expected.size() + luma_planes);
    for (const json& metric : expected) {
        const std::string key = metric.at("key");
        SCOPED_TRACE(key);
        const MetricProvenance wanted = test::provenance_from(metric.at("provenance"));
        const MetricProvenance* provenance = nullptr;
        if (metric.at("kind") == "sequence") {
            const SequenceMetricResult* sequence = results.sequence(key);
            ASSERT_NE(sequence, nullptr);
            EXPECT_EQ(sequence->score, *test::reference_number(metric.at("score")));
            EXPECT_EQ(sequence->values,
                      metric.contains("values") ? test::floats_from(metric.at("values")) : std::vector<float>{});
            provenance = &sequence->provenance;
        } else {
            const FrameMetricResult* frame = results.frame(key);
            ASSERT_NE(frame, nullptr);
            EXPECT_EQ(frame->frame, metric.at("frame").get<std::vector<int>>());
            EXPECT_EQ(frame->time, test::reference_numbers(metric.at("time")));
            EXPECT_EQ(frame->values, test::floats_from(metric.at("values")));
            provenance = &frame->provenance;
        }
        EXPECT_EQ(provenance->implementation, wanted.implementation);
        EXPECT_EQ(provenance->implementation_version, wanted.implementation_version);
        EXPECT_EQ(provenance->compute_backend, wanted.compute_backend);
        EXPECT_EQ(provenance->implementation_compatibility_id, wanted.implementation_compatibility_id);
        EXPECT_EQ(provenance->parameters, wanted.parameters);
    }
}

// A saved score is found by the exact bytes of the recipe and metric identities.
void check_request(const json& item) {
    SCOPED_TRACE(item.at("name").get<std::string>());
    const auto request = test::request_from(item);
    const json identity = request.recipe.identity();
    EXPECT_EQ(python_json_compact(identity), item.at("recipe").get<std::string>());
    EXPECT_EQ(comparison_hash("S", "D", identity), item.at("recipe_hash").get<std::string>());
    EXPECT_EQ(json(request.metric_backends), item.at("perceptual_backends"));
    ASSERT_EQ(request.metrics.size(), item.at("specs").size());
    for (std::size_t i = 0; i < request.metrics.size(); ++i) {
        const auto& spec = item.at("specs")[i];
        EXPECT_EQ(python_json_compact(request.metrics[i].identity()), spec.at("identity").get<std::string>());
        EXPECT_EQ(metric_identity_hash(request.metrics[i]), spec.at("hash").get<std::string>());
    }
}

TEST(MetricCache, ExecutionOptionsPreserveSavedScoresAndSampleIdentity) {
    test::SavedScores scores({"psnr"});
    VmafOptions options;
    const auto make_request = [&] {
        return analysis_request(options, {"psnr"}, {}, CvvdpSettings{}, scores.result.source_info,
                                scores.result.distorted_info);
    };
    scores.request = make_request();
    scores.save("t.mp4");
    const auto hit = [&] {
        scores.request = make_request();
        const auto read = scores.load("t.mp4");
        return read && read->first.metric_results.has("psnr");
    };
    ASSERT_TRUE(hit());
    options.n_threads = 4;
    options.gpu_decode = false;
    options.gpu_vendor = GpuVendor::amd;
    options.vvc_on_gpu = true;
    EXPECT_TRUE(hit());
    options.range_seeks.source.emplace().landed = 240;
    options.range_seeks.distorted.emplace().start = 1.5;
    options.structural_beside = {"3ssim"};
    options.vship_beside = {"cvvdp"};
    options.cvvdp_beside.resize_to_display = !options.cvvdp_beside.resize_to_display;
    options.test_lead_near = 4;
    options.ssim_step = 7;
    EXPECT_TRUE(hit());
    options.crop_mode = CropMode::manual;
    options.manual_source_crop = {2, 2, 0, 0};
    EXPECT_FALSE(hit());
    options.crop_mode = CropMode::automatic;
    EXPECT_TRUE(hit());
    options.scale_algorithm = "lanczos";
    EXPECT_FALSE(hit());
    options.scale_algorithm = std::string(default_scaler);
    EXPECT_TRUE(hit());

    const auto identity = [](const VmafOptions& settings) {
        const auto request = analysis_request(settings, {"psnr", "xpsnr", "3ssim", "hdr_ssim", "cvvdp"},
                                              {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        std::map<std::string, std::string> result;
        result["recipe"] = request.recipe.identity().dump();
        for (const auto& spec : request.metrics) result[spec.key] = spec.identity().dump();
        return result;
    };
    const auto base = identity({});
    options = VmafOptions{};
    options.n_threads = 7;
    options.gpu_vendor = GpuVendor::amd;
    options.vvc_on_gpu = true;
    options.gpu_decode = false;
    options.ssim_step = 3;
    options.source_lead_near = 5;
    options.range_unit = RangeUnit::frames;
    options.manual_test_crop = {1, 2, 3, 4};
    EXPECT_EQ(identity(options), base);
    options.n_subsample = 7;
    const auto sampled = identity(options);
    for (const auto key : {"recipe", "cvvdp", "xpsnr"}) EXPECT_EQ(base.at(key), sampled.at(key)) << key;
    for (const auto key : {"psnr", "3ssim", "hdr_ssim"}) EXPECT_NE(base.at(key), sampled.at(key)) << key;
    options.range_end = 8;
    EXPECT_NE(identity(options).at("recipe"), base.at("recipe"));
    options.range_end = 0;
    options.crop_mode = CropMode::manual;
    EXPECT_NE(identity(options).at("recipe"), base.at("recipe"));
}

TEST(MetricCache, EachChoiceNamesItsFolderAsItWasSaved) {
    VideoInfo video;
    video.width = 1920;
    video.height = 1080;
    video.fps = 24.0;
    video.duration = 10.0;
    video.nb_frames = 240;
    video.codec_name = "hevc";
    video.pix_fmt = "yuv420p10le";
    const auto identity_of = [](const VmafOptions& options, const VideoInfo& source, const VideoInfo& test) {
        return analysis_request(options, {"psnr"}, {}, CvvdpSettings{}, source, test).recipe.identity();
    };
    const auto specs = [&](const VmafOptions& options) {
        const auto request = analysis_request(options, {"psnr", "xpsnr"}, {}, CvvdpSettings{}, video, video);
        return std::pair{request.metrics.at(0).identity(), request.metrics.at(1).identity()};
    };
    VmafOptions execution;
    execution.n_threads = 4;
    execution.gpu_decode = false;
    const auto baseline = specs({});
    EXPECT_EQ(specs(execution), baseline);
    execution.n_subsample = 7;
    const auto sampled = specs(execution);
    EXPECT_NE(sampled.first, baseline.first);
    EXPECT_EQ(sampled.second, baseline.second);

    const auto unchosen = identity_of({}, video, video);
    // Compare the actual bytes used for hashing. 204 and 204.0 name different folders.
    const auto check = [&](const json& changes, auto choose) {
        SCOPED_TRACE(changes.dump());
        VmafOptions options;
        auto source = video;
        auto test = video;
        choose(options, source, test);
        auto expected = unchosen;
        expected.update(changes);
        EXPECT_EQ(python_json_compact(identity_of(options, source, test)), python_json_compact(expected));
    };
    check({{"crop_mode", "none"}}, [](auto& o, auto&, auto&) { o.crop_mode = CropMode::none; });
    check({{"crop_mode", "source"}}, [](auto& o, auto&, auto&) { o.crop_mode = CropMode::source_only; });
    check(json::parse(R"({"crop_mode": "manual",
        "manual_source_crop": {"top": 1, "bottom": 2, "left": 3, "right": 4},
        "manual_distorted_crop": {"top": 5, "bottom": 6, "left": 7, "right": 8}})"),
        [](auto& o, auto&, auto&) {
            o.crop_mode = CropMode::manual;
            o.manual_source_crop = {1, 2, 3, 4};
            o.manual_test_crop = {5, 6, 7, 8};
        });
    check(json::object(), [](auto& o, auto&, auto&) { o.manual_source_crop = {1, 2, 3, 4}; });
    check({{"scale_algorithm", "lanczos"}}, [](auto& o, auto&, auto&) { o.scale_algorithm = "lanczos"; });
    check({{"resample_test", {{"width", 1280}, {"label", "720p"}}}}, [](auto& o, auto&, auto&) {
        o.scale_algorithm = "lanczos";  // resolution tests have their own scaler
        o.resample_test = ResampleTarget{1280, "720p"};
    });
    check({{"resample_test", {{"width", 1280}, {"label", "720p"}, {"scaler", "lanczos"}}}},
          [](auto& o, auto&, auto&) { o.resample_test = ResampleTarget{1280, "720p", "lanczos"}; });
    check({{"duration_limit", 204.0}, {"range_unit", "frames"}, {"lead_frames", {{"source", 0}, {"distorted", 36}}}},
          [](auto& o, auto&, auto&) { o.leads.test = 36; });
    check({{"film_grain", {{"source", nullptr}, {"distorted", "h274-vvdec-v2"}}}}, [](auto&, auto&, auto& test) {
        test.codec_name = "vvc";
        test.film_grain = film_grain_h274;
    });
    check({{"film_grain", {{"source", "without"}, {"distorted", nullptr}}}}, [](auto&, auto& source, auto&) {
        source.codec_name = "av1";
        source.film_grain = film_grain_av1;
        source.with_film_grain = false;
    });
    check({{"coded_at_another_size", true}}, [](auto&, auto& s, auto&) { s.coded_at_another_size = true; });
    check({{"monochrome_h264", true}}, [](auto&, auto&, auto& test) { test.monochrome_h264 = true; });
    check({{"test_rate", 23.976}}, [](auto&, auto&, auto& test) {
        test.format_name = "hevc";
        test.fps = 24000.0 / 1001.0;
    });
}

// Missing videos use -1 for both size and time. Missing custom models use just the path.
TEST(MetricCache, FilesRequestsAndRecipesAsThePythonApp) {
    for (const auto& item : legacy_fixture().at("requests")) check_request(item);

    // A file's path, size and time contribute to the cache folder name.
    const test::Folder folder;
    touch(folder / "there.mkv", "12345");
    const auto here = platform::path_text(fs::canonical(folder.path()) / "");
    const std::string there = here + "there.mkv:5:" + std::to_string(*platform::modified_ns(folder / "there.mkv"));
    const std::string gone = here + "gone.mkv";
    EXPECT_EQ(file_identity(folder / "there.mkv"), there);
    EXPECT_EQ(file_identity(folder / "gone.mkv"), gone + ":-1:-1");
    for (const auto& [file, identity] : {std::pair{"there.mkv", there}, std::pair{"gone.mkv", gone}}) {
        VmafOptions options;
        options.model_choice = std::string(custom_model_choice);
        options.custom_model_path = platform::path_text(folder / file);
        const AnalysisRequest request =
            analysis_request(options, {"vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        EXPECT_EQ(request.metric("vmaf")->identity().at("parameters").at("custom_model"), identity);
    }
    const ComparisonRecipe recipe;
    EXPECT_EQ(recipe_hash(folder / "there.mkv", folder / "gone.mkv", recipe),
              comparison_hash(there, gone + ":-1:-1", recipe.identity()));
}

// The default scaler keeps the legacy identity and path.
TEST(MetricCache, SyntheticPathsPreserveScalerAndDisplayIdentity) {
    ComparisonRecipe bicubic;
    bicubic.resample_test = ResampleTarget{1920, "1080p"};
    ComparisonRecipe lanczos = bicubic;
    lanczos.resample_test->scaler = "lanczos";
    EXPECT_NE(lanczos.identity(), bicubic.identity());
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", *bicubic.resample_test),
              fs::path("film [downscale-1080p-upscale].mkv"));
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", *lanczos.resample_test),
              fs::path("film [downscale-1080p-lanczos-upscale].mkv"));
    EXPECT_EQ(resample_target_to_dict(bicubic.resample_test).dump(), R"({"width":1920,"label":"1080p"})");
    for (const ComparisonRecipe& recipe : {bicubic, lanczos}) {
        EXPECT_EQ(resample_target_from_dict(resample_target_to_dict(recipe.resample_test)), *recipe.resample_test);
    }
    json unknown = resample_target_to_dict(lanczos.resample_test);
    unknown["scaler"] = "../x";  // it goes into a path and FFmpeg's filters
    EXPECT_THROW(resample_target_from_dict(unknown), std::invalid_argument);

    // Only a complete display suffix identifies a companion, including on a grain variant.
    const fs::path film("encodes/film.mkv");
    const auto on_hdr = synthetic_cvvdp_display_variant_path(film, "HDR TV: 1000 nits / P3?");
    EXPECT_EQ(on_hdr, fs::path("encodes/film [CVVDP on HDR TV- 1000 nits - P3-].mkv"));
    EXPECT_EQ(cvvdp_display_variant_parent(on_hdr), film);
    const auto twin = synthetic_film_grain_variant_path(film, false);
    EXPECT_EQ(cvvdp_display_variant_parent(synthetic_cvvdp_display_variant_path(twin, "sdr")), twin);
    EXPECT_EQ(cvvdp_display_variant_parent(film), std::nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent(twin), std::nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent("encodes/film [CVVDP on sdr] cut.mkv"), std::nullopt);
}

// A legacy pair with real temporary input files. Some cases need several independent caches for the pair.
struct StoredPair {
    explicit StoredPair(const char* name = "stored") : stored(legacy_fixture().at(name)) {}

    test::Folder folder;
    fs::path source = folder.write("s.mp4", "s");
    fs::path distorted = folder.write("t.mp4", "t");
    const json& stored;
    AnalysisRequest request = test::request_from(stored);
    ComparisonResult made = test::result_from(stored.at("result"));

    fs::path save(const std::string& cache, const ComparisonRecipe& recipe, const ComparisonResult& result,
                  const std::string& label = "t") const {
        return store_result(folder / cache, source, distorted, recipe, result, label, request.metrics);
    }
    auto load(const std::string& cache, const ComparisonRecipe& recipe, const std::set<std::string>& again = {}) const {
        return load_result(folder / cache, source, distorted, recipe, request.metrics,
                           request.metric_backends, {}, again);
    }
};

// Old in-app CPU engines scored the source against itself. The previous libjxl tools already scaled correctly.
TEST(MetricCache, AResolutionTestsCpuScoresSavedUnscaledAreCalculatedAgain) {
    StoredPair pair;
    const ResampleTarget target{160, "160w"};
    VmafOptions options;
    options.resample_test = target;
    const Strings keys{"psnr", "ssimulacra2", "butteraugli"};
    const MetricBackends cpu{{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
    const auto request_of = [&](const VmafOptions& asked, const MetricBackends& backends) {
        return analysis_request(asked, keys, backends, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    };
    const auto test_request = request_of(options, cpu);
    const auto cpu_made = [](const std::string& key, const std::string& version, bool marked) {
        MetricProvenance made{key, version, "cpu", score_identity::libjxl_cpu(key),
                              {{"coverage_step", "1"},
                               {"color_tags", json(score_identity::cpu_colour_tags).dump()}}};
        if (marked) {
            made.parameters[std::string(score_identity::cpu_resample_via)] = "[160,90]";
        }
        return made;
    };
    const std::string engines(in_app_scoring_version);
    const MetricProvenance gpu_made{"Vship/ssimulacra2", "Vship-fast 5.1.2", "gpu",
                                    score_identity::vship_gpu("ssimulacra2"),
                                    {{"coverage_step", "1"},
                                     {"color_tags", json(score_identity::vship_colour_tags).dump()}}};
    // The result of a run that made SSIMULACRA2 and Butteraugli so.
    const auto made = [&](const MetricProvenance& ssimulacra2_made, const MetricProvenance& butteraugli_made,
                          bool resolution_test) {
        ComparisonResult result = pair.made;
        result.resample_target = resolution_test ? std::optional(target) : std::nullopt;
        FrameMetricResult ssimulacra2 = *result.metric_results.frame("ssimulacra2");
        FrameMetricResult butteraugli = ssimulacra2;
        butteraugli.key = "butteraugli";
        ssimulacra2.provenance = ssimulacra2_made;
        butteraugli.provenance = butteraugli_made;
        auto metrics = only_metric(*result.metric_results.frame("psnr"));
        metrics.add(ssimulacra2);
        metrics.add(butteraugli);
        result.metric_results = metrics;
        return result;
    };
    // Saved in its folder, then loaded by a run asking for `request`.
    const auto loaded = [&](const std::string& cache, const ComparisonResult& result, const AnalysisRequest& request) {
        pair.request = request;
        pair.save(cache, request.recipe, result);
        const auto read = pair.load(cache, request.recipe);
        return read ? read->first.metric_results : MetricResultSet();
    };
    const auto kept = [&](const ComparisonResult& result) {
        const auto request = request_of(result.resample_target ? options : VmafOptions{}, cpu);
        return reusable_keys(result, request.metrics, request.metric_backends,
                             [](const std::string&) { return false; },
                             colour_tags(result.source_info, result.distorted_info));
    };

    const ComparisonResult before =
        made(cpu_made("ssimulacra2", engines, false), cpu_made("butteraugli", engines, false), true);
    const auto from_before = loaded("test", before, test_request);
    EXPECT_TRUE(from_before.has("psnr"));
    EXPECT_FALSE(from_before.has("ssimulacra2"));
    EXPECT_FALSE(from_before.has("butteraugli"));
    const auto directory = recipe_directory(pair.folder / "test", pair.source, pair.distorted, test_request.recipe);
    const auto saved_butteraugli = [&directory] {
        std::optional<SavedScore> found;
        for (const auto& file : npz_files(directory)) {
            auto score = read_saved_score(file);
            if (score && std::holds_alternative<FrameMetricResult>(score->metric) &&
                std::get<FrameMetricResult>(score->metric).key == "butteraugli") {
                found = std::move(score);
            }
        }
        return found;
    };
    const auto unscaled = saved_butteraugli();
    ASSERT_TRUE(unscaled.has_value());
    EXPECT_TRUE(unscaled->outdated);
    EXPECT_EQ(kept(before), Strings{"psnr"});

    // Butteraugli made since, beside a GPU SSIMULACRA2 of the test.
    const auto since = made(gpu_made, cpu_made("butteraugli", engines, true), true);
    const MetricResultSet from_since =
        loaded("test", since, request_of(options, {{"ssimulacra2", Device::gpu}, {"butteraugli", Device::cpu}}));
    EXPECT_TRUE(from_since.has("ssimulacra2"));
    EXPECT_TRUE(from_since.has("butteraugli"));
    const auto scaled = saved_butteraugli();
    ASSERT_TRUE(scaled.has_value());
    EXPECT_FALSE(scaled->outdated);
    EXPECT_EQ(kept(made(cpu_made("ssimulacra2", engines, true), cpu_made("butteraugli", engines, true), true)), keys);
    // libjxl's tools', before the engines.
    const ComparisonResult tools =
        made(cpu_made("ssimulacra2", "libjxl 0.12.0", false), cpu_made("butteraugli", "libjxl 0.12.0", false), true);
    EXPECT_EQ(kept(tools), keys);

    // An ordinary comparison's.
    const ComparisonResult plain =
        made(cpu_made("ssimulacra2", engines, false), cpu_made("butteraugli", engines, false), false);
    const auto from_plain = loaded("plain", plain, request_of(VmafOptions{}, cpu));
    EXPECT_TRUE(from_plain.has("ssimulacra2"));
    EXPECT_TRUE(from_plain.has("butteraugli"));
    EXPECT_EQ(kept(plain), keys);
}

void check_psnr_planes(bool full) {
    SCOPED_TRACE(full ? "all planes" : "Y alone");
    StoredPair pair;
    const auto cache = pair.folder / "cache";
    auto& result = pair.made;
    const auto& request = pair.request;
    const auto psnr_spec = *request.metric("psnr");
    const auto psnr = *result.metric_results.frame("psnr");
    auto y = psnr;
    y.key = "psnr_yuv_y";
    y.exact.assign(y.values.begin(), y.values.end());
    if (!full) y.exact.front() += 1e-7;  // lost by rounding to six decimals
    result.metric_results = only_metric(y);
    std::vector<MetricRequestSpec> specs{psnr_spec};
    specs.front().key = y.key;
    if (full) {
        for (const char* key : {"psnr_yuv_u", "psnr_yuv_v"}) {
            auto plane = psnr;
            plane.key = key;
            result.metric_results.add(plane);
            specs.push_back(psnr_spec);
            specs.back().key = key;
        }
    }
    const auto& y_spec = specs.front();
    const auto write = [&](const std::vector<MetricRequestSpec>& asked) {
        return store_result(cache, pair.source, pair.distorted, request.recipe, result, "t", asked);
    };
    const auto directory = write(specs);
    const auto psnr_file = metric_path(directory, psnr_spec);
    EXPECT_EQ(metric_path(directory, y_spec), psnr_file);

    if (!full) {
        EXPECT_EQ(recipe_directory(cache, pair.source, pair.distorted, request.recipe), directory);
        EXPECT_EQ(npz_files(directory).size(), 1U);
        const auto check = [&](const MetricRequestSpec& spec) {
            SCOPED_TRACE(spec.key);
            const auto read = load_result(cache, pair.source, pair.distorted, request.recipe, {spec},
                                          request.metric_backends);
            ASSERT_TRUE(read);
            const auto* metric = read->first.metric_results.frame(spec.key);
            ASSERT_NE(metric, nullptr);
            EXPECT_EQ(metric->values, psnr.values);
            EXPECT_EQ(metric->exact, y.exact);
        };
        check(psnr_spec);
        check(y_spec);
        // A Y with no exact scores must leave the earlier scores intact.
        auto rounded = y;
        rounded.exact.clear();
        for (float& value : rounded.values) value += 1;
        result.metric_results = only_metric(rounded);
        write({y_spec});
        check(psnr_spec);
        clear_metrics(cache, pair.source, pair.distorted, request.recipe, {y_spec});
        EXPECT_FALSE(fs::exists(psnr_file));
        return;
    }

    const fs::path own_y_file = directory / ("psnr_yuv_y_" + metric_identity_hash(y_spec) + ".npz");
    // key -> the file it is read from, and its bytes as counted
    const auto listed = [&cache] {
        const auto list = list_saved_comparisons(cache);
        std::map<std::string, std::pair<fs::path, std::uintmax_t>> keys;
        for (const SavedScoreFile& score : list.at(0).scores) {
            EXPECT_TRUE(keys.emplace(score.key, std::pair(score.file, score.bytes)).second) << score.key;
        }
        return keys;
    };

    auto keys = listed();
    ASSERT_TRUE(fs::exists(saved_index::file(cache)));
    EXPECT_EQ(keys.size(), 4U);  // psnr, and the three planes
    EXPECT_EQ(keys.at("psnr").first, psnr_file);
    EXPECT_EQ(keys.at("psnr_yuv_y").first, psnr_file);
    EXPECT_EQ(keys.at("psnr_yuv_y").second, 0U);  // its bytes are PSNR's
    EXPECT_TRUE(keys.contains("psnr_yuv_u") && keys.contains("psnr_yuv_v"));

    // A Y saved in a file of its own, by a version before: read in by a Rebuild, listed from that file.
    fs::copy_file(psnr_file, own_y_file);
    ASSERT_TRUE(saved_index::rebuild(cache).has_value());
    keys = listed();
    EXPECT_EQ(keys.at("psnr_yuv_y").first, own_y_file);

    // Saved again: the Y filed as PSNR, its old file removed, and the index told.
    write({y_spec});
    EXPECT_FALSE(fs::exists(own_y_file));
    keys = listed();
    EXPECT_EQ(keys.size(), 4U);
    EXPECT_EQ(keys.at("psnr_yuv_y").first, psnr_file);
}

TEST(MetricCache, PsnrLumaSharesOneFileAcrossExactScoresAndIndexMigration) {
    check_psnr_planes(false);
    check_psnr_planes(true);
}

// Before #40 there was no verdict. Infer it from the saved lengths and scores.
TEST(MetricCache, AFramePairingVerdictIsSavedOrMadeOnLoad) {
    test::SavedScores scores({"psnr"});
    ASSERT_TRUE(scores.request.recipe.compared_range().whole());
    ComparisonResult& result = scores.result;
    const FrameMetricResult psnr = *result.metric_results.frame("psnr");
    result.metric_results = only_metric(psnr);
    const long long pairs = scored_frame_pairs(result);
    for (VideoInfo* video : {&result.source_info, &result.distorted_info}) {
        video->fps = 24.0;
        video->duration = static_cast<double>(pairs + 10) / 24.0;  // 10 frames more than were scored
    }
    result.frames_short = frames_short_of_lengths(result, true, 1);
    ASSERT_TRUE(result.frames_short);
    result.frames_short->counts_refused = true;
    const auto directory = scores.save("t.mp4");
    std::optional<CachedComparison> loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(loaded->first.frames_short, result.frames_short);

    test::edit_json(directory / "context.json", [](json& context) { context.erase("frames_short"); });
    loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded.has_value());
    ASSERT_TRUE(loaded->first.frames_short);
    EXPECT_EQ(loaded->first.frames_short->scored_pairs, pairs);
    EXPECT_FALSE(loaded->first.frames_short->counted());
    EXPECT_EQ(frame_pairing_json(loaded->first).at("status"), "may_be_out_of_sync");
}

// Rules before 3 miscounted AVI gaps, Matroska VFW tracks and raw streams. MP4 counts are still valid.
TEST(MetricCache, FrameCountsOfAnEarlierRuleStandOnlyForMp4sOnLoad) {
    test::SavedScores scores;
    const FramesShort undecoded{200, 240, 240, 240, 240, 240};
    // The verdict loaded from a pair saved with `verdict` under `rule` (none: no marker).
    int pair = 0;
    const auto reloaded = [&](const std::string& extension, const FramesShort& verdict, std::optional<int> rule) {
        const std::string name = std::to_string(++pair) + extension;
        scores.result.frames_short = verdict;
        const auto directory = scores.save("t" + name, "s" + name);
        test::edit_json(directory / "context.json", [rule](json& context) {
            EXPECT_TRUE(context.at("frames_short").contains("counts_rule"));
            if (rule) {
                context["frames_short"]["counts_rule"] = *rule;
            } else {
                context["frames_short"].erase("counts_rule");
            }
        });
        const auto loaded = scores.load("t" + name, "s" + name);
        EXPECT_TRUE(loaded && loaded->first.frames_short);
        return loaded && loaded->first.frames_short ? *loaded->first.frames_short : FramesShort{};
    };
    const FramesShort old_avi = reloaded(".avi", undecoded, std::nullopt);
    EXPECT_TRUE(old_avi.to_count());
    EXPECT_EQ(old_avi.scored_pairs, 200);
    EXPECT_EQ(old_avi.source_length, 240);
    EXPECT_TRUE(reloaded(".DivX", undecoded, std::nullopt).to_count());
    EXPECT_TRUE(reloaded(".mkv", undecoded, 2).to_count());   // VFW-mode tracks were miscounted under 2
    EXPECT_EQ(reloaded(".avi", undecoded, 3), undecoded);     // counted by this rule: stands
    const FramesShort old_mp4 = reloaded(".mp4", undecoded, std::nullopt);
    EXPECT_EQ(old_mp4, undecoded);
    EXPECT_FALSE(old_mp4.in_step());  // still out of sync
    FramesShort refused{200, 240};
    refused.counts_refused = true;
    EXPECT_TRUE(reloaded(".264", refused, std::nullopt).to_count());
    EXPECT_FALSE(reloaded(".mov", refused, std::nullopt).to_count());
}

struct TwoSeconds : StoredPair {
    TwoSeconds() {
        for (auto* video : {&made.source_info, &made.distorted_info}) {
            video->fps = 2.0;
            video->nb_frames = 4;
        }
        auto cvvdp = *made.metric_results.sequence("cvvdp");
        cvvdp.frame = {0, 2};
        made.metric_results.add(cvvdp);
    }
    ComparisonRecipe ranged(long long start, long long end) const {
        auto recipe = request.recipe;
        recipe.range_start = start;
        recipe.range_end = end;
        return recipe;
    }
    void duration_limit();
    void whole_run();
};

void TwoSeconds::duration_limit() {
    SCOPED_TRACE("legacy duration limit vs explicit range");
    const auto& four = made;
    const auto& cvvdp = *four.metric_results.sequence("cvvdp");
    const auto first_frames = [&](std::size_t count) {
        ComparisonResult result = four;
        result.metric_results = MetricResultSet();
        for (const char* key : {"vmaf", "psnr", "ssimulacra2"}) {
            FrameMetricResult metric = *four.metric_results.frame(key);
            metric.frame.resize(count);
            metric.time.resize(count);
            metric.values.resize(count);
            result.metric_results.add(metric);
        }
        result.metric_results.add(cvvdp);
        return result;
    };
    const auto from_start = [&](const std::string& cache, long long end, const ComparisonResult& saved) {
        const auto recipe = ranged(0, end);
        save(cache, recipe, saved);
        const auto loaded = load(cache, recipe);
        return loaded ? loaded->first.metric_results : MetricResultSet();
    };

    const auto whole = from_start("four", 1, first_frames(4));
    ASSERT_NE(whole.frame("vmaf"), nullptr);
    ASSERT_NE(whole.frame("psnr"), nullptr);
    EXPECT_EQ(whole.frame("vmaf")->frame, (std::vector<int>{0, 1}));
    EXPECT_EQ(whole.frame("psnr")->frame, (std::vector<int>{0, 1}));
    ASSERT_NE(whole.sequence("cvvdp"), nullptr);
    EXPECT_EQ(whole.sequence("cvvdp")->frame, (std::vector<int>{0}));
    EXPECT_FLOAT_EQ(static_cast<float>(whole.sequence("cvvdp")->score), cvvdp.values.front());  // one second's JOD

    const auto two = from_start("two", 1, first_frames(2));
    EXPECT_FALSE(two.has("vmaf"));  // its last frame's motion had no next frame
    EXPECT_TRUE(two.has("psnr"));

    const auto three = from_start("three", 2, first_frames(3));  // the range [0, 2 s) is all four frames
    EXPECT_FALSE(three.has("psnr"));
    EXPECT_TRUE(three.has("cvvdp"));  // its run decoded the four frames within the limit

    ComparisonResult own = first_frames(2);
    FrameMetricResult vmaf = *own.metric_results.frame("vmaf");
    vmaf.provenance.parameters["range_frames"] = "[0,2]";
    own.metric_results = only_metric(vmaf);
    const auto own_scores = from_start("own", 1, own);
    ASSERT_NE(own_scores.frame("vmaf"), nullptr);
    EXPECT_EQ(own_scores.frame("vmaf")->frame, (std::vector<int>{0, 1}));
    // ... and never answer for the whole videos, wherever they were saved.
    EXPECT_FALSE(from_start("own whole", 0, own).has("vmaf"));

    const auto later = ranged(1, 2);
    own.metric_results.add(*first_frames(2).metric_results.frame("psnr"));  // no mark
    save("later", later, own);
    const auto loaded_later = load("later", later);
    ASSERT_TRUE(loaded_later);
    EXPECT_TRUE(loaded_later->first.metric_results.has("vmaf"));
    EXPECT_FALSE(loaded_later->first.metric_results.has("psnr"));
}

SequenceMetricResult with_lead(SequenceMetricResult cvvdp) {
    cvvdp.frame = {3, 4, 6};
    cvvdp.time = {1.5, 2.0, 3.0};
    cvvdp.values = {7.0F, 8.0F, 9.0F};
    cvvdp.provenance.parameters["cvvdp_frames_reached"] = "8";
    return cvvdp;
}

void make_run_with_lead(test::SavedScores& scores, const std::map<std::string, std::string>& marks, int step) {
    scores.request.recipe.leads.source = 3;
    for (VideoInfo* info : {&scores.result.source_info, &scores.result.distorted_info}) {
        info->fps = 2.0;
        info->nb_frames = 8;
    }
    const auto stored = std::exchange(scores.result.metric_results, {});
    for (const auto& [key, mark] : marks) {
        FrameMetricResult metric = *stored.frame(key);
        metric.frame.clear();
        metric.values.clear();
        for (int frame = (3 + step - 1) / step * step; frame < 8; frame += step) {
            metric.frame.push_back(frame);
            metric.values.push_back(static_cast<float>(frame));
        }
        metric.time.assign(metric.frame.size(), 0.0);
        metric.exact.clear();
        metric.provenance.parameters["range_frames"] = mark;
        scores.result.metric_results.add(metric);
    }
    if (const SequenceMetricResult* saved = stored.sequence("cvvdp")) {
        scores.result.metric_results.add(with_lead(*saved));
    }
}

// A run's save of `scores` for `specs`, and the files it wrote.
WrittenScores files_of_a_run(const test::SavedScores& scores, const std::vector<MetricRequestSpec>& specs) {
    WrittenScores written;
    store_result(scores.cache, scores.folder / "s.mp4", scores.folder / "t.mp4", scores.request.recipe, scores.result,
                 "t", specs, &written);
    return written;
}

// Compare withdrawing a single file directly with withdrawing a queued save and retrying it.
void check_withdrawal(bool queued) {
    SCOPED_TRACE(queued ? "run save queue" : "written files");
    test::SavedScores scores({"psnr", "ssimulacra2"});
    scores.save("t.mp4");
    const auto original = *scores.result.metric_results.frame("ssimulacra2");
    auto withdrawn = only_metric(original);
    if (!queued) {
        const Strings both{"psnr", "ssimulacra2"};
        const auto kept = [&scores] { return scores.load("t.mp4")->first.metric_results.keys(); };
        EXPECT_TRUE(withdraw_scores(withdrawn, {}).empty());  // another run's files
        EXPECT_EQ(kept(), both);

        const WrittenScores written = files_of_a_run(scores, scores.request.metrics);
        ASSERT_EQ(written.size(), 2u);
        FrameMetricResult others = original;
        others.values.front() -= 1.0f;
        auto not_saved = only_metric(others);
        EXPECT_TRUE(withdraw_scores(not_saved, written).empty());
        EXPECT_EQ(kept(), both);
        EXPECT_TRUE(withdraw_scores(withdrawn, written).empty());
        EXPECT_EQ(kept(), Strings{"psnr"});

        const auto saved = std::find_if(written.begin(), written.end(),
                                        [](const auto& file) { return file.second == "psnr"; });
        ASSERT_NE(saved, written.end());
        const auto& unreadable = saved->first;
        std::ofstream(unreadable, std::ios::binary) << "not a score file";
        auto psnr = only_metric(*scores.result.metric_results.frame("psnr"));
        EXPECT_EQ(withdraw_scores(psnr, written), (WrittenScores{{unreadable, "psnr"}}));
        EXPECT_TRUE(fs::exists(unreadable));
        return;
    }

    // Replay scheduler order, including a failed first notification.
    scores.result.source = scores.folder / "s.mp4";
    scores.result.distorted = scores.folder / "t.mp4";
    const SaveTarget target{scores.cache, scores.result.distorted, scores.request.recipe, "t", scores.request.metrics};
    WriteQueue queue;
    int saved = 0;
    RunEventSink sink = [&](RunEvent event) {
        EXPECT_TRUE(std::holds_alternative<run_events::ScoresSaved>(event));
        if (++saved == 1) throw 1;
    };
    RunSaves run(queue, sink);
    run.save(0, target, std::make_shared<ComparisonResult>(scores.result));
    run.take_back(0, withdrawn);
    run.end();
    auto cancelled = scores.load("t.mp4");
    ASSERT_TRUE(cancelled);
    EXPECT_EQ(cancelled->first.metric_results.keys(), Strings{"psnr"});
    run.save(0, target, std::make_shared<ComparisonResult>(scores.result));
    run.take_back(0, withdrawn);
    auto replacement = original;
    replacement.values.front() -= 1.0f;
    scores.result.metric_results = only_metric(replacement);
    run.save(0, target, std::make_shared<ComparisonResult>(scores.result));
    run.end();
    ASSERT_EQ(saved, 3);
    auto retried = scores.load("t.mp4");
    ASSERT_TRUE(retried);
    const auto* final = retried->first.metric_results.frame("ssimulacra2");
    ASSERT_NE(final, nullptr);
    EXPECT_EQ(final->values, replacement.values);
    EXPECT_TRUE(retried->first.metric_results.has("psnr"));
}

TEST(MetricCache, WithdrawalPreservesUnrelatedAndRetriedScores) {
    check_withdrawal(false);
    check_withdrawal(true);
}

// Y aliases an earlier plain score, even if this run also saved the plain key.
TEST(MetricCache, AYuvMetricsWithdrawnYLeavesThePlainMetricSavedBefore) {
    for (const auto& [plain, luma] : {std::pair<std::string, std::string>("vmaf", "vmaf_yuv_y"),
                                      std::pair<std::string, std::string>("ms_ssim", "ms_ssim_yuv_y")}) {
        SCOPED_TRACE(luma);
        test::SavedScores scores({"psnr"});
        FrameMetricResult own = *scores.result.metric_results.frame("psnr");
        MetricRequestSpec plain_spec = *scores.request.metric("psnr");
        own.key = plain_spec.key = plain;
        FrameMetricResult copy = own;
        copy.key = luma;
        MetricRequestSpec luma_spec = plain_spec;
        luma_spec.key = luma;
        scores.result.metric_results = only_metric(own);
        scores.request.metrics = {plain_spec};
        scores.save("t.mp4");  // the run before
        const auto file = files_of_a_run(scores, {plain_spec}).begin()->first;
        scores.result.metric_results.add(copy);
        auto withdrawn = only_metric(copy);
        for (const std::vector<MetricRequestSpec>& asked : {std::vector{luma_spec}, {plain_spec, luma_spec}}) {
            const WrittenScores written = files_of_a_run(scores, asked);
            EXPECT_EQ(written.size(), asked.size() - 1);
            EXPECT_TRUE(withdraw_scores(withdrawn, written).empty());
            EXPECT_TRUE(fs::exists(file));
        }
    }
}

void check_lead(int step) {
    SCOPED_TRACE(step);
    if (step == 2) {
        test::SavedScores scores({"psnr", "ssimulacra2"});
        make_run_with_lead(scores, {{"psnr", "[4,null]"}, {"ssimulacra2", "[3,null]"}}, 2);
        scores.request.recipe.leads.test = 2;
        for (MetricRequestSpec& spec : scores.request.metrics) {
            spec.coverage = FrameCoverage{"sampled", 2};
        }
        scores.save("t.mp4");
        const auto loaded = scores.load("t.mp4");
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->first.metric_results.keys(), (Strings{"psnr"}));
        return;
    }
    test::SavedScores scores({"psnr", "vmaf", "ssimulacra2", "cvvdp"});
    make_run_with_lead(scores, {{"psnr", "[3,null]"}, {"vmaf", "[4,null]"}, {"ssimulacra2", "[3,8]"}}, 1);
    scores.save("t.mp4");
    const auto expect_found = [&scores](long long start, long long end, const std::vector<int>& frames,
                                        const std::string& mark) {
        scores.request.recipe.range_start = start;
        scores.request.recipe.range_end = end;
        scores.request.recipe.range_unit = end > 0 ? RangeUnit::frames : RangeUnit::seconds;
        const auto loaded = scores.load("t.mp4");
        ASSERT_TRUE(loaded);
        const MetricResultSet& found = loaded->first.metric_results;
        ASSERT_TRUE(found.has("psnr") && found.has("cvvdp"));
        EXPECT_EQ(found.keys().size(), 2U) << mark;
        EXPECT_EQ(found.frame("psnr")->frame, frames);
        ASSERT_EQ(found.frame("psnr")->values.size(), frames.size());
        EXPECT_EQ(found.frame("psnr")->values.front(), static_cast<float>(frames.front()));
        EXPECT_EQ(found.frame("psnr")->provenance.parameters.at("range_frames"), mark);
    };
    expect_found(0, 0, {3, 4, 5, 6, 7}, "[3,null]");
    expect_found(6, 8, {6, 7}, "[6,8]");
    expect_found(2, 6, {3, 4, 5}, "[3,6]");  // from before the lead
}

TEST(MetricCache, LeadsRespectTheFirstSampleAndRangeBounds) {
    check_lead(1);
    check_lead(2);
}

void TwoSeconds::whole_run() {
    SCOPED_TRACE("whole run cut to range");
    const auto& whole = made;
    auto cvvdp = *whole.metric_results.sequence("cvvdp");
    ComparisonResult reaching = whole;
    cvvdp.provenance.parameters["cvvdp_frames_reached"] = "4";
    reaching.metric_results.add(cvvdp);
    save("old", request.recipe, whole);
    save("new", request.recipe, reaching);

    const auto later = load("new", ranged(1, 2));
    ASSERT_TRUE(later);
    const MetricResultSet& cut = later->first.metric_results;
    ASSERT_NE(cut.frame("vmaf"), nullptr);
    EXPECT_EQ(cut.frame("vmaf")->frame, (std::vector<int>{2, 3}));
    EXPECT_EQ(cut.frame("vmaf")->values,
              (std::vector<float>(whole.metric_results.frame("vmaf")->values.begin() + 2,
                                  whole.metric_results.frame("vmaf")->values.end())));
    ASSERT_NE(cut.frame("psnr"), nullptr);
    EXPECT_EQ(cut.frame("psnr")->frame, (std::vector<int>{2, 3}));
    EXPECT_EQ(cut.frame("vmaf")->provenance.parameters.at("range_frames"), "[2,4]");
    ASSERT_NE(cut.sequence("cvvdp"), nullptr);
    EXPECT_EQ(cut.sequence("cvvdp")->frame, (std::vector<int>{2}));
    EXPECT_EQ(cut.sequence("cvvdp")->score, pool_cvvdp_windows({{2, 2, cvvdp.values[1]}}));
    EXPECT_EQ(cut.sequence("cvvdp")->provenance.parameters.at("range_frames"), "[2,4]");
    EXPECT_FALSE(cut.sequence("cvvdp")->provenance.parameters.contains("cvvdp_frames_reached"));
    EXPECT_EQ(later->first.compared_frame_count, 2);
    // A range of milliseconds too: [0.9 s, 2 s) is frames 2 and 3.
    ComparisonRecipe milliseconds = ranged(900, 2000);
    milliseconds.range_unit = RangeUnit::milliseconds;
    const auto in_milliseconds = load("new", milliseconds);
    ASSERT_TRUE(in_milliseconds && in_milliseconds->first.metric_results.frame("vmaf"));
    EXPECT_EQ(in_milliseconds->first.metric_results.frame("vmaf")->frame, (std::vector<int>{2, 3}));

    // RB74: the test video is the reference's frames 3 to 7 of 8. The range's frames 6 and 7 are its last second,
    // not the one at the test video's own length; one from before the lead is from the lead.
    ComparisonResult tail = whole;
    tail.source_info.nb_frames = 8;
    tail.distorted_info.nb_frames = 5;
    tail.leads.source = 3;
    tail.metric_results = MetricResultSet();
    tail.metric_results.add(with_lead(cvvdp));
    const auto of_tail = [&](long long start, long long end) {
        ComparisonRecipe recipe = ranged(start, end);
        recipe.range_unit = end > 0 ? RangeUnit::frames : RangeUnit::seconds;
        recipe.leads.source = 3;
        return recipe;
    };
    save("tail", of_tail(0, 0), tail);
    const auto last_second = load("tail", of_tail(6, 8));
    ASSERT_TRUE(last_second && last_second->first.metric_results.sequence("cvvdp"));
    const SequenceMetricResult& last_cut = *last_second->first.metric_results.sequence("cvvdp");
    EXPECT_EQ(last_cut.frame, (std::vector<int>{6}));
    EXPECT_EQ(last_cut.score, pool_cvvdp_windows({{6, 2, 9.0F}}));
    EXPECT_EQ(last_cut.provenance.parameters.at("range_frames"), "[6,8]");
    const auto from_the_lead = load("tail", of_tail(2, 6));
    ASSERT_TRUE(from_the_lead && from_the_lead->first.metric_results.sequence("cvvdp"));
    const SequenceMetricResult& lead_cut = *from_the_lead->first.metric_results.sequence("cvvdp");
    EXPECT_EQ(lead_cut.frame, (std::vector<int>{3, 4}));
    EXPECT_EQ(lead_cut.provenance.parameters.at("range_frames"), "[3,6]");

    // Legacy scores do not say how long the final second was.
    const auto old = load("old", ranged(1, 2));
    ASSERT_TRUE(old);
    EXPECT_TRUE(old->first.metric_results.has("vmaf"));
    EXPECT_FALSE(old->first.metric_results.has("cvvdp"));
    const auto old_tail = load("old", ranged(1, 0));
    EXPECT_FALSE(old_tail && old_tail->first.metric_results.has("cvvdp"));
    const auto to_the_end = load("new", ranged(1, 0));
    ASSERT_TRUE(to_the_end && to_the_end->first.metric_results.frame("psnr"));
    EXPECT_EQ(to_the_end->first.metric_results.frame("psnr")->frame, (std::vector<int>{2, 3}));
    // The first second ends where the second begins.
    const auto first = load("old", ranged(0, 1));
    ASSERT_TRUE(first && first->first.metric_results.frame("vmaf") && first->first.metric_results.sequence("cvvdp"));
    EXPECT_EQ(first->first.metric_results.frame("vmaf")->frame, (std::vector<int>{0, 1}));
    EXPECT_EQ(first->first.metric_results.sequence("cvvdp")->score, pool_cvvdp_windows({{0, 2, cvvdp.values[0]}}));

    const auto again = load("new", ranged(1, 2), {"vmaf"});
    ASSERT_TRUE(again);
    EXPECT_FALSE(again->first.metric_results.has("vmaf"));
    EXPECT_TRUE(again->first.metric_results.has("psnr"));

    // Different bars prevent reuse of every other score.
    auto own = whole;
    own.source_crop = CropBox{100, 100, 2, 2};
    own.metric_results = only_metric(*cut.frame("psnr"));
    save("new", ranged(1, 2), own);
    const auto own_range = load("new", ranged(1, 2));
    ASSERT_TRUE(own_range);
    EXPECT_EQ(own_range->first.metric_results.keys(), Strings{"psnr"});

    // A sampled whole run answers only the whole comparison.
    for (auto& spec : request.metrics) {
        if (spec.coverage) spec.coverage = FrameCoverage{"sampled", 2};
    }
    auto sampled = whole;
    auto psnr = *whole.metric_results.frame("psnr");
    psnr.frame = {0, 2};
    psnr.time = {0.0, 1.0};
    psnr.values.resize(2);
    sampled.metric_results = only_metric(psnr);
    save("sampled", request.recipe, sampled);
    ASSERT_TRUE(load("sampled", request.recipe));
    EXPECT_FALSE(load("sampled", ranged(1, 2)));
}

TEST(MetricCache, RangesUseOnlyCompleteScoresAndRepoolCvvdp) {
    TwoSeconds{}.duration_limit();
    TwoSeconds{}.whole_run();
}

std::vector<MetricRequestSpec> another_display() {
    const auto& stored = legacy_fixture().at("stored");
    auto display = test::cvvdp_from(stored);
    display.resize_to_display = !display.resize_to_display;
    return analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {}, display, {}, {}).metrics;
}

class SourceOnlyReuse : public ::testing::Test, protected StoredPair {
protected:
    SourceOnlyReuse() {
        source_only.crop_mode = CropMode::source_only;
        lanczos.scale_algorithm = "lanczos";
        bilinear.scale_algorithm = "bilinear";
        const auto [width, height] = made.distorted_info.frame_size();
        whole_test.distorted_crop = CropBox{width, height, 0, 0};
    }

    ComparisonResult only(const FrameMetricResult& score) const {
        auto result = made;
        result.metric_results = only_metric(score);
        return result;
    }

    // An existing score with different bars blocks reuse. With matching bars it wins over the shared score.
    void check_bars(const std::string& cache, const ComparisonRecipe& recipe, bool same_size) const {
        SCOPED_TRACE(cache);
        auto psnr = *made.metric_results.frame("psnr");
        psnr.values.front() = 1.0F;
        auto own = only(psnr);
        if (same_size) own.distorted_crop = made.source_crop;
        else own.source_crop = CropBox{1920, 804, 0, 138};
        save(cache, recipe, own);
        EXPECT_EQ(metric_count(load(cache, recipe)), 1U);
        if (same_size) {
            own.source_crop.reset();
            own.distorted_crop.reset();
        } else {
            own.source_crop = made.source_crop;
        }
        save(cache, recipe, own);
        const auto both = load(cache, recipe);
        ASSERT_EQ(metric_count(both), request.metrics.size());
        ASSERT_NE(both->first.metric_results.frame("psnr"), nullptr);
        EXPECT_EQ(both->first.metric_results.frame("psnr")->values.front(), 1.0F);
    }

    ComparisonRecipe automatic = request.recipe;
    ComparisonRecipe source_only = automatic;
    ComparisonRecipe lanczos = automatic;
    ComparisonRecipe bilinear = automatic;
    ComparisonResult whole_test = made;
};

TEST_F(SourceOnlyReuse, AutosScoresAnswerWhereAutoKeptTheTestVideosWholeFrame) {
    ASSERT_EQ(automatic.crop_mode, CropMode::automatic);
    save("whole", automatic, whole_test);
    const auto loaded = load("whole", source_only);
    ASSERT_EQ(metric_count(loaded), request.metrics.size());
    EXPECT_FALSE(loaded->first.distorted_crop.has_value());
    EXPECT_EQ(loaded->first.source_crop, made.source_crop);
    const auto again = load("whole", source_only, {"vmaf"});
    ASSERT_EQ(metric_count(again), request.metrics.size() - 1);
    EXPECT_FALSE(again->first.metric_results.has("vmaf"));
    check_bars("whole", source_only, false);

    ComparisonResult cropped_test = made;
    cropped_test.distorted_crop = CropBox{whole_test.distorted_crop->w, whole_test.distorted_crop->h - 100, 0, 50};
    save("cropped", automatic, cropped_test);
    EXPECT_FALSE(load("cropped", source_only));

    save("other way", source_only, whole_test);
    EXPECT_FALSE(load("other way", automatic));

    ComparisonResult resolution_test = made;
    resolution_test.distorted_crop = made.source_crop;
    ComparisonRecipe automatic_test = automatic;
    automatic_test.resample_test = ResampleTarget{1280, "720p"};
    ComparisonRecipe source_only_test = source_only;
    source_only_test.resample_test = automatic_test.resample_test;
    save("resolution", automatic_test, resolution_test);
    const auto tested = load("resolution", source_only_test);
    ASSERT_EQ(metric_count(tested), request.metrics.size());
    EXPECT_EQ(tested->first.distorted_crop, made.source_crop);
}

TEST_F(SourceOnlyReuse, AnotherScalersScoresAnswerWhereNothingWasScaled) {
    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    save("same", automatic, same_size);
    const auto loaded = load("same", lanczos);
    ASSERT_EQ(metric_count(loaded), request.metrics.size());
    EXPECT_EQ(loaded->first.scale_algorithm, "lanczos");
    EXPECT_FALSE(loaded->first.source_crop.has_value());
    ComparisonRecipe upscaled = automatic;
    upscaled.scale_direction = ScaleDirection::distorted_to_source;
    const auto up = load("same", upscaled);
    ASSERT_EQ(metric_count(up), request.metrics.size());
    EXPECT_EQ(up->first.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(metric_count(load("same", lanczos, {"vmaf"})), request.metrics.size() - 1);
    check_bars("same", lanczos, true);

    save("scaled", automatic, made);  // the source cropped to 1920x800, the test video 1920x1080
    EXPECT_FALSE(load("scaled", lanczos));
}

TEST_F(SourceOnlyReuse, DifferentScalersRespectOldAndNewFolderNames) {
    const auto directory = save("scaled", lanczos, made);
    for (const auto& other : {automatic, bilinear}) {
        SCOPED_TRACE(other.scale_algorithm);
        EXPECT_FALSE(load("scaled", other));
        EXPECT_EQ(clear_metrics(folder / "scaled", source, distorted, other, request.metrics), 0);
    }
    EXPECT_EQ(recipe_directory(folder / "scaled", source, distorted, lanczos), directory);
    EXPECT_EQ(metric_count(load("scaled", lanczos)), request.metrics.size());

    // Before 2026-10-03 even bicubic was named explicitly.
    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    const auto save_older = [this](const std::string& cache, const ComparisonResult& result) {
        const auto now = save(cache, automatic, result);
        json identity = automatic.identity();
        identity["scale_algorithm"] = "bicubic";
        const auto old = comparison_hash(file_identity(source), file_identity(distorted), identity);
        fs::rename(now, now.parent_path() / old);
    };
    save_older("old scaled", made);
    EXPECT_FALSE(load("old scaled", lanczos));
    EXPECT_EQ(metric_count(load("old scaled", automatic)), request.metrics.size());
    save_older("same", same_size);
    EXPECT_EQ(metric_count(load("same", lanczos)), request.metrics.size());
    EXPECT_EQ(metric_count(load("same", automatic)), request.metrics.size());
}

// v2.4–v3.1.1 could rename another scaler's folder. The original recipe survives in context.json.
class ScoresUnderAnotherScaler : public SourceOnlyReuse {
protected:
    fs::path named(const std::string& cache, const ComparisonRecipe& recipe) const {
        return folder / cache / "v2" / recipe_hash(source, distorted, recipe);
    }
    // Lays `result`, saved as `recipe`'s, under the name of `under`'s comparison in `cache`, as those versions
    // left it: saved elsewhere first, as a save of this version puts such folders right.
    void lay(const std::string& cache, const ComparisonRecipe& recipe, const ComparisonResult& result,
             const ComparisonRecipe& under) const {
        const auto saved = save("elsewhere-" + cache, recipe, result);
        fs::create_directories(folder / cache / "v2");
        fs::rename(saved, named(cache, under));
    }
    // `whole_test` with only PSNR, its first value `first`.
    ComparisonResult psnr_of(float first) const {
        FrameMetricResult psnr = *made.metric_results.frame("psnr");
        psnr.values.front() = first;
        ComparisonResult result = only(psnr);
        result.distorted_crop = whole_test.distorted_crop;
        return result;
    }
    static float first_psnr(const std::optional<CachedComparison>& loaded) {
        const auto* score = loaded ? loaded->first.metric_results.frame("psnr") : nullptr;
        return score && !score->values.empty() ? score->values.front() : 0.0F;
    }

    // Every score file under `cache`, those set aside too.
    std::size_t scores_on_disk(const std::string& cache) const {
        std::size_t scores = 0;
        for (const auto& entry : fs::recursive_directory_iterator(folder / cache)) {
            scores += entry.path().extension() == ".npz" ? 1U : 0U;
        }
        return scores;
    }
    void check_psnr(const ComparisonRecipe& asked, float first, std::size_t count) const {
        SCOPED_TRACE(asked.scale_algorithm);
        const auto scores = load("cache", asked);
        EXPECT_EQ(first_psnr(scores), first);
        EXPECT_EQ(metric_count(scores), count);
    }
};

TEST_F(ScoresUnderAnotherScaler, AnswerForTheirOwnAloneAndGoBackAtASave) {
    lay("cache", lanczos, whole_test, automatic);
    ComparisonRecipe range = automatic;
    range.range_end = 2;
    for (const ComparisonRecipe& asked : {automatic, range, source_only}) {
        EXPECT_FALSE(load("cache", asked));
    }
    const auto metrics = another_display();
    const auto displays = [&](const ComparisonRecipe& asked) {
        return lookup_with_displays(folder / "cache", source, distorted, {asked, metrics, {}})->scores.size();
    };
    EXPECT_EQ(displays(automatic), 0U);
    EXPECT_EQ(displays(lanczos), 1U);
    EXPECT_EQ(metric_count(load("cache", lanczos)), request.metrics.size());

    StreamReads reads;
    int delivered = 0;
    const auto cancelled = lookup_with_displays(
        folder / "cache", source, distorted, {lanczos, request.metrics, request.metric_backends},
        {}, {}, &reads, [&](CachedComparison&&) {
            ++delivered;
            reads.cancel.cancel();
        });
    EXPECT_EQ(delivered, 1);
    EXPECT_FALSE(cancelled);  // A primary answer can retire the lookup before the display list is read.

    // lanczos scored again, before any save with bicubic: under its own name.
    EXPECT_EQ(save("cache", lanczos, psnr_of(1.0F)), named("cache", lanczos));
    EXPECT_FALSE(fs::exists(named("cache", automatic)));
    EXPECT_FALSE(load("cache", automatic));
    EXPECT_EQ(save("cache", automatic, psnr_of(2.0F)), named("cache", automatic));
    check_psnr(automatic, 2.0F, 1U);
    check_psnr(lanczos, 1.0F, request.metrics.size());
}

TEST_F(ScoresUnderAnotherScaler, ClearRestoresTheOtherScalerAndSetsAsideConflictingFolders) {
    for (const auto& cache : {"other bars", "damaged"}) {
        SCOPED_TRACE(cache);
        lay(cache, lanczos, psnr_of(1.0F), automatic);
        lay(cache, lanczos, made, lanczos);
        if (std::string_view(cache) == "damaged") touch(named(cache, lanczos) / "context.json", "{");
        EXPECT_EQ(clear_metrics(folder / cache, source, distorted, automatic, request.metrics), 0);
        EXPECT_FALSE(fs::exists(named(cache, automatic)));
        const auto restored = load(cache, lanczos);
        EXPECT_EQ(first_psnr(restored), 1.0F);
        EXPECT_EQ(metric_count(restored), 1U);
        EXPECT_EQ(scores_on_disk(cache), 1U + request.metrics.size());
        EXPECT_EQ(list_saved_comparisons(folder / cache).size(), 1U);
    }
}

// Each lookup follows its own recipe through two successive folder renames.
TEST_F(ScoresUnderAnotherScaler, OfThreeAlgorithmsAreEachFoundAndGivenBack) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", bilinear, psnr_of(3.0F), lanczos);
    const auto expect_each_its_own = [this] {
        EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);
        EXPECT_EQ(first_psnr(load("cache", bilinear)), 3.0F);
    };
    EXPECT_FALSE(load("cache", automatic));
    expect_each_its_own();
    save("cache", automatic, psnr_of(2.0F));
    EXPECT_EQ(first_psnr(load("cache", automatic)), 2.0F);
    expect_each_its_own();
    EXPECT_EQ(scores_on_disk("cache"), 3U);
    EXPECT_EQ(list_saved_comparisons(folder / "cache").size(), 3U);
}

// A misplaced folder can contain scores from two scalers. Prefer the original.
TEST_F(ScoresUnderAnotherScaler, ComeBeforeAFolderWithTwoAlgorithmsScores) {
    auto two = psnr_of(3.0F);
    two.metric_results.add(*made.metric_results.frame("ssimulacra2"));
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, two, lanczos);
    check_psnr(lanczos, 1.0F, 1U);
    save("cache", automatic, psnr_of(2.0F));
    check_psnr(lanczos, 1.0F, 1U);
    EXPECT_EQ(scores_on_disk("cache"), 4U);
    EXPECT_EQ(list_saved_comparisons(folder / "cache").size(), 2U);
}

// A file blocking .replaced prevents restoration of the old folder.
TEST_F(ScoresUnderAnotherScaler, AreUsedWhereTheyAreWhenAFolderInTheirWayStays) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, psnr_of(3.0F), lanczos);
    touch(folder / "cache" / "v2" / ".replaced", "");
    ComparisonResult another = only(*made.metric_results.frame("ssimulacra2"));
    another.distorted_crop = whole_test.distorted_crop;
    EXPECT_EQ(save("cache", lanczos, another), named("cache", automatic));
    check_psnr(lanczos, 1.0F, 2U);
    EXPECT_THROW(save("cache", automatic, psnr_of(2.0F)), std::runtime_error);
    EXPECT_EQ(scores_on_disk("cache"), 3U);
}

// An unreadable context may hide the requested scaler. Neither save nor clear can assume ownership.
TEST_F(ScoresUnderAnotherScaler, AreLeftAloneWhileTheirContextCannotBeRead) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    const auto context = named("cache", automatic) / "context.json";
    fs::rename(context, folder / "kept.json");
    fs::create_directory(context);
    for (const ComparisonRecipe& asked : {automatic, lanczos}) {
        EXPECT_THROW(save("cache", asked, psnr_of(2.0F)), std::runtime_error);
        EXPECT_THROW(clear_metrics(folder / "cache", source, distorted, asked, request.metrics), std::runtime_error);
    }
    fs::remove(context);
    fs::rename(folder / "kept.json", context);
    EXPECT_EQ(scores_on_disk("cache"), 1U);
    EXPECT_FALSE(load("cache", automatic));
    EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);

    fs::create_directories(named("other", lanczos) / "context.json");
    EXPECT_EQ(save("other", automatic, psnr_of(2.0F)), named("other", automatic));
}

// A save leaves them too; and where nothing was scaled they answer for both.
TEST_F(ScoresUnderAnotherScaler, AreKeptByASaveAndAnswerForBothWhereNothingWasScaled) {
    lay("cache", lanczos, whole_test, automatic);
    save("cache", automatic, psnr_of(2.0F));
    EXPECT_EQ(metric_count(load("cache", automatic)), 1U);
    EXPECT_EQ(metric_count(load("cache", lanczos)), request.metrics.size());

    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    lay("same", lanczos, same_size, automatic);
    EXPECT_EQ(metric_count(load("same", automatic)), request.metrics.size());
}

// Rank across both folders and list other CVVDP displays unless recalculation was requested.
TEST_F(SourceOnlyReuse, AutosScoresRankAndListAsOneFolders) {
    save("whole", automatic, whole_test);
    FrameMetricResult cpu_score = *made.metric_results.frame("ssimulacra2");
    cpu_score.provenance = MetricProvenance{"ssimulacra2", "libjxl 0.11", "cpu",
                                            score_identity::libjxl_cpu("ssimulacra2"), cpu_score.provenance.parameters};
    cpu_score.provenance.parameters["color_tags"] = json(score_identity::cpu_colour_tags).dump();
    save("whole", source_only, only(cpu_score));
    const auto ranked = [&](const std::set<std::string>& asked_again) {
        const auto loaded = load("whole", source_only, asked_again);
        const FrameMetricResult* score = loaded ? loaded->first.metric_results.frame("ssimulacra2") : nullptr;
        return score ? score->provenance.compute_backend : std::string();
    };
    EXPECT_EQ(ranked({}), "gpu");
    EXPECT_EQ(ranked({"ssimulacra2"}), "cpu");
    const auto metrics = another_display();
    const auto others = [&](const std::set<std::string>& asked_again) {
        const auto listed = lookup_with_displays(folder / "whole", source, distorted,
                                                 {source_only, metrics, {}}, {}, asked_again);
        return listed ? listed->scores.size() : 0U;
    };
    EXPECT_EQ(others({}), 1U);
    EXPECT_EQ(others({"cvvdp"}), 0U);

    save("unreadable", automatic, whole_test);
    FrameMetricResult changed = *made.metric_results.frame("psnr");
    changed.values.front() = 1.0F;
    touch(save("unreadable", source_only, only(changed)) / "context.json", "[]");
    const auto from_auto = load("unreadable", source_only);
    ASSERT_EQ(metric_count(from_auto), request.metrics.size());
    EXPECT_NE(from_auto->first.metric_results.frame("psnr")->values.front(), 1.0F);
}

// Compare filenames and metadata byte for byte, except the build stamp and black-bar rule added later.
TEST(MetricCache, StoresAResultAsThePythonApp) {
    const auto version_of = [](const MetricResultSet& set, const std::string& key) -> std::optional<std::string> {
        if (const FrameMetricResult* frame = set.frame(key)) {
            return frame->provenance.implementation_version;
        }
        if (const SequenceMetricResult* sequence = set.sequence(key)) {
            return sequence->provenance.implementation_version;
        }
        return std::nullopt;
    };
    const auto check = [&](const char* name) {
        SCOPED_TRACE(name);
        const StoredPair pair(name);
        const auto& stored = pair.stored;
        const auto& result = pair.made;
        const auto directory = pair.save("cache", pair.request.recipe, result, stored.at("label"));
        // As in metric_cache.json but for the build that saved it and the black-bar rule, which it does not say
        json context = test::read_json(directory / "context.json");
        EXPECT_EQ(context.value("saved_by", ""), build_stamp());
        EXPECT_EQ(context.value("black_bars_rule", 0), black_bars_rule_version);
        context.erase("saved_by");
        context.erase("black_bars_rule");
        EXPECT_EQ(python_json_compact(context), stored.at("context").get<std::string>());
        std::map<std::string, std::string> files;
        for (const auto& file : npz_files(directory)) {
            const auto arrays = read_npz(file);
            ASSERT_TRUE(arrays) << file;
            files[platform::path_text(file.filename())] = npy_text_value(arrays->at("metadata")).value_or("");
        }
        EXPECT_EQ(json(files), stored.at("files"));
        const auto loaded = pair.load("cache", pair.request.recipe);
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(loaded->first.resample_target, result.resample_target);
        for (const std::string& key : result.metric_results.keys()) {
            EXPECT_EQ(version_of(loaded->first.metric_results, key), version_of(result.metric_results, key)) << key;
        }
    };
    check("stored");
    check("stored_resolution_test");
}

// Content identifies a touched reference even after its timestamp changes.
TEST(MetricCache, AComparisonsReferenceIsFoundWhereItWasSavedFrom) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    std::map<std::string, fs::path> saved;
    for (const std::string name : {"here", "gone", "touched", "replaced"}) {
        saved[name] = scores.save("t.mp4", name + ".mp4", name);
        if (name == "here") {
            change_time(folder / "t.mp4", std::chrono::hours(1));  // written again since
        }
    }
    fs::remove(folder / "gone.mp4");
    touch(folder / "replaced.mp4", "another file, of another size");
    change_time(folder / "touched.mp4", std::chrono::hours(-1));
    EXPECT_TRUE(reference_where_saved(saved["here"]));
    EXPECT_TRUE(reference_where_saved(saved["touched"]));
    EXPECT_FALSE(reference_where_saved(saved["gone"]));
    EXPECT_FALSE(reference_where_saved(saved["replaced"]));
    // The file at a path is the one saved for (#134): not where another is
    // there now, t.mp4 written again since "here" was saved, say.
    EXPECT_TRUE(saved_file_at(saved["here"], true, folder / "here.mp4"));
    EXPECT_FALSE(saved_file_at(saved["here"], false, folder / "t.mp4"));
    EXPECT_TRUE(saved_file_at(saved["replaced"], false, folder / "t.mp4"));
    EXPECT_FALSE(saved_file_at(saved["gone"], true, folder / "gone.mp4"));
    EXPECT_FALSE(saved_file_at(saved["replaced"], true, folder / "replaced.mp4"));
    for (const SavedComparison& listed : list_saved_comparisons(cache)) {
        EXPECT_EQ(listed.reference_found, listed.label == "here" || listed.label == "touched") << listed.label;
    }

    // Settings' Delete of every saved result: all four, and a folder that is
    // no comparison (half-written, or left by a delete cut short), with no
    // scores anyone can list or delete.
    const auto stray = cache / "v2" / "no comparison";
    fs::create_directories(stray);
    touch(stray / "psnr_1.npz", "scores of no comparison");
    touch(cache / "v2" / ".deleted", "no folder to move them to, until it is gone");
    const ClearedResults cleared = clear_saved_results(cache);
    EXPECT_EQ(cleared.removed, 4);
    EXPECT_TRUE(cleared.failed.empty());
    EXPECT_FALSE(fs::exists(stray));
    EXPECT_TRUE(list_saved_comparisons(cache).empty());
}

// Settings includes missing and unreadable comparisons in its date-based cleanup.
TEST(MetricCache, ComparisonsSavedInARangeAreDeletedThoseWithoutTheirReferenceToo) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    std::map<std::string, fs::path> saved;
    for (const std::string name : {"old", "old_gone", "old_unreadable", "new"}) {
        saved[name] = scores.save("t.mp4", name + ".mp4", name);
    }
    fs::remove(folder / "old_gone.mp4");
    touch(saved["old_unreadable"] / "context.json", "{");
    for (const char* name : {"old", "old_gone", "old_unreadable"}) {  // saved 40 days ago
        change_score_times(saved[name], std::chrono::days(-40));
    }
    // The count Settings shows has each comparison's time and size.
    const auto summary = cache_summary(cache);
    ASSERT_EQ(summary.saved.size(), 4U);
    EXPECT_EQ(summary.saved.front().folder, saved["new"]);  // newest first
    EXPECT_LT(summary.saved.back().saved, std::chrono::system_clock::now() - std::chrono::days(39));
    EXPECT_GT(summary.saved.back().bytes, 0U);
    // From 50 days ago to 30, as Settings lists and asks: the three old ones,
    // whatever their reference or context; the unreadable one can't be
    // scored again.
    const auto now = std::chrono::system_clock::now();
    const std::vector<SavedComparison> listed =
        list_saved_comparisons(cache, {}, ReferenceCheck::now, UnreadableSaves::listed);
    ASSERT_EQ(listed.size(), 4U);
    EXPECT_EQ(list_saved_comparisons(cache).size(), 3U);  // the Saved Results tab leaves it out
    std::vector<SavedComparison> chosen;
    for (const SavedComparison& comparison : listed) {
        if (comparison.saved >= now - std::chrono::days(50) && comparison.saved < now - std::chrono::days(30)) {
            chosen.push_back(comparison);
        }
    }
    ASSERT_EQ(chosen.size(), 3U);
    EXPECT_EQ(std::count_if(chosen.begin(), chosen.end(),
                            [](const SavedComparison& comparison) { return !comparison.reference_found; }),
              2);
    EXPECT_EQ(delete_saved_comparisons(cache, chosen), std::vector<bool>(3, true));
    EXPECT_FALSE(fs::exists(saved["old"]));
    EXPECT_FALSE(fs::exists(saved["old_gone"]));
    EXPECT_FALSE(fs::exists(saved["old_unreadable"]));
    EXPECT_TRUE(fs::exists(saved["new"] / "context.json"));
}

// A later identity lookup must leave the original save date intact.
TEST(MetricCache, AComparisonsIdentityRecordDoesNotDateIt) {
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const auto newer = scores.save("t.mp4");
    const auto older = scores.save("u.mp4");
    change_score_times(newer, std::chrono::minutes(1));
    ASSERT_TRUE(fs::exists(older / "identity.json"));
    change_time(older / "identity.json", std::chrono::hours(1));
    saved_index::changed(older);

    const auto list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 2U);
    EXPECT_EQ(list[0].folder, newer);
    EXPECT_LT(list[1].saved, list[0].saved);
    const auto summary = cache_summary(cache);
    ASSERT_EQ(summary.saved.size(), 2U);
    EXPECT_EQ(summary.saved.front().folder, newer);
}

// Exercise both frame and sequence scores, including unreadable candidates and failed deletes.
TEST(MetricCache, SavedComparisonsAreListedReadAndDeleted) {
    const test::SavedScores scores({"vmaf", "cvvdp"});  // one scored by frame, one by second
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto& result = scores.result;
    const auto first = scores.save("t.mp4", "s.mp4", "t");
    const auto second = scores.save("u.mp4", "s.mp4", "u");
    // The first comparison newest: its files a minute later.
    change_score_times(first, std::chrono::minutes(1));

    std::vector<SavedComparison> list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 2U);
    EXPECT_EQ(list[0].folder, first);
    EXPECT_EQ(list[0].label, "t");
    EXPECT_EQ(list[1].label, "u");
    EXPECT_EQ(list[0].distorted, folder / "t.mp4");
    EXPECT_EQ(list[0].source, folder / "s.mp4");
    EXPECT_GT(list[0].bytes, 0U);
    EXPECT_EQ(list[0].keys(), (Strings{"vmaf", "cvvdp"}));  // in the app's order

    // Read back as saved.
    const auto loaded = load_saved_comparison(list[0]);
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->second, "t");
    EXPECT_EQ(loaded->first.distorted, folder / "t.mp4");
    EXPECT_EQ(loaded->first.metric_results.frame("vmaf")->values, result.metric_results.frame("vmaf")->values);
    const SequenceMetricResult* by_second = loaded->first.metric_results.sequence("cvvdp");
    ASSERT_NE(by_second, nullptr);
    EXPECT_EQ(by_second->score, result.metric_results.sequence("cvvdp")->score);
    EXPECT_EQ(by_second->values, result.metric_results.sequence("cvvdp")->values);

    // A newer VMAF file that cannot be read: passed over for the readable one,
    // also when it is the one chosen.
    const fs::path broken = first / "vmaf_ffff.npz";
    touch(broken, "not a score");
    change_time(broken, std::chrono::minutes(5));
    saved_index::changed(first);  // put there by hand: the index is told, as this app tells it of its own
    list = list_saved_comparisons(cache);
    const auto vmaf_files = std::count_if(list[0].scores.begin(), list[0].scores.end(),
                                          [](const SavedScoreFile& file) { return file.key == "vmaf"; });
    EXPECT_EQ(vmaf_files, 2);
    EXPECT_EQ(std::find_if(list[0].scores.begin(), list[0].scores.end(),
                           [](const SavedScoreFile& file) { return file.key == "vmaf"; })
                  ->file,
              broken);  // the newest first
    const auto chosen = load_saved_comparison(list[0], {{"vmaf", broken}});
    ASSERT_TRUE(chosen);
    EXPECT_EQ(chosen->first.metric_results.frame("vmaf")->values, result.metric_results.frame("vmaf")->values);
    EXPECT_FALSE(read_saved_score(broken));

    // Deleted: only its own folder; another path is refused.
    SavedComparison elsewhere = list[1];
    elsewhere.folder = folder / "s.mp4";  // not a folder under v2
    EXPECT_FALSE(delete_saved_comparisons(cache, {elsewhere}).front());
    EXPECT_TRUE(fs::exists(folder / "s.mp4"));
    // v2's .deleted a link someone made (a symlink, or on Windows a junction):
    // refused, and the folder it points to left alone (clearing the old
    // leftovers in it emptied that folder). Where links can be made: Windows
    // makes symlinks only with Developer Mode or as admin.
    {
        const auto aside = cache / "v2" / ".deleted";
        const auto pointed = folder / "pointed";
        fs::create_directories(pointed);
        touch(pointed / "keep.txt", "keep");
        fs::remove_all(aside);
        std::error_code no_link;
        fs::create_directory_symlink(pointed, aside, no_link);
        if (!no_link) {
            EXPECT_FALSE(delete_saved_comparisons(cache, {list[1]}).front());
            EXPECT_TRUE(fs::exists(pointed / "keep.txt"));
            EXPECT_TRUE(fs::exists(second / "context.json"));
            fs::remove(aside);  // the link, not what it points to
        }
    }
#ifdef _WIN32
    // A comparison one of whose files is open, without leave to delete it
    // (the tab's details reader, a lookup, an antivirus): nothing of it is
    // deleted, and it is still listed, to be deleted again. Deleted file by
    // file, its context.json went first, and the half left was listed by
    // nothing and deletable by nothing.
    {
        const fs::path held = list[1].scores.front().file;
        std::FILE* open = _wfsopen(held.c_str(), L"rb", _SH_DENYNO);
        ASSERT_NE(open, nullptr);
        EXPECT_FALSE(delete_saved_comparisons(cache, {list[1]}).front());
        EXPECT_TRUE(fs::exists(second / "context.json"));
        EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
        std::fclose(open);
    }
    // A leftover of the same comparison in .deleted, one of its files still
    // open, does not block deleting it (#221's review: its name was taken).
    const auto leftover = cache / "v2" / ".deleted" / second.filename();
    fs::create_directories(leftover);
    touch(leftover / "vmaf_0.npz", "held");
    std::FILE* still_open = _wfsopen((leftover / "vmaf_0.npz").c_str(), L"rb", _SH_DENYNO);
    ASSERT_NE(still_open, nullptr);
#endif
    EXPECT_TRUE(delete_saved_comparisons(cache, {list[1]}).front());
    EXPECT_FALSE(fs::exists(second));
#ifdef _WIN32
    std::fclose(still_open);
#endif
    list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 1U);
    EXPECT_EQ(list[0].label, "t");
}

TEST(MetricCache, AMetricsSavedFilesAreLoadedTheChosenOneFirst) {
    SavedComparison comparison;
    comparison.scores = {{"v2/c/vmaf_3.npz", "vmaf", {}, 0},
                         {"v2/c/psnr_1.npz", "psnr", {}, 0},
                         {"v2/c/vmaf_2.npz", "vmaf", {}, 0},
                         {"v2/c/vmaf_1.npz", "vmaf", {}, 0}};
    const auto order = [&comparison](const std::map<std::string, fs::path>& chosen) {
        std::vector<fs::path> files;
        for (const SavedScoreFile* file : score_files_in_load_order(comparison, "vmaf", chosen)) {
            files.push_back(file->file);
        }
        return files;
    };
    using Files = std::vector<fs::path>;
    const Files newest{"v2/c/vmaf_3.npz", "v2/c/vmaf_2.npz", "v2/c/vmaf_1.npz"};
    EXPECT_EQ(order({}), newest);
    EXPECT_EQ(order({{"vmaf", newest[1]}}), (Files{newest[1], newest[0], newest[2]}));
    EXPECT_EQ(order({{"vmaf", "v2/c/vmaf_9.npz"}}), newest);
    EXPECT_EQ(order({{"psnr", newest[2]}}), newest);
}

// The initial disk scan is cancellable. A later cached listing does no work.
void check_cancelled_listing(bool settings) {
    SCOPED_TRACE(settings ? "settings count" : "first listing");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    if (settings) {
        int asked = 0;
        const auto stopped = cache_summary(cache, [&asked] {
            ++asked;
            return true;
        });
        EXPECT_GE(asked, 1);
        EXPECT_EQ(stopped.comparisons, 0);
        EXPECT_TRUE(stopped.saved.empty());
        EXPECT_EQ(cache_summary(cache).comparisons, 2);
        return;
    }
    scores.save("c.mp4");
    ASSERT_FALSE(fs::exists(saved_index::file(cache)));  // none made by saving
    int asked = 0;
    EXPECT_TRUE(list_saved_comparisons(cache, [&asked] { return ++asked > 1; }).empty());
    EXPECT_EQ(list_saved_comparisons(cache).size(), 3U);
    asked = 0;
    EXPECT_EQ(list_saved_comparisons(cache, [&asked] { return ++asked > 1; }, ReferenceCheck::later).size(), 3U);
    EXPECT_EQ(asked, 0);  // nothing to read: nothing asked
}

TEST(MetricCache, CancellationLeavesBothCountAndListingRetryable) {
    check_cancelled_listing(true);
    check_cancelled_listing(false);
}

// Show the list before checking references, which might be on remote drives.
TEST(MetricCache, SavedComparisonsReferencesAreLookedForAfterTheListing) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    scores.save("c.mp4", "r.mp4");
    fs::remove(folder / "s.mp4");
    const auto later = list_saved_comparisons(cache, {}, ReferenceCheck::later);
    ASSERT_EQ(later.size(), 3U);
    std::vector<bool> expected;
    for (const SavedComparison& saved : later) {
        EXPECT_FALSE(saved.reference_checked);
        EXPECT_TRUE(saved.reference_found);  // not known yet: not marked
        expected.push_back(saved.source.filename() == "r.mp4");
    }
    EXPECT_EQ(references_found(later), expected);
    int asked = 0;
    EXPECT_TRUE(references_found(later, [&asked] { return ++asked > 0; }).empty());
    const auto now = list_saved_comparisons(cache);
    ASSERT_EQ(now.size(), 3U);
    for (std::size_t i = 0; i < now.size(); ++i) {
        EXPECT_TRUE(now[i].reference_checked);
        EXPECT_EQ(now[i].reference_found, now[i].source.filename() == "r.mp4");
    }
    EXPECT_EQ(references_found(now), std::vector<bool>({now[0].reference_found, now[1].reference_found,
                                                        now[2].reference_found}));  // kept, not looked for again
}

// Exercise both reported changes and edits made by another program.
TEST(MetricCache, TheSavedResultsIndexFollowsTheFolders) {
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const std::vector<fs::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    const auto labels = [&cache] {
        std::set<std::string> found;
        for (const SavedComparison& comparison : list_saved_comparisons(cache)) {
            found.insert(comparison.label + ":" + std::to_string(comparison.scores.size()));
        }
        return found;
    };
    EXPECT_EQ(labels(), (std::set<std::string>{"a.mp4:1", "b.mp4:1"}));
    ASSERT_TRUE(fs::exists(saved_index::file(cache)));

    // Saved by this app after the index was made: in it at once.
    scores.save("c.mp4");
    EXPECT_EQ(labels().size(), 3U);

    // Copied in and deleted by hand.
    const auto copy = cache / "v2" / "copied";
    fs::copy(saved[0], copy);
    fs::remove_all(saved[1]);
    EXPECT_EQ(labels(), (std::set<std::string>{"a.mp4:1", "c.mp4:1"}));
    EXPECT_EQ(list_saved_comparisons(cache).size(), 3U);  // a.mp4 twice: its copy
}
// #286. Change the scores between reading two folders to catch a stale overwrite.
enum class DuringScan { clear, rebuild, erase };

void change_during_reading(DuringScan action) {
    const bool erase = action == DuringScan::erase;
    SCOPED_TRACE(erase ? "delete first folder" : action == DuringScan::clear ? "clear on listing" : "clear on rebuild");
    const test::SavedScores scores(erase ? Strings{"vmaf"} : Strings{"vmaf", "psnr"});
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    auto before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 2U);
    std::sort(before.begin(), before.end(), [](const auto& a, const auto& b) { return a.folder < b.folder; });
    int calls = 0;
    const auto between_folders = [&] {
        if (++calls != 2) return false;
        if (erase) {
            EXPECT_EQ(delete_saved_comparisons(cache, {before.front()}), std::vector<bool>{true});
        } else {
            for (const char* name : {"a.mp4", "b.mp4"}) {
                clear_metrics(cache, scores.folder / "s.mp4", scores.folder / name, scores.request.recipe,
                              {*scores.request.metric("psnr")});
            }
        }
        return false;
    };
    if (action == DuringScan::rebuild) {
        ASSERT_TRUE(saved_index::rebuild(cache, between_folders));
    } else {
        test::remove_index(cache);
        const auto after = saved_index::comparisons(cache, between_folders);
        ASSERT_TRUE(after);
        if (erase) {
            // #287. Check this listing. A second listing would remove a ghost anyway.
            ASSERT_EQ(after->size(), 1U);
            EXPECT_EQ(after->front().name, platform::path_text(before.back().folder.filename()));
            return;
        }
    }
    const auto listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 2U);
    for (const auto& comparison : listed) {
        const auto keys = comparison.keys();
        EXPECT_EQ(std::count(keys.begin(), keys.end(), "psnr"), 0) << comparison.label;
    }
}

TEST(MetricCache, ChangesSurviveAFirstListingOrRebuild) {
    change_during_reading(DuringScan::clear);
    change_during_reading(DuringScan::rebuild);
    change_during_reading(DuringScan::erase);
}

// An interrupted save may leave a partial folder even after a listing.
TEST(MetricCache, AListingDuringASaveKeepsItsMark) {
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    const auto before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 1U);
    const std::size_t score_files = before.front().scores.size();
    const fs::path a_score = before.front().scores.front().file;

    saved_index::changing(saved);  // a save begins
    fs::copy_file(a_score, saved / "vmaf_0001.npz");
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files + 1);  // read half-saved
    fs::copy_file(a_score, saved / "vmaf_0002.npz");  // goes on, then the process ends
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files + 2);
}

// Use one rollback journal even when two paths point to the same cache.
void check_legacy_journal() {
    SCOPED_TRACE("legacy WAL header");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const auto journal = [&cache] {
        std::ifstream file(saved_index::file(cache), std::ios::binary);
        char header[20] = {};
        file.read(header, sizeof header);
        return std::pair<int, int>(header[18], header[19]);
    };
    EXPECT_EQ(journal(), std::pair(1, 1));
    EXPECT_FALSE(fs::exists(saved_index::file(cache).string() + "-wal"));

    {  // As an earlier build left it.
        std::fstream file(saved_index::file(cache), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(18);
        file.write("\x02\x02", 2);
    }
    EXPECT_EQ(list_saved_comparisons(cache).size(), 1U);
    EXPECT_EQ(journal(), std::pair(1, 1));
}

#ifdef _WIN32
// A denied directory listing must not turn into an empty index or delete the bitrate store.
TEST(MetricCache, AListingThatCannotOpenTheFolderKeepsTheIndex) {
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    const auto v2 = cache / "v2";
    const auto set_access = [&v2](const wchar_t* sddl) {
        PSECURITY_DESCRIPTOR descriptor = nullptr;
        const bool set = ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &descriptor,
                                                                              nullptr) &&
                         SetFileSecurityW(v2.c_str(), DACL_SECURITY_INFORMATION, descriptor);
        LocalFree(descriptor);
        return set;
    };
    // Its contents may not be listed (FILE_LIST_DIRECTORY denied to everyone).
    ASSERT_TRUE(set_access(L"D:P(D;;0x1;;;WD)(A;OICI;FA;;;WD)"));
    std::error_code unlisted;
    fs::directory_iterator{v2, unlisted};
    const auto while_denied = saved_index::comparisons(cache);
    // Settings' Delete of them all: none could be listed, so none's bitrate goes.
    fs::create_directories(bitrate_store_folder(cache));
    clear_saved_results(cache);
    ASSERT_TRUE(set_access(L"D:P(A;OICI;FA;;;WD)"));
    EXPECT_TRUE(fs::exists(bitrate_store_folder(cache)));
    EXPECT_TRUE(unlisted);
    ASSERT_TRUE(while_denied.has_value());
    EXPECT_EQ(while_denied->size(), 2U);
    EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
}
#endif

// Corrupt both interior pages and the header to cover late and early SQLite failures.
void check_index_damage() {
    SCOPED_TRACE("corrupt database");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    // Overwritten from byte `kept` on: 4096, past the first page (the header and the schema).
    const auto damage = [&cache](std::streamoff kept) {
        const auto size = static_cast<std::streamoff>(fs::file_size(saved_index::file(cache)));
        ASSERT_GT(size, 4096);
        std::fstream file(saved_index::file(cache), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(kept);
        const std::string junk(static_cast<std::size_t>(size - kept), 'x');
        file.write(junk.data(), static_cast<std::streamsize>(junk.size()));
    };
    for (const std::streamoff kept : {4096, 0}) {
        SCOPED_TRACE(kept);
        damage(kept);
        const auto listed = saved_index::comparisons(cache);
        ASSERT_TRUE(listed.has_value());
        EXPECT_EQ(listed->size(), 2U);
        damage(kept);
        EXPECT_EQ(cache_summary(cache).comparisons, 2);
        damage(kept);
        EXPECT_EQ(saved_index::rebuild(cache), 2);
        EXPECT_EQ(saved_index::comparisons(cache)->size(), 2U);
    }
}

TEST(MetricCache, ReopensLegacyJournalsAndRecoversFromIndexDamage) {
    check_legacy_journal();
    check_index_damage();
}

#ifdef _WIN32
// Deny other readers and writers until release, including on a failed assertion.
class HeldFile {
public:
    explicit HeldFile(const fs::path& file) {
        if (_wsopen_s(&fd_, file.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0)) fd_ = -1;
    }
    HeldFile(const HeldFile&) = delete;
    HeldFile& operator=(const HeldFile&) = delete;
    ~HeldFile() { release(); }
    bool open() const { return fd_ >= 0; }
    void release() {
        if (open()) _close(std::exchange(fd_, -1));
    }

private:
    int fd_ = -1;
};
// Transient read failures during rebuild must not permanently hide a comparison.
void check_locked_rebuild() {
    SCOPED_TRACE("rebuild");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const std::vector<fs::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    const auto held_during_rebuild = [&cache](const fs::path& file) {
        // Opened sharing nothing, as a scan or a backup can.
        const HeldFile held(file);
        EXPECT_TRUE(held.open());
        return saved_index::rebuild(cache);
    };
    EXPECT_EQ(held_during_rebuild(saved[0] / "context.json"), 1);
    EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);

    held_during_rebuild(saved[0] / "identity.json");
    const auto indexed = saved_index::comparisons(cache);
    ASSERT_TRUE(indexed.has_value());
    ASSERT_EQ(indexed->size(), 2U);
    for (const IndexedComparison& comparison : *indexed) {
        EXPECT_FALSE(comparison.source_identity.empty()) << comparison.label;
    }
}

// While context.json is held, keep the old entry until its changed scores can be read.
void check_locked_change() {
    SCOPED_TRACE("change");
    const test::SavedScores scores({"vmaf", "psnr"});
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    HeldFile held(saved / "context.json");
    ASSERT_TRUE(held.open());
    {
        const saved_index::Change change(saved);
        fs::remove(saved / ("psnr_" + metric_identity_hash(*scores.request.metric("psnr")) + ".npz"));
    }
    const std::size_t listed_while_held = list_saved_comparisons(cache).size();
    held.release();
    EXPECT_EQ(listed_while_held, 1U);
    const auto listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 1U);
    const Strings keys = listed.front().keys();
    EXPECT_EQ(std::count(keys.begin(), keys.end(), "psnr"), 0);
}

TEST(MetricCache, LockedFilesAreReadAgainAfterChangesAndRebuilds) {
    check_locked_rebuild();
    check_locked_change();
}
#endif

void check_stale_listing(bool locked) {
    SCOPED_TRACE(locked ? "locked" : "stale reading markers");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    test::edit_json(saved / "identity.json",  // a change the index was not told of
                    [](json& identity) { identity["source"]["path"] = "Y:/elsewhere/s.mp4"; });
#ifdef _WIN32
    if (locked) {
        touch(cache / "saved_results.stale", "");
        const HeldFile held(saved / "context.json");
        ASSERT_TRUE(held.open());
        EXPECT_TRUE(saved_index::comparisons(cache));
    } else
#endif
    {
        touch(cache / "saved_results.stale.reading.1-2", "");
        touch(cache / "saved_results.stale.reading", "");
    }
    const auto listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed.has_value());
    ASSERT_EQ(listed->size(), 1U);
    EXPECT_EQ(listed->front().source_identity, "Y:/elsewhere/s.mp4");
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading.1-2"));
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading"));
}

void check_cancelled_marker() {
    SCOPED_TRACE("cancelled reading");
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const auto markers = [&cache] {
        Strings names;
        for (const auto& entry : fs::directory_iterator(cache)) {
            if (const std::string name = entry.path().filename().string(); name.starts_with("saved_results.stale")) {
                names.push_back(name);
            }
        }
        return names;
    };
    touch(cache / "saved_results.stale", "");
    EXPECT_FALSE(saved_index::comparisons(cache, [] { return true; }).has_value());
    const Strings kept = markers();
    ASSERT_EQ(kept.size(), 1U);
    EXPECT_TRUE(kept.front().starts_with("saved_results.stale.reading."));
    ASSERT_TRUE(saved_index::comparisons(cache).has_value());
    EXPECT_TRUE(markers().empty());
}

TEST(MetricCache, StaleMarkersSurviveInterruptedReadsAndClearOnRecovery) {
    check_cancelled_marker();
    check_stale_listing(false);
#ifdef _WIN32
    check_stale_listing(true);
#endif
}

#ifdef _WIN32
// Changes blocked by a read-only index must be visible immediately and after recovery.
TEST(MetricCache, AChangeTheIndexCannotTakeIsReadLater) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const auto index = saved_index::file(cache);
    const auto lists_psnr = [&cache] {
        const auto list = list_saved_comparisons(cache);
        const Strings keys = list.empty() ? Strings{} : list.front().keys();
        return std::count(keys.begin(), keys.end(), "psnr") > 0;
    };
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_READONLY));
    clear_metrics(cache, folder / "s.mp4", folder / "a.mp4", scores.request.recipe, {*scores.request.metric("psnr")});
    EXPECT_FALSE(lists_psnr()) << "while the index file is read-only";
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_NORMAL));
    EXPECT_FALSE(lists_psnr()) << "once it can be written again";
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale"));
}
#endif

#ifdef _WIN32
// A failed move to .deleted must keep the entire folder and its saved bitrate.
TEST(MetricCache, ADeleteAllLeavesOneInUseWholeAndSaysSo) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const std::vector<fs::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    SavedBitrate bitrate;
    bitrate.data = bitrate_data(folder / "a.mp4", {0.0}, {1 / 24.0}, {1000}, {true});
    const std::string hash_a = saved_content_hash(saved[0], false);
    const std::string hash_b = saved_content_hash(saved[1], false);
    for (const auto& [hash, name] : {std::pair(hash_a, "a.mp4"), std::pair(hash_b, "b.mp4")}) {
        bitrate.info.path = folder / name;
        save_bitrate(cache, hash, bitrate);
    }
    fs::path last;  // the last of a's files by name, after its context.json
    std::ptrdiff_t files = 0;
    for (const auto& file : fs::directory_iterator(saved[0])) {
        last = (std::max)(last, file.path());
        ++files;
    }
    HeldFile held(last);
    ASSERT_TRUE(held.open());
    const auto cleared = clear_saved_results(cache);
    held.release();
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_EQ(cleared.failed.size(), 1U);
    EXPECT_FALSE(fs::exists(saved[1]));
    EXPECT_EQ(std::distance(fs::directory_iterator(saved[0]), {}), files);
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    const auto listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 1U);
    EXPECT_EQ(listed.front().folder.filename(), saved[0].filename());

    // Its identity.json held: which bitrate is its files' cannot be told, so none goes.
    {
        const HeldFile identity(saved[0] / "identity.json");
        ASSERT_TRUE(identity.open());
        EXPECT_EQ(clear_saved_results(cache).failed.size(), 1U);
    }
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));

    SavedComparison gone;
    gone.folder = saved[1];
    const ClearedResults again = delete_and_count(cache, {listed.front(), gone});
    EXPECT_EQ(again.removed, 1);
    EXPECT_TRUE(again.failed.empty());
    // On a drive that went away, nothing is known to be gone.
    const auto unplugged = folder / "unplugged";
    gone.folder = unplugged / "v2" / saved[1].filename();
    EXPECT_EQ(delete_and_count(unplugged, {gone}).failed.size(), 1U);
}
#endif

#ifdef _WIN32
// An unavailable junction target is temporary. The index must survive without a rescan.
TEST(MetricCache, AJunctionAwayForOneListingKeepsTheIndex) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    const auto target = folder / "elsewhere";
    fs::rename(cache / "v2", target);
    const std::string link = "cmd /c mklink /J \"" + (cache / "v2").string() + "\" \"" + target.string() + "\" >nul";
    ASSERT_EQ(std::system(link.c_str()), 0);
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    fs::rename(target, folder / "away");
    EXPECT_TRUE(list_saved_comparisons(cache).empty());  // nothing there to open meanwhile
    fs::rename(folder / "away", target);
    int read = 0;
    const auto listed = saved_index::comparisons(cache, [&read] {
        ++read;
        return false;
    });
    fs::remove(cache / "v2");  // the link only
    ASSERT_TRUE(listed.has_value());
    EXPECT_EQ(listed->size(), 2U);
    EXPECT_EQ(read, 0) << "folders read again: the index was emptied";
}
#endif
// Bulk deletion updates the index in one transaction even when an item is refused.
TEST(MetricCache, ManySavedComparisonsAreDeletedAtOnce) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    scores.save("c.mp4");
    std::vector<SavedComparison> list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 3U);
    ASSERT_TRUE(fs::exists(saved_index::file(cache)));
    SavedComparison outside;
    outside.folder = folder / "elsewhere";  // not one of v2's: refused, the rest deleted
    const auto gone = delete_saved_comparisons(cache, {list[0], outside, list[2]});
    EXPECT_EQ(gone, std::vector<bool>({true, false, true}));
    const auto indexed = saved_index::comparisons(cache);
    ASSERT_TRUE(indexed.has_value());
    ASSERT_EQ(indexed->size(), 1U);
    EXPECT_EQ(indexed->front().name, platform::path_text(list[1].folder.filename()));
    EXPECT_EQ(list_saved_comparisons(cache).size(), 1U);
}

TEST(MetricCache, ARebuiltIndexHasWhatWasChangedByHand) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    const std::size_t score_files = list_saved_comparisons(cache).front().scores.size();

    // Changed inside by hand: seen once the index is made again.
    fs::remove(list_saved_comparisons(cache).front().scores.front().file);
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files);
    EXPECT_EQ(saved_index::rebuild(cache), 1);
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files - 1);

    // All of it deleted: listed as none.
    EXPECT_EQ(clear_saved_results(cache).removed, 1);
    EXPECT_TRUE(list_saved_comparisons(cache).empty());
    EXPECT_EQ(cache_summary(cache).comparisons, 0);
    EXPECT_FALSE(fs::exists(saved));
}

// A sampled digest is independent of the path. Fingerprint times snap to frames.
TEST(MetricCache, FilesAreKnownByTheirContent) {
    const test::Folder folder;
    std::string bytes(3 << 20, 'x');  // past the size read whole
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>((i * 7919) % 251);
    }
    touch(folder / "a.mkv", bytes);
    touch(folder / "b.mkv", bytes);
    const std::optional<std::string> a = sampled_file_hash(folder / "a.mkv");
    ASSERT_TRUE(a);
    EXPECT_EQ(sampled_file_hash(folder / "b.mkv"), a);
    bytes[10] ^= 1;  // in the first megabyte
    touch(folder / "b.mkv", bytes);
    EXPECT_NE(sampled_file_hash(folder / "b.mkv"), a);
    touch(folder / "small.mkv", "small");
    EXPECT_TRUE(sampled_file_hash(folder / "small.mkv"));
    EXPECT_FALSE(sampled_file_hash(folder / "missing.mkv"));

    // 8 s at 24 fps: frames 32, 64, 96, 128 and 160, each at its middle; an
    // MP4's 7.999 s and 24.003 fps (its rounded duration's) give the same.
    const auto times = fingerprint_times(8.0, 24.0);
    ASSERT_EQ(times.size(), 5U);
    EXPECT_DOUBLE_EQ(times[0], 32.5 / 24.0);
    EXPECT_DOUBLE_EQ(times[4], 160.5 / 24.0);
    EXPECT_EQ(fingerprint_times(7.999, 24.003), times);
    EXPECT_TRUE(fingerprint_times(8.0, 0.0).empty());
}

// A renamed file preserves its sampled content and time.
void fake_reference_pictures(int& fingerprinted) {
    set_video_fingerprinter([&fingerprinted](const fs::path& file, const CancelToken&) -> std::optional<std::string> {
        ++fingerprinted;
        return file.filename() == "other.mp4" ? "another stream" : "the reference's stream";
    });
}

void check_copied_paths() {
    SCOPED_TRACE("renamed files");
    test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.result.source_info.path = folder / "s.mkv";
    scores.result.distorted_info.path = folder / "t.mkv";
    int fingerprinted = 0;
    const test::FingerprintersOff off_at_the_end;
    fake_reference_pictures(fingerprinted);
    const auto saved = scores.save("t.mkv", "s.mkv");
    EXPECT_TRUE(fs::exists(saved / "identity.json"));

    // Copied and renamed: the same bytes.
    copy_keeping_time(folder / "s.mkv", folder / "s copy.mkv");
    copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
    const auto copied = scores.load("t renamed.mkv", "s copy.mkv");
    ASSERT_TRUE(copied);
    EXPECT_EQ(copied->first.source, folder / "s copy.mkv");
    EXPECT_EQ(copied->first.distorted, folder / "t renamed.mkv");
    EXPECT_EQ(copied->first.source_info.path, folder / "s copy.mkv");
    EXPECT_EQ(copied->first.distorted_info.path, folder / "t renamed.mkv");
    EXPECT_EQ(recipe_directory(cache, folder / "s copy.mkv", folder / "t renamed.mkv", scores.request.recipe), saved);

    // Saved by an older version, without identity.json: the lookup leaves
    // the recording, which decodes, to record_saved_files, called after.
    fs::remove(saved / "identity.json");
    ASSERT_TRUE(scores.load("t.mkv", "s.mkv"));
    EXPECT_FALSE(fs::exists(saved / "identity.json"));
    record_saved_files(cache, folder / "s.mkv", folder / "t.mkv", scores.request.recipe);
    EXPECT_TRUE(fs::exists(saved / "identity.json"));
}

// Matching pictures are insufficient. A remux requires confirmation from the whole stream.
void check_remuxed_reference() {
    SCOPED_TRACE("remuxed reference");
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    int fingerprinted = 0;
    std::map<std::string, int> reads;
    const test::FingerprintersOff off_at_the_end;
    fake_reference_pictures(fingerprinted);
    const auto saved = scores.save("t.mkv", "s.mkv");

    // A remuxed reference: other bytes, the same stream. Not by its five
    // pictures alone: only once its stream is recorded (record_streams, after
    // the save, with streams read), and read whole by a lookup allowed to.
    touch(folder / "remux.mp4", std::string(5100, 'm'));
    const int before = fingerprinted;
    EXPECT_FALSE(scores.load("t.mkv", "remux.mp4"));
    set_stream_fingerprinter([&reads](const fs::path& file, int packets,
                                      const CancelToken&) -> std::optional<std::string> {
        const auto name = platform::path_text(file.filename());
        reads[name] += packets == 0 ? 1 : 0;
        return name == "re-exported.mkv" ? std::string("another stream") : std::string("the reference's stream");
    });
    EXPECT_TRUE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_FALSE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["stream"],
              "the reference's stream");
    StreamReads no_whole;
    EXPECT_FALSE(scores.load("t.mkv", "remux.mp4", &no_whole));  // a lookup that may not read whole streams
    EXPECT_TRUE(no_whole.whole_wanted);
    StreamReads whole{.whole = true};
    ASSERT_TRUE(scores.load("t.mkv", "remux.mp4", &whole));
    // The same five pictures, another stream: not this comparison's.
    touch(folder / "re-exported.mkv", std::string(5100, 'e'));
    EXPECT_FALSE(scores.load("t.mkv", "re-exported.mkv", &whole));
    EXPECT_GT(fingerprinted, before);

    // Found by its stream for that comparison, and recorded with it
    // (record_saved_files): another comparison of it takes that, unread.
    record_saved_files(cache, folder / "remux.mp4", folder / "t.mkv", scores.request.recipe);
    ASSERT_EQ(test::read_json(saved / "identity.json")["source"]["confirmed"].size(), 1u);
    // Another file confirmed so (by another process): a new comparison of
    // it takes its stream from there, without reading it.
    touch(folder / "remux moved.mp4", std::string(5100, 'm'));
    test::edit_json(saved / "identity.json", [&folder](json& identity) {
        identity["source"]["confirmed"] = json::array({file_identity(folder / "remux moved.mp4")});
    });
    cache_parts::recorded_changed(saved);  // its identity.json read again
    const auto other = scores.save("u.mkv", "remux moved.mp4");
    EXPECT_EQ(test::read_json(other / "identity.json")["source"]["stream"],
              "the reference's stream");
    EXPECT_EQ(reads["remux moved.mp4"], 0);
    set_stream_fingerprinter(nullptr);

    // Another reference: not this comparison's.
    touch(folder / "other.mp4", std::string(5100, 'o'));
    EXPECT_FALSE(scores.load("t.mkv", "other.mp4"));

    // A new test video: nothing saved for it, nothing decoded to find out.
    touch(folder / "new.mkv", std::string(4100, 'n'));
    const int asked = fingerprinted;
    EXPECT_FALSE(scores.load("new.mkv", "remux.mp4"));
    EXPECT_EQ(fingerprinted, asked);
}

TEST(MetricCache, CopiedAndRemuxedReferencesRequireTheMatchingTestVideo) {
    check_copied_paths();
    check_remuxed_reference();
}

// A sampled digest cannot detect between-sample changes. Check changed timestamps against the whole stream.
TEST(MetricCache, AFileKnownByItsSamplesAloneIsConfirmed) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto saved = scores.save("t.mkv", "s.mkv");
    // Its bytes as the samples see them, written since: another time.
    const auto written_since = [&](const std::string& from, const std::string& to) {
        fs::copy_file(folder / from, folder / to);
        fs::last_write_time(folder / to, fs::last_write_time(folder / from) + std::chrono::hours(1));
    };

    // No stream recorded: moved or copied keeping its time, found; written since, scored again.
    copy_keeping_time(folder / "t.mkv", folder / "t moved.mkv");
    copy_keeping_time(folder / "s.mkv", folder / "s moved.mkv");
    EXPECT_TRUE(scores.load("t moved.mkv", "s moved.mkv"));
    written_since("t.mkv", "t touched.mkv");
    written_since("s.mkv", "s touched.mkv");
    EXPECT_FALSE(scores.load("t touched.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t.mkv", "s touched.mkv"));

    // Its streams recorded (after the save, streams read): the whole stream
    // decides, read by a lookup allowed to; one changed between the samples
    // has another.
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const fs::path& file, int,
                                const CancelToken&) -> std::optional<std::string> {
        const auto name = platform::path_text(file.filename());
        return name.starts_with("s") ? "s's" : name == "t changed.mkv" ? "another" : "t's";
    });
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    written_since("t.mkv", "t changed.mkv");
    StreamReads no_whole;
    EXPECT_FALSE(scores.load("t touched.mkv", "s.mkv", &no_whole));
    EXPECT_TRUE(no_whole.whole_wanted);
    StreamReads whole{.whole = true};
    EXPECT_TRUE(scores.load("t touched.mkv", "s.mkv", &whole));
    EXPECT_TRUE(scores.load("t.mkv", "s touched.mkv", &whole));
    EXPECT_FALSE(scores.load("t changed.mkv", "s.mkv", &whole));
    EXPECT_TRUE(fs::exists(saved));

    // Found by its stream: recorded with the comparison (record_saved_files,
    // after the scores are shown), so that the next process finds it by its
    // path without reading it (here: with streams no longer read).
    record_saved_files(cache, folder / "s.mkv", folder / "t touched.mkv", scores.request.recipe);
    EXPECT_EQ(test::read_json(saved / "identity.json")["distorted"]["confirmed"],
              json::array({file_identity(folder / "t touched.mkv")}));
    set_stream_fingerprinter(nullptr);
    EXPECT_TRUE(scores.load("t touched.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t changed.mkv", "s.mkv"));
}

// Accept the FAT timestamp only when it identifies the saved file unambiguously.
TEST(MetricCache, AFileKnownByItsSamplesKeepsItsTimeToTwoSeconds) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto scored = fine_time(folder.write("t.mkv", "the test video"));
    const auto reference_scored = fine_time(folder.write("s.mkv", "the reference"));
    scores.save("t.mkv", "s.mkv");
    const auto copy_at = [&](const std::string& name, fs::file_time_type time, const char* from = "t.mkv") {
        fs::copy_file(folder / from, folder / name);
        fs::last_write_time(folder / name, time);
    };
    const auto load = [&](const std::string& distorted) {
        StreamReads whole{.whole = true};
        return scores.load(distorted, "s.mkv", &whole);
    };
    copy_at("on fat.mkv", on_fat(scored));
    copy_at("a second later.mkv", scored + std::chrono::seconds(1));
    copy_at("on fat later.mkv", on_fat(scored) + std::chrono::seconds(2));
    EXPECT_TRUE(load("on fat.mkv"));
    EXPECT_FALSE(load("a second later.mkv"));
    EXPECT_FALSE(load("on fat later.mkv"));
    // That copy a second later scored too (its own comparison): a file on the
    // FAT grain is near both, so which it is is not known. Scored again.
    scores.save("a second later.mkv", "s.mkv");
    EXPECT_FALSE(load("on fat.mkv"));
    // The same for the reference: one a second later scored against t.mkv
    // too, and a copy on the FAT grain near both.
    copy_at("s later.mkv", reference_scored + std::chrono::seconds(1), "s.mkv");
    copy_at("s on fat.mkv", on_fat(reference_scored), "s.mkv");
    EXPECT_TRUE(scores.load("t.mkv", "s on fat.mkv"));
    scores.save("t.mkv", "s later.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "s on fat.mkv"));
    // Streams read, none recorded; then one recorded, and the file's read fails.
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const fs::path& file, int,
                                const CancelToken&) -> std::optional<std::string> {
        const auto name = platform::path_text(file.filename());
        return name == "dropped.mkv" ? std::nullopt : std::optional(std::string("same"));
    });
    copy_at("moved.mkv", scored);
    EXPECT_TRUE(load("moved.mkv"));
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    copy_at("dropped.mkv", scored);
    EXPECT_TRUE(load("dropped.mkv"));
}

// Indexed lookup can read the last committed snapshot during a pending write.
TEST(MetricCache, LookupsByContentReadTheIndex) {
    test::SavedScores scores;
    const auto& folder = scores.folder;
    folder.write("t.mkv", "the test video");
    copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
    const auto saved_in = [&scores](const fs::path& cache, bool listed) {
        scores.cache = cache;
        const auto saved = scores.save("t.mkv", "s.mkv");
        if (listed) {
            EXPECT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 1U);
        }
        // Its test video's sampled hash changed by hand, the index not told.
        test::edit_json(saved / "identity.json", [](json& identity) {
            identity["distorted"]["sampled"] = "changed by hand";
        });
        return saved;
    };
    const auto indexed = folder / "indexed";
    const auto in_index = saved_in(indexed, true);
    // A folder the index does not have yet (made by another program), and
    // another process writing to the index as the lookup runs.
    fs::copy(in_index, indexed / "v2" / "0000 made by another program");
    sqlite3* writer = nullptr;
    ASSERT_EQ(sqlite3_open(platform::path_text(saved_index::file(indexed)).c_str(), &writer), SQLITE_OK);
    ASSERT_EQ(sqlite3_exec(writer, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
    const fs::path found_while_written =
        recipe_directory(indexed, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe);
    sqlite3_exec(writer, "ROLLBACK", nullptr, nullptr, nullptr);
    sqlite3_close(writer);
    EXPECT_EQ(found_while_written, in_index);

    const auto unindexed = folder / "unindexed";
    const auto in_files = saved_in(unindexed, false);
    EXPECT_FALSE(fs::exists(saved_index::file(unindexed)));
    EXPECT_NE(recipe_directory(unindexed, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe), in_files);
}

// #285. Build one set of copies for indexed, unindexed and locked lookups.
class SameFilesSaved : public test::SavedScores {
public:
    // As the lookups' tests take videos' pictures and streams: the remux
    // holds s.mkv's, a copy or a renamed file its file's.
    static void fingerprint_videos() {
        set_video_fingerprinter([](const fs::path& file, const CancelToken&) -> std::optional<std::string> {
            const auto name = platform::path_text(file.filename());
            return name == "remux.mp4" ? std::string("s.mkv") : name;
        });
        set_stream_fingerprinter([](const fs::path& file, int,
                                    const CancelToken&) -> std::optional<std::string> {
            std::string name = platform::path_text(file.filename());
            for (const std::string_view copied : {" renamed", " copy"}) {
                if (const std::size_t at = name.find(copied); at != std::string::npos) {
                    name.erase(at, copied.size());
                }
            }
            return name == "remux.mp4" ? std::string("s.mkv") : name;
        });
    }
    static void forget_fingerprinters() {
        set_video_fingerprinter(nullptr);
        set_stream_fingerprinter(nullptr);
    }

    SameFilesSaved() : SavedScores({"psnr"}) {
        touch(folder / "s.mkv", std::string(5000, 's'));
        touch(folder / "s2.mkv", std::string(5200, '2'));
        touch(folder / "t.mkv", std::string(4000, 't'));
        touch(folder / "g.mkv", std::string(4100, 'g'));
        fingerprint_videos();
        a = platform::path_text(store("s.mkv", "t.mkv").filename());
        const auto c = platform::path_text(store("s2.mkv", "t.mkv").filename());
        const auto d = store("s.mkv", "g.mkv");
        // The streams recorded after the saves (the remux is known by its reference's).
        record_streams(cache, folder / "t.mkv");
        // Saved before identity.json was recorded, its two files moved since
        // (a move keeps their sizes and times): known by its folder's name.
        touch(folder / "s3.mkv", std::string(5300, '3'));
        touch(folder / "t3.mkv", std::string(4300, 'u'));
        const auto e = store("s3.mkv", "t3.mkv");
        fs::remove(e / "identity.json");
        // The index made (no references looked for: quicker).
        EXPECT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 4U);
        fs::remove_all(d);
        fs::create_directories(folder / "moved");
        fs::rename(folder / "s3.mkv", folder / "moved" / "s3.mkv");
        fs::rename(folder / "t3.mkv", folder / "moved" / "t3.mkv");
        touch(folder / "t3 other.mkv", std::string(4400, 'u'));
        copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
        copy_keeping_time(folder / "s.mkv", folder / "moved" / "s.mkv");
        copy_keeping_time(folder / "t.mkv", folder / "moved" / "t.mkv");
        copy_keeping_time(folder / "s2.mkv", folder / "s2 copy.mkv");
        copy_keeping_time(folder / "g.mkv", folder / "g renamed.mkv");
        touch(folder / "remux.mp4", std::string(5100, 'm'));
        touch(folder / "other.mp4", std::string(5100, 'o'));
        lookups_ = {
            {folder / "s.mkv", folder / "t renamed.mkv", a},
            {folder / "moved" / "s.mkv", folder / "moved" / "t.mkv", a},
            {folder / "remux.mp4", folder / "t.mkv", a},
            {folder / "s2 copy.mkv", folder / "t renamed.mkv", c},
            {folder / "s.mkv", folder / "g renamed.mkv", ""},
            {folder / "other.mp4", folder / "t.mkv", ""},
            {folder / "moved" / "s3.mkv", folder / "moved" / "t3.mkv", platform::path_text(e.filename())},
            {folder / "moved" / "s3.mkv", folder / "t3 other.mkv", ""},
        };
        files = copy("files", false);
        held = copy("held", true);
        indexed = copy("indexed", true);
        forget_fingerprinters();
    }

    Strings expected() const {
        Strings found;
        for (const Lookup& lookup : lookups_) {
            found.push_back(lookup.found);
        }
        return found;
    }
    // What the lookups (the first `count` of them) find in `base`.
    Strings found_in(const fs::path& base, std::size_t count = SIZE_MAX) const {
        Strings found;
        StreamReads whole_streams{.whole = true};
        for (std::size_t i = 0; i < count && i < lookups_.size(); ++i) {
            const Lookup& lookup = lookups_[i];
            const auto at = recipe_directory(base, lookup.source, lookup.distorted, request.recipe, &whole_streams);
            found.push_back(fs::exists(at) ? platform::path_text(at.filename()) : std::string());
        }
        return found;
    }
    // The cache copied to a base of its own (a process keeps each base's
    // listing), with or without its index.
    fs::path copy(const char* name, bool with_index) const {
        const auto to = folder / name;
        fs::copy(cache, to, fs::copy_options::recursive);
        if (!with_index) {
            fs::remove(saved_index::file(to));
        }
        return to;
    }

    std::string a;  // s.mkv against t.mkv
    // Copies of the cache: without its index, and with it (one for a test to
    // change, one to read through the index).
    fs::path files, held, indexed;

private:
    struct Lookup {
        fs::path source, distorted;
        std::string found;
    };
    fs::path store(const char* source, const char* distorted) {
        return save(distorted, source);
    }
    std::vector<Lookup> lookups_;
};

class SavedLookups : public ::testing::Test {
protected:
    static void SetUpTestSuite() { saved.emplace(); }
    static void TearDownTestSuite() { saved.reset(); }
    void SetUp() override { SameFilesSaved::fingerprint_videos(); }
    void TearDown() override { SameFilesSaved::forget_fingerprinters(); }
    inline static std::optional<SameFilesSaved> saved;
};

// A lookup through the index finds what reading every folder's files finds.
TEST_F(SavedLookups, ThroughTheIndexFindWhatTheFilesFind) {
    EXPECT_EQ(saved->found_in(saved->cache), saved->expected());
    EXPECT_EQ(saved->found_in(saved->files), saved->expected());
    EXPECT_EQ(saved->found_in(saved->indexed), saved->expected());
    EXPECT_FALSE(fs::exists(saved_index::file(saved->files)));  // a lookup makes none
}

// A locked identity file during a pending change invalidates the older row.
#ifdef _WIN32
TEST_F(SavedLookups, ReadTheFilesWhereTheIndexCannotSay) {
    // A save into s.mkv's comparison going on (begun, not yet told), its
    // test video recorded as another by then, and its identity.json held
    // open by another program (a scan, a backup) as the lookup reads the
    // index: the folder cannot be read again, so its row, older than the
    // file, is not taken; the lookup finds what reading the files finds
    // (nothing to know it by).
    const fs::path a = saved->held / "v2" / saved->a;
    saved_index::changing(a);
    test::edit_json(a / "identity.json", [](json& identity) {
        identity["distorted"]["path"] = "elsewhere.mkv:1:1";
        identity["distorted"]["sampled"] = "another";
    });
    const HeldFile held(a / "identity.json");
    ASSERT_TRUE(held.open());
    EXPECT_EQ(saved->found_in(saved->held, 1).front(), "");
}
#endif

#ifdef _WIN32
// Remove leftover change markers for manually deleted folders, even ones without an index row.
TEST(MetricCache, ALeftoverMarkOfAFolderRemovedByHandIsDropped) {
    const test::SavedScores scores;
    const auto& cache = scores.cache;
    const auto indexed = scores.save("a.mp4");
    ASSERT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 1U);
    const auto unindexed = cache / "v2" / "0000 made by another program";
    fs::copy(indexed, unindexed);
    {
        const HeldFile first(indexed / "context.json");
        ASSERT_TRUE(first.open());
        const HeldFile second(unindexed / "context.json");
        ASSERT_TRUE(second.open());
        saved_index::changed(std::vector<fs::path>{indexed, unindexed});
    }
    fs::remove_all(indexed);
    fs::remove_all(unindexed);

    const auto listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed.has_value());
    EXPECT_TRUE(listed->empty());
    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open(platform::path_text(saved_index::file(cache)).c_str(), &db), SQLITE_OK);
    sqlite3_stmt* rows = nullptr;
    ASSERT_EQ(sqlite3_prepare_v2(db, "SELECT count(*) FROM folder_state", -1, &rows, nullptr), SQLITE_OK);
    ASSERT_EQ(sqlite3_step(rows), SQLITE_ROW);
    const int marks = sqlite3_column_int(rows, 0);
    sqlite3_finalize(rows);
    sqlite3_close(db);
    EXPECT_EQ(marks, 0);
}
#endif

// #205. A previous process may already have recorded the reference fingerprint.
void check_saved_reference(bool missing) {
    SCOPED_TRACE(missing ? "non-object source" : "recorded source");
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    set_video_fingerprinter(nullptr);
    const auto saved = scores.save("t.mkv", "s.mkv");
    const auto identity_file = saved / "identity.json";
    if (missing) {
        const auto& cache = scores.cache;
        ASSERT_TRUE(saved_index::comparisons(cache).has_value());  // the index made
        test::edit_json(identity_file, [](json& identity) { identity["source"] = nullptr; });

        saved_index::changed(saved);
        EXPECT_FALSE(fs::exists(cache / "saved_results.stale"));
        const auto listed = saved_index::comparisons(cache);
        EXPECT_TRUE(listed && listed->size() == 1 && listed->front().source_identity.empty());

        // The reference not recorded: a copy of it is not known as it.
        copy_keeping_time(folder / "s.mkv", folder / "s copy.mkv");
        std::optional<CachedComparison> copied;
        EXPECT_NO_THROW(copied = scores.load("t.mkv", "s copy.mkv"));
        EXPECT_FALSE(copied.has_value());

        EXPECT_NO_THROW(scores.save("t.mkv", "s.mkv"));
        EXPECT_EQ(test::read_json(identity_file)["source"].value("path", std::string()),
                  file_identity(folder / "s.mkv"));
        return;
    }

    // As another process recorded it.
    ASSERT_EQ(test::read_json(identity_file)["source"]["path"], file_identity(folder / "s.mkv"));
    test::edit_json(identity_file,
                    [](json& identity) { identity["source"]["video"] = "recorded"; });

    int decoded = 0;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&decoded](const fs::path&, const CancelToken&) -> std::optional<std::string> {
        ++decoded;
        return std::string("decoded");
    });
    scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 0);
    EXPECT_EQ(test::read_json(identity_file)["source"]["video"], "recorded");

    // Another reference at that path since: worked out again.
    touch(folder / "s.mkv", std::string(6000, 'S'));
    scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 1);
}

TEST(MetricCache, SavingReusesOnlyAValidFingerprintOfTheCurrentReference) {
    check_saved_reference(false);
    check_saved_reference(true);
}

// Both browsing and lookup must reject malformed fields with no valid fallback.
TEST(MetricCache, ADamagedSavedFieldReadsAsSavedOrNotAtAll) {
    test::SavedScores scores;
    scores.request.recipe.leads.source = 36;
    scores.request.recipe.scale_direction = ScaleDirection::distorted_to_source;
    scores.result.leads.source = 36;
    scores.result.scale_direction = ScaleDirection::distorted_to_source;
    set_video_fingerprinter(nullptr);
    const auto saved = scores.save("t.mp4");
    const auto context = test::read_json(saved / "context.json");
    ASSERT_TRUE(context.at("recipe").contains("lead_frames"));
    // The comparison with its context.json changed by `damage` (told to the
    // index), as the list (then Saved Results) and a lookup read it.
    const auto read_with = [&](const std::function<void(json&)>& damage) {
        test::edit_json(saved / "context.json", [&](json& changed) {
            changed = context;
            damage(changed);
        });
        saved_index::changed(saved);
        const auto list = list_saved_comparisons(scores.cache);
        return std::pair{list.empty() ? std::nullopt : load_saved_comparison(list.front()),
                         scores.load("t.mp4")};
    };

    const auto [listed, found] = read_with([](json&) {});
    ASSERT_TRUE(listed && found);
    EXPECT_EQ(listed->first.leads.source, 36);
    EXPECT_EQ(listed->first.scale_direction, ScaleDirection::distorted_to_source);

    // (Each way a lead can be damaged: RunFile.ADamagedLeadIsRefusedNotReadAsNone, the same reader.)
    const auto [lead_listed, lead_found] = read_with([](json& changed) { changed["recipe"]["lead_frames"] = "36"; });
    EXPECT_FALSE(lead_listed);
    EXPECT_FALSE(lead_found);

    const auto [own_listed, own_found] = read_with([](json& changed) { changed["scale_direction"] = 5; });
    ASSERT_TRUE(own_listed && own_found);
    EXPECT_EQ(own_listed->first.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(own_found->first.scale_direction, ScaleDirection::distorted_to_source);
    const auto [both_listed, both_found] = read_with([](json& changed) {
        changed["scale_direction"] = 5;
        changed["recipe"]["scale_direction"] = "sideways";
    });
    EXPECT_FALSE(both_listed);
    EXPECT_FALSE(both_found);

    const auto [count_listed, count_found] = read_with([](json& changed) { changed["compared_frame_count"] = "72"; });
    EXPECT_FALSE(count_listed);
    EXPECT_FALSE(count_found);
}

// An invalid path field must not prevent a stream confirmation from being recorded.
TEST(MetricCache, AConfirmedFileIsRecordedBesideAPathThatIsNotAText) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    // The remux holds the reference's pictures and stream.
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([](const fs::path&, const CancelToken&) -> std::optional<std::string> {
        return "the reference's pictures";
    });
    set_stream_fingerprinter([](const fs::path&, int, const CancelToken&) -> std::optional<std::string> {
        return "the reference's stream";
    });
    const auto saved = scores.save("t.mkv", "s.mkv");
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    touch(folder / "remux.mp4", std::string(5100, 'm'));
    StreamReads whole{.whole = true};
    ASSERT_TRUE(scores.load("t.mkv", "remux.mp4", &whole));
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"]["path"] = 5; });

    EXPECT_NO_THROW(record_saved_files(cache, folder / "remux.mp4", folder / "t.mkv", scores.request.recipe));
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["confirmed"],
              json::array({file_identity(folder / "remux.mp4")}));
}

// A cancelled decode is retried. Concurrent readers share the successful retry.
TEST(MetricCache, AFingerprintBeingMadeIsWaitedForAndAStoppedOneIsNotKept) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    folder.write("s.mkv", "the reference");
    std::mutex mutex;
    std::condition_variable changed;
    int decoded = 0;
    bool release = false;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&](const fs::path&,
                                const CancelToken& cancel) -> std::optional<std::string> {
        std::unique_lock lock(mutex);
        ++decoded;
        changed.notify_all();
        changed.wait(lock, [&] { return release || cancel.cancelled(); });
        return cancel.cancelled() ? std::nullopt : std::optional<std::string>("made");
    });
    const auto decodes_reach = [&](int count) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(30), [&] { return decoded >= count; });
    };

    CancelToken stopped;
    std::thread first([&] { fingerprint_ahead(folder / "s.mkv", cache, stopped); });
    EXPECT_TRUE(decodes_reach(1));
    {
        const std::lock_guard lock(mutex);
        stopped.cancel();
    }
    changed.notify_all();
    first.join();

    // Not kept: made again, once for two asking.
    std::thread second([&] { fingerprint_ahead(folder / "s.mkv", cache, CancelToken()); });
    EXPECT_TRUE(decodes_reach(2));
    std::thread third([&] { fingerprint_ahead(folder / "s.mkv", cache, CancelToken()); });
    {
        const std::lock_guard lock(mutex);
        release = true;
    }
    changed.notify_all();
    second.join();
    third.join();
    EXPECT_EQ(decoded, 2);

    // The save records the one made, without decoding.
    const auto saved = scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 2);
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["video"], "made");
}

// A saved fingerprint can cancel a speculative decode already in flight.
TEST(MetricCache, AFingerprintAnEarlierRunSavedStopsTheOneMadeAhead) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    touch(folder / "scored before.mkv", std::string(5100, 'b'));
    touch(folder / "new.mkv", std::string(5200, 'n'));
    Strings made;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&made](const fs::path& file,
                                    const CancelToken& cancel) -> std::optional<std::string> {
        const auto name = platform::path_text(file.filename());
        // That of the one saved goes on until it is stopped (30 s at most).
        for (int i = 0; name == "scored before.mkv" && i < 30'000; ++i) {
            if (cancel.cancelled()) {
                return std::nullopt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        made.push_back(name);
        return "made";
    });
    const auto saved = scores.save("t.mkv", "s.mkv");
    // Another process's saved scores, of a file this one has not looked at.
    const auto theirs = folder / "theirs" / saved.parent_path().filename() / saved.filename();
    fs::create_directories(theirs.parent_path());
    fs::copy(saved, theirs, fs::copy_options::recursive);
    test::edit_json(theirs / "identity.json", [&folder](json& identity) {
        identity["source"]["path"] = file_identity(folder / "scored before.mkv");
    });

    made.clear();
    fingerprint_ahead(folder / "scored before.mkv", folder / "theirs", CancelToken());
    fingerprint_ahead(folder / "new.mkv", folder / "theirs", CancelToken());
    EXPECT_EQ(made, Strings{"new.mkv"});
}

// #136. Folder times track external changes. Our own changes should invalidate the listing immediately.
void check_listing_changes(bool rewrite) {
    SCOPED_TRACE(rewrite ? "identity rewritten in place" : "folder added or removed");
    test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto cache = scores.cache;
    const auto folder_of = [&](const std::string& name) {
        return recipe_directory(cache, folder / "s.mkv", folder / (name + " renamed.mkv"), scores.request.recipe);
    };
    if (!rewrite) {
        for (const std::string name : {"t", "u", "w"}) {
            folder.write(name + ".mkv", name);
            copy_keeping_time(folder / (name + ".mkv"), folder / (name + " renamed.mkv"));
        }
    }
    const auto t = scores.save("t.mkv", "s.mkv");
    if (rewrite) {
        copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
        ASSERT_EQ(folder_of("t"), t);
        const auto file_path = t / "identity.json";
        // Rewritten in place: not read again, so still found.
        const std::uintmax_t size = fs::file_size(file_path);
        {
            std::fstream file(file_path, std::ios::binary | std::ios::in | std::ios::out);
            file << std::string(size, ' ');  // the same size, nothing recorded
        }
        EXPECT_EQ(folder_of("t"), t);
        return;
    }
    const auto v2 = cache / "v2";
    // As another process would (saved here before the lookup, which takes
    // what this process saves).
    scores.cache = folder / "other process";
    const auto elsewhere = scores.save("u.mkv", "s.mkv");
    scores.cache = cache;
    ASSERT_EQ(folder_of("t"), t);
    const auto listed = fs::last_write_time(v2);

    // Saved by another process, the folder's time left: not listed again.
    const fs::path u = v2 / elsewhere.filename();
    fs::copy(elsewhere, u);
    fs::last_write_time(v2, listed);
    EXPECT_NE(folder_of("u"), u);
    // The folder's time changed: listed again, found.
    fs::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_EQ(folder_of("u"), u);

    // Saved by this process: found without a listing.
    const auto w = scores.save("w.mkv", "s.mkv");
    fs::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_EQ(folder_of("w"), w);

    // Deleted by another process, the folder's time left: not picked.
    fs::remove_all(t);
    fs::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_NE(folder_of("t"), t);
    EXPECT_FALSE(fs::exists(t));
}

TEST(MetricCache, ListingReusesUnchangedFoldersAndRecognizesSavesAndDeletes) {
    check_listing_changes(true);
    check_listing_changes(false);
}

// Match raw streams and remuxes by packet prefix, whole stream and frame rate.
std::optional<std::string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&) {
    std::ifstream in(file, std::ios::binary);
    std::string stream;
    std::getline(in, stream, '|');
    return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
}

TEST(MetricCache, ARemuxedTestStreamKeepsItsScores) {
    test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    touch(folder / "s.mkv", std::string(5000, 's'));
    // "<first packets>/<rest>|<container bytes>": the fake fingerprinter's
    // stream, which a remux keeps and its container's bytes do not.
    touch(folder / "t.mkv", "A/a|" + std::string(4000, 'k'));
    ComparisonRecipe& recipe = scores.request.recipe;
    recipe.test_rate = 24000.0 / 1001.0;
    int heads = 0;
    int wholes = 0;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&](const fs::path& file, int packets, const CancelToken& cancel) {
        ++(packets > 0 ? heads : wholes);
        return read_fixture_stream(file, packets, cancel);
    });
    const auto saved = scores.save("t.mkv", "s.mkv");
    // The save reads no stream: recorded after it, once.
    EXPECT_EQ(heads + wholes, 0);
    EXPECT_FALSE(test::read_json(saved / "identity.json")["distorted"].contains("stream"));
    EXPECT_TRUE(streams_wanted(cache, folder / "t.mkv"));
    const auto saved_time = fs::last_write_time(saved / "identity.json");
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(wholes, 2);  // the test video's and its reference's
    // As when the save and the record fall in one tick of the clock files
    // are stamped from (about 16 ms on Windows by default): the file's time
    // does not show the record.
    fs::last_write_time(saved / "identity.json", saved_time);
    EXPECT_FALSE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_FALSE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(wholes, 2);
    EXPECT_FALSE(streams_wanted(cache, folder / "never saved.mkv"));
    const auto identity = test::read_json(saved / "identity.json");
    EXPECT_EQ(identity["distorted"]["rate"], "23.98");
    EXPECT_EQ(identity["distorted"]["stream_head"], "A");
    EXPECT_EQ(identity["distorted"]["stream"], "A/a");
    EXPECT_EQ(identity["source"]["stream"], std::string(5000, 's'));
    EXPECT_EQ(identity["source"]["stream_format"], stream_fingerprint_format);
    ComparisonRecipe raw = recipe;
    raw.test_raw = true;
    EXPECT_FALSE(recipe.identity().contains("test_rate"));
    EXPECT_DOUBLE_EQ(raw.identity()["test_rate"].get<double>(), 23.976);
    std::vector<fs::path> announced;
    const auto load_as = [&](const ComparisonRecipe& asked, const std::string& test,
                             const std::string& reference = "s.mkv") {
        StreamReads whole{.whole = true,
                          .announce = [&announced](const fs::path& file) { announced.push_back(file); }};
        return load_result(cache, folder / reference, folder / test, asked, scores.request.metrics,
                           scores.request.metric_backends, {}, {}, &whole);
    };

    // The raw stream it was muxed from, given the same rate: its scores. Not
    // by a lookup that may not read whole streams, nor by saving or clearing
    // (recipe_directory without StreamReads): they read no whole stream, and
    // say one was wanted. Not by a lookup cancelled, which reads nothing.
    touch(folder / "t.265", "A/a|" + std::string(3900, 'r'));
    StreamReads no_whole;
    const int wholes_before = wholes;
    EXPECT_FALSE(load_result(cache, folder / "s.mkv", folder / "t.265", raw, scores.request.metrics,
                             scores.request.metric_backends, {}, {}, &no_whole));
    EXPECT_NE(recipe_directory(cache, folder / "s.mkv", folder / "t.265", raw), saved);
    EXPECT_EQ(wholes, wholes_before);
    EXPECT_TRUE(no_whole.whole_wanted);
    {
        StreamReads stopped{.whole = true};
        stopped.cancel.cancel();
        const int before = heads + wholes;
        EXPECT_FALSE(load_result(cache, folder / "s.mkv", folder / "t.265", raw, scores.request.metrics,
                                 scores.request.metric_backends, {}, {}, &stopped));
        EXPECT_EQ(heads + wholes, before);
        EXPECT_FALSE(stopped.whole_wanted);
    }
    const auto found = load_as(raw, "t.265");
    ASSERT_TRUE(found);
    EXPECT_EQ(found->first.metric_results.keys().size(), scores.request.metrics.size());
    EXPECT_EQ(found->first.distorted, folder / "t.265");
    EXPECT_EQ(announced, std::vector<fs::path>{folder / "t.265"});
    EXPECT_EQ(wholes, wholes_before + 1);
    // Read once: a save of it now finds the folder without reading.
    EXPECT_EQ(recipe_directory(cache, folder / "s.mkv", folder / "t.265", raw), saved);
    EXPECT_EQ(wholes, wholes_before + 1);
    // Read at another rate: another comparison, and nothing read to know it.
    ComparisonRecipe at_25 = raw;
    at_25.test_rate = 25.0;
    int read = heads + wholes;
    EXPECT_FALSE(load_as(at_25, "t.265"));
    EXPECT_EQ(heads + wholes, read);

    // Re-encoded in its later scenes only: the same first packets, another
    // stream. Another encode: told apart by its first packets alone.
    touch(folder / "zoned.mkv", "A/b|" + std::string(4000, 'z'));
    EXPECT_FALSE(load_as(recipe, "zoned.mkv"));
    touch(folder / "other.mkv", "B/b|" + std::string(4000, 'o'));
    read = wholes;
    EXPECT_FALSE(load_as(recipe, "other.mkv"));
    EXPECT_EQ(wholes, read);

    // The same stream against another reference: not this comparison's.
    touch(folder / "other reference.mkv", std::string(5100, 'x'));
    touch(folder / "t.mp4", "A/a|" + std::string(4100, 'p'));
    EXPECT_FALSE(load_as(recipe, "t.mp4", "other reference.mkv"));
    EXPECT_TRUE(load_as(recipe, "t.mp4"));

    // Saved by an older version: no identity.json, so no stream. Found by
    // its path, its files are recorded (record_saved_files) without one,
    // and its stream is wanted until read: then a remux of it is found too.
    touch(folder / "old.mkv", "O/o|" + std::string(4200, 'k'));
    const auto old_saved = scores.save("old.mkv", "s.mkv");
    fs::remove(old_saved / "identity.json");
    EXPECT_FALSE(streams_wanted(cache, folder / "old.mkv"));  // nothing recorded of it yet
    ASSERT_TRUE(load_as(recipe, "old.mkv"));
    record_saved_files(cache, folder / "s.mkv", folder / "old.mkv", recipe);
    EXPECT_TRUE(streams_wanted(cache, folder / "old.mkv"));
    touch(folder / "old.mp4", "O/o|" + std::string(4300, 'p'));
    EXPECT_FALSE(load_as(recipe, "old.mp4"));  // its remux, before the stream is read
    EXPECT_TRUE(record_streams(cache, folder / "old.mkv"));
    EXPECT_FALSE(streams_wanted(cache, folder / "old.mkv"));
    EXPECT_TRUE(load_as(recipe, "old.mp4"));
}

// Count full stream reads. Empty means no coded stream, nullopt means a read failure.
struct StreamsSaved : test::SavedScores {
    StreamsSaved() : SavedScores({"psnr"}) {
        set_stream_fingerprinter([this](const fs::path& file, int packets,
                                        const CancelToken&) -> std::optional<std::string> {
            const auto name = platform::path_text(file.filename());
            if (packets == 0) {
                ++reads[name];
            }
            if (name == "broken.mkv") {
                return std::nullopt;
            }
            return name.ends_with(".y4m") ? std::string() : name;
        });
    }
    ~StreamsSaved() { set_stream_fingerprinter(nullptr); }
    StreamsSaved(const StreamsSaved&) = delete;
    StreamsSaved& operator=(const StreamsSaved&) = delete;

    fs::path store(const std::string& source, const std::string& distorted) {
        if (!fs::exists(folder / source)) {
            touch(folder / source, std::string(5000 + source.size(), 's'));
        }
        touch(folder / distorted, std::string(4000 + distorted.size(), 't'));
        return save(distorted, source);
    }
    static json identity_of(const fs::path& directory) { return test::read_json(directory / "identity.json"); }
    std::map<std::string, int> reads;
};

TEST(MetricCache, StreamReadsSkipKnownMissingAndFailedInputs) {
    {
        SCOPED_TRACE("another process recorded the reference");
        StreamsSaved saved;
        const auto first = saved.store("s.mkv", "t1.mkv");
        test::edit_json(first / "identity.json", [](json& identity) {
            identity["source"]["stream"] = "recorded elsewhere";
            identity["source"]["stream_format"] = stream_fingerprint_format;
        });
        const auto second = saved.store("s.mkv", "t2.mkv");
        EXPECT_TRUE(record_streams(saved.cache, saved.folder / "t2.mkv"));
        EXPECT_EQ(StreamsSaved::identity_of(second)["source"]["stream"], "recorded elsewhere");
        EXPECT_EQ(saved.reads["s.mkv"], 0);
        EXPECT_EQ(saved.reads["t2.mkv"], 1);
    }
    StreamsSaved saved;
    for (const auto& [reference, test] : {std::pair{"raw.y4m", "raw test.y4m"}, {"broken.mkv", "t4.mkv"}}) {
        SCOPED_TRACE(reference);
        const auto directory = saved.store(reference, test);
        EXPECT_TRUE(record_streams(saved.cache, saved.folder / test));
        if (std::string_view(reference) == "raw.y4m") {
            const auto identity = StreamsSaved::identity_of(directory);
            EXPECT_EQ(identity.at("source").at("stream"), "");
            EXPECT_EQ(identity.at("distorted").at("stream"), "");
        }
        EXPECT_FALSE(streams_wanted(saved.cache, saved.folder / test));
        EXPECT_FALSE(record_streams(saved.cache, saved.folder / test));
    }
    EXPECT_EQ(saved.reads["broken.mkv"], 1);
}

// A confirmation is valid only against the stream it was checked with.
TEST(MetricCache, ConfirmationsGoWithTheStreamTheyWereMadeAgainst) {
    StreamsSaved saved;
    const fs::path folder = saved.store("s.mkv", "t.mkv");
    const auto confirm = [&](const std::optional<std::string>& stream) {
        test::edit_json(folder / "identity.json", [&](json& identity) {
            identity["distorted"]["confirmed"] = json::array({file_identity(saved.folder / "s.mkv")});
            if (stream) {
                identity["distorted"]["stream"] = *stream;
                identity["distorted"]["stream_head"] = *stream;
                identity["distorted"]["stream_format"] = stream_fingerprint_format;
            }
        });
        cache_parts::recorded_changed(folder);  // read again
    };
    confirm(std::nullopt);
    ASSERT_TRUE(record_streams(saved.cache, saved.folder / "t.mkv"));
    EXPECT_FALSE(StreamsSaved::identity_of(folder)["distorted"].contains("confirmed"));
    // Another stream recorded by a save (a metric added): the same.
    confirm(std::string("an older stream"));
    saved.save("t.mkv", "s.mkv", "t");
    EXPECT_EQ(StreamsSaved::identity_of(folder)["distorted"]["stream"], "t.mkv");
    EXPECT_FALSE(StreamsSaved::identity_of(folder)["distorted"].contains("confirmed"));
}

// Prior to v3.2 a cover image could be recorded as the video stream.
TEST(MetricCache, AStreamThatMayBeACoversIsNotTrusted) {
    StreamsSaved saved;
    const fs::path folder = saved.store("s.mkv", "a.mp4");
    const fs::path other = saved.folder / "b.mp4";
    touch(other, std::string(3000, 'b'));
    const auto finds_other = [&](const std::string& codec, const std::string& stream) {
        test::edit_json(folder / "context.json",
                        [&codec](json& context) { context["distorted_info"]["codec_name"] = codec; });
        test::edit_json(folder / "identity.json", [&](json& identity) {
            identity["distorted"].update({{"stream", stream},
                                          {"stream_head", stream},
                                          {"stream_format", stream_fingerprint_format},
                                          {"confirmed", {file_identity(other)}}});
        });
        cache_parts::recorded_changed(folder);  // read again
        return recipe_directory(saved.cache, saved.folder / "s.mkv", other, saved.request.recipe) == folder;
    };
    VideoInfo info = video_info_from_dict(test::read_json(folder / "context.json")["distorted_info"]);
    info.codec_name = "av1";
    EXPECT_FALSE(finds_other("av1", stream_fingerprint_of(std::string(digest_of_nothing), info, 0)));
    EXPECT_TRUE(finds_other("av1", "a stream of its own"));
    EXPECT_TRUE(finds_other("hevc", "a stream"));
    EXPECT_FALSE(finds_other("wmv2", "a stream"));
    ASSERT_TRUE(record_streams(saved.cache, saved.folder / "a.mp4"));
    const auto again = StreamsSaved::identity_of(folder)["distorted"];
    EXPECT_EQ(again["stream"], "a.mp4");
    EXPECT_FALSE(again.contains("confirmed"));
    EXPECT_FALSE(streams_wanted(saved.cache, saved.folder / "a.mp4"));  // trusted from now on
}

#ifdef _WIN32
// The codec in context.json is needed to rule out a cover image.
TEST(MetricCache, AStreamIsKeptWhileItsContextCannotBeRead) {
    StreamsSaved saved;
    const fs::path folder = saved.store("s.mkv", "a.mp4");
    test::edit_json(folder / "identity.json", [](json& identity) {
        identity["distorted"].update(
            {{"stream", "a stream"}, {"stream_head", "a stream"}, {"stream_format", stream_fingerprint_format}});
    });
    const auto identity = StreamsSaved::identity_of(folder);
    HeldFile held(folder / "context.json");
    ASSERT_TRUE(held.open());
    cache_parts::FolderEdit edit(folder);
    cache_parts::record_identity(edit, folder, saved.folder / "s.mkv", saved.folder / "a.mp4", saved.request.recipe,
                                 false);
    cache_parts::note_confirmed(folder, cache_parts::VideoSide::test, "another path");
    EXPECT_FALSE(cache_parts::record_confirmed(folder));
    EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, folder, saved.folder / "s.mkv", std::nullopt),
                 std::runtime_error);
    held.release();
    EXPECT_EQ(StreamsSaved::identity_of(folder), identity);
}
#endif

TEST(MetricCache, MovedPathsKeepWhatThisVersionDoesNotKnow) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto saved = scores.save("t.mkv", "s.mkv");
    for (const char* file : {"identity.json", "context.json"}) {
        test::edit_json(saved / file, [](json& data) { data["later"] = {1, nullptr}; });
    }
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"]["later"] = "kept"; });
    json identity = test::read_json(saved / "identity.json");
    json context = test::read_json(saved / "context.json");
    const fs::path moved = folder.write("moved.mkv", "s.mkv");

    cache_parts::FolderEdit edit(saved);
    cache_parts::rewrite_saved_paths(edit, saved, moved, std::nullopt);

    identity["source"]["path"] = file_identity(moved);
    context["source"] = context["source_info"]["path"] = platform::path_text(moved);
    EXPECT_EQ(test::read_json(saved / "identity.json"), identity);
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
}

// Match the visible stream only, excluding covers and packets before the edit-list start.
void check_remux_lookup(bool initially_enabled) {
    SCOPED_TRACE(initially_enabled ? "legacy stream format" : "recognition toggled");
    test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    touch(folder / "s.mkv", std::string(5000, 's'));
    touch(folder / "t.mkv", "A/a|" + std::string(4000, 'k'));
    touch(folder / "t.mp4", "A/a|" + std::string(4100, 'p'));
    scores.request.recipe.test_rate = 24.0;
    const test::FingerprintersOff off_at_the_end;
    if (initially_enabled) set_stream_fingerprinter(read_fixture_stream);
    const auto saved = scores.save("t.mkv", "s.mkv");
    const auto load = [&] {
        StreamReads whole{.whole = true};
        return scores.load("t.mp4", "s.mkv", &whole);
    };
    if (!initially_enabled) {
        set_stream_fingerprinter(nullptr);
        EXPECT_FALSE(record_streams(cache, folder / "t.mkv"));
        set_stream_fingerprinter(read_fixture_stream);
        EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
        EXPECT_TRUE(load());
        set_stream_fingerprinter(nullptr);
        EXPECT_FALSE(load());
        return;
    }

    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(test::read_json(saved / "identity.json")["distorted"]["stream_format"], stream_fingerprint_format);
    EXPECT_TRUE(load());

    test::edit_json(saved / "identity.json", [](json& identity) {
        identity["distorted"].erase("stream_format");  // as recorded before
    });
    // Read again as a record of an earlier version is: its folder's time
    // changed (a lookup that would take it reads it again where it did: as_read).
    change_time(saved, std::chrono::seconds(2));
    EXPECT_FALSE(load());
    EXPECT_TRUE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_TRUE(load());
}

void check_stream_command() {
    SCOPED_TRACE("H.264 stream selection");
    const Strings command = stream_fingerprint_command("t.mp4", "h264", "ffmpeg", 0);
    const auto bsf = std::find(command.begin(), command.end(), "-bsf:v");
    ASSERT_NE(bsf, command.end());
    ASSERT_NE(bsf + 1, command.end());
    EXPECT_NE(std::find(command.begin(), command.end(), "0:V:0"), command.end());  // never a cover
    EXPECT_EQ(*(bsf + 1), "noise=drop=lt(pts\\,0)*gt(pts\\,nopts),h264_mp4toannexb,filter_units=pass_types=1-5");
}

TEST(MetricCache, RemuxLookupRequiresCurrentFingerprintsAndEnabledRecognition) {
    check_stream_command();
    check_remux_lookup(true);
    check_remux_lookup(false);
}

// Identical packets can decode differently when the container changes colour or geometry.
TEST(MetricCache, StreamIdentityFollowsEffectiveColourSizeAndShape) {
    const auto fingerprint = [](const VideoInfo& video) { return stream_fingerprint_of(std::string(64, 'a'), video, 0); };
    VideoInfo untagged;
    untagged.codec_name = "h264";
    untagged.pix_fmt = "yuv420p";
    const auto tagged = [&](const char* tag) {
        auto video = untagged;
        video.color_space = video.color_primaries = video.color_transfer = tag;
        return video;
    };
    const auto bt709 = tagged("bt709");
    auto limited = bt709;
    limited.color_range = "tv";
    EXPECT_NE(fingerprint(tagged("smpte170m")), fingerprint(bt709));
    EXPECT_NE(fingerprint(untagged), fingerprint(bt709));
    EXPECT_EQ(fingerprint(limited), fingerprint(bt709));

    auto full = untagged;
    full.width = 1920;
    full.height = 1080;
    auto cropped = full;
    cropped.width = 1904;
    auto anamorphic = full;
    anamorphic.sar = "4:3";
    auto unstated = full;
    unstated.sar = "0:1";
    EXPECT_NE(fingerprint(cropped), fingerprint(full));
    EXPECT_NE(fingerprint(anamorphic), fingerprint(full));
    EXPECT_EQ(fingerprint(unstated), fingerprint(full));
}

// Distinguish unread frame types, unknown types and legacy records without an identity.
TEST(MetricCache, BitrateIsSavedByContent) {
    const test::Folder folder;
    const auto cache = folder / "cache";
    SavedBitrate bitrate;
    bitrate.info.path = folder / "a.mkv";
    bitrate.info.codec_name = "h264";
    bitrate.info.width = 1920;
    bitrate.info.height = 1080;
    bitrate.info.fps = 24.0;
    bitrate.info.duration = 0.125;
    bitrate.data = bitrate_data(bitrate.info.path, {0.0, 1 / 24.0, 2 / 24.0}, {1 / 24.0, 1 / 24.0, 1 / 24.0},
                                {90000, 1200, 3400000000LL}, {true, false, false});
    bitrate.frame_types = std::vector<std::uint8_t>{1, 2, 3};
    save_bitrate(cache, "content", bitrate);
    EXPECT_FALSE(saved_bitrate_of_file(cache, "other", folder / "a.mkv"));
    EXPECT_FALSE(saved_bitrate_of_file(cache, "", folder / "a.mkv"));

    const auto moved = saved_bitrate_of_file(cache, "content", folder / "moved.mkv");
    ASSERT_TRUE(moved);
    EXPECT_EQ(moved->info.path, folder / "moved.mkv");
    EXPECT_EQ(moved->info.codec_name, "h264");
    EXPECT_EQ(moved->data.times, bitrate.data.times);
    EXPECT_EQ(moved->data.sizes, bitrate.data.sizes);
    EXPECT_EQ(moved->data.keyframes, bitrate.data.keyframes);
    EXPECT_EQ(moved->frame_types, bitrate.frame_types);

    bitrate.frame_types = std::nullopt;  // the command line's
    save_bitrate(cache, "unread", bitrate);
    bitrate.frame_types = std::vector<std::uint8_t>{};  // read, not known
    save_bitrate(cache, "unknown", bitrate);
    EXPECT_FALSE(saved_bitrate_of_file(cache, "unread", folder / "a.mkv")->frame_types);
    EXPECT_EQ(saved_bitrate_of_file(cache, "unknown", folder / "a.mkv")->frame_types, std::vector<std::uint8_t>{});
    // #205: saved as "read, not known" before a reading cut short was told
    // apart from one read whole (no frame_types_whole): read again.
    std::map<std::string, NpyArray> earlier = *read_npz(bitrate_store_folder(cache) / "unknown.npz");
    json metadata = json::parse(*npy_text_value(earlier.at("metadata")));
    metadata.erase("frame_types_whole");
    metadata.erase("identity");  // nor the file's size and time
    earlier["metadata"] = npy_text(metadata.dump());
    const std::string bytes = npz_bytes({earlier.begin(), earlier.end()});
    std::ofstream(bitrate_store_folder(cache) / "earlier.npz", std::ios::binary) << bytes;
    const auto unsure = saved_bitrate_of_file(cache, "earlier", folder / "a.mkv");
    ASSERT_TRUE(unsure);
    EXPECT_FALSE(unsure->frame_types);
    EXPECT_EQ(unsure->data.sizes, bitrate.data.sizes);  // its packets still taken

    // A file there now, found by its sampled hash, is the one read only with
    // the size and time saved (moved, or copied keeping its time): a file
    // changed between the hash's samples keeps the hash, not its time.
    touch(folder / "b.mkv", "b");
    bitrate.info.path = folder / "b.mkv";
    save_bitrate(cache, "b's", bitrate);
    copy_keeping_time(folder / "b.mkv", folder / "b moved.mkv");
    EXPECT_TRUE(saved_bitrate_of_file(cache, "b's", folder / "b moved.mkv"));
    fs::last_write_time(folder / "b moved.mkv", fs::last_write_time(folder / "b.mkv") + std::chrono::hours(1));
    EXPECT_FALSE(saved_bitrate_of_file(cache, "b's", folder / "b moved.mkv"));
    // Saved without them (an older version): read again from a file there.
    EXPECT_FALSE(saved_bitrate_of_file(cache, "earlier", folder / "b.mkv"));

    EXPECT_GT(cache_summary(cache).bytes, 0U);
    clear_saved_results(cache);  // as Settings clears: the bitrate too
    EXPECT_FALSE(fs::exists(bitrate_store_folder(cache)));
    EXPECT_EQ(cache_summary(cache).bytes, 0U);
}

// The Bitrate tab reads the current file. A comparison export needs the file as scored.
TEST(MetricCache, AComparisonsSavedBitrateIsOfItsOwnFile) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto saved = scores.save("t.mp4");
    const std::string hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = folder / "t.mp4";
    bitrate.data = bitrate_data(bitrate.info.path, {0.0}, {1 / 24.0}, {1000}, {true});
    save_bitrate(cache, hash, bitrate);
    const auto exported = [&] {
        return load_saved_bitrate(cache, hash, folder / "t.mp4", saved_video_identity(saved, false).files, true);
    };
    // Another encode under its name since: the comparison's reading still.
    change_time(folder / "t.mp4", std::chrono::hours(1));
    EXPECT_TRUE(exported());
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash, folder / "t.mp4"));  // the Bitrate tab reads the new one
    EXPECT_TRUE(saved_bitrate_stats(cache, saved, false));
    // A reading saved from that other file (the same samples): not the
    // comparison's.
    bitrate.data.sizes = {2000};
    save_bitrate(cache, hash, bitrate);
    EXPECT_FALSE(exported());
    EXPECT_FALSE(saved_bitrate_stats(cache, saved, false));

    // That file confirmed since by its stream to be the one scored (a copy
    // with another time): its reading is the comparison's, and the file at the
    // path is its own for an export.
    test::edit_json(saved / "identity.json", [&folder](json& identity) {
        identity["distorted"]["confirmed"] = json::array({file_identity(folder / "t.mp4")});
    });
    EXPECT_TRUE(saved_file_at(saved, false, folder / "t.mp4"));
    EXPECT_TRUE(exported());
}

TEST(MetricCache, AScoreKeepsTheBuildThatMadeIt) {
    test::SavedScores scores({"vmaf", "psnr"});
    ComparisonResult& result = scores.result;
    ASSERT_TRUE(result.metric_results.frame("vmaf"));
    FrameMetricResult vmaf = *result.metric_results.frame("vmaf");
    vmaf.provenance.made_by = "2.3 (0123456789ab)";
    vmaf.provenance.implementation_build = "9.1-full_build-www.gyan.dev";  // and FFmpeg's
    result.metric_results.add(vmaf);
    scores.save("t.mp4");
    const auto loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(loaded->first.metric_results.frame("vmaf")->provenance.made_by, "2.3 (0123456789ab)");
    result = loaded->first;
    scores.save("t.mp4");
    const auto again = scores.load("t.mp4");
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(again->first.metric_results.frame("vmaf")->provenance.made_by, "2.3 (0123456789ab)");
    EXPECT_EQ(again->first.metric_results.frame("vmaf")->provenance.implementation_build,
              "9.1-full_build-www.gyan.dev");
    for (const std::string& key : result.metric_results.keys()) {
        if (key != "vmaf" && again->first.metric_results.frame(key)) {
            // Saved before builds were kept: read as none
            EXPECT_EQ(again->first.metric_results.frame(key)->provenance.made_by, "") << key;
            EXPECT_EQ(again->first.metric_results.frame(key)->provenance.implementation_build, "") << key;
        }
    }
}

// Earlier builds lacked a decoder mark for MPEG-2/4 and lossless H.264.
void check_decoder_mark(bool h264) {
    SCOPED_TRACE(h264 ? "H.264 profile" : "MPEG codec");
    test::SavedScores scores({"vmaf", "cvvdp"});
    auto& video = scores.result.distorted_info;
    if (h264) video.codec_name = "h264";
    const auto loaded_after = [&](const std::string& saved_as, const std::optional<std::string>& now,
                                  const std::string& read_now = "") {
        if (h264) {
            scores.request.recipe.distorted_profile = read_now;
            video.profile = saved_as;
        } else {
            video.codec_name = saved_as;
        }
        test::edit_json(scores.save("t.mp4") / "context.json", [&](json& context) {
            auto& info = context["distorted_info"];
            const char* field = h264 ? "profile" : "codec_name";
            if (now) info[field] = *now;
            else info.erase(field);
        });
        return metric_count(scores.load("t.mp4"));
    };
    const auto all = scores.request.metrics.size();
    if (h264) {
        EXPECT_EQ(loaded_after("High", "High"), all);
        EXPECT_EQ(loaded_after("High", "High 4:4:4 Predictive"), 0U);  // saved as by a build without the mark
        EXPECT_EQ(loaded_after("High", std::nullopt), 0U);
        EXPECT_EQ(loaded_after("High", std::nullopt, "High 10"), all);  // a context of before v2.1
        EXPECT_EQ(loaded_after("High", std::nullopt, "High 4:4:4 Predictive"), 0U);
        EXPECT_EQ(loaded_after("High 4:4:4 Predictive", "High 4:4:4 Predictive"), all);
    } else {
        EXPECT_EQ(loaded_after("hevc", "hevc"), all);
        EXPECT_EQ(loaded_after("hevc", "mpeg2video"), 0U);
        EXPECT_EQ(loaded_after("mpeg2video", "mpeg2video"), all);
        EXPECT_EQ(loaded_after("hevc", "mpeg4"), 0U);
    }
}

TEST(MetricCache, LegacyScoresMustMatchTheCurrentDecoder) {
    check_decoder_mark(false);
    check_decoder_mark(true);
}

// Older black-bar rules remain valid until a new result replaces the crop.
TEST(MetricCache, ScoresOfAnOlderBlackBarRuleAreReadAsSaved) {
    test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    AnalysisRequest& request = scores.request;
    request.recipe.crop_mode = CropMode::automatic;
    const std::vector<MetricRequestSpec> every_metric = request.metrics;
    const auto [width, height] = scores.result.source_info.frame_size();
    const CropBox letterbox{width, height - 40, 0, 20};
    // Saved with `crop` by `rule` (nothing: rule 1, which wrote none)
    const auto store = [&](const std::optional<CropBox>& crop, std::optional<int> rule,
                           const std::vector<MetricRequestSpec>& metrics) {
        scores.result.source_crop = crop;
        request.metrics = metrics;
        const auto directory = scores.save("t.mp4");
        request.metrics = every_metric;
        test::edit_json(directory / "context.json", [&rule](json& context) {
            if (rule) {
                context["black_bars_rule"] = *rule;
            } else {
                context.erase("black_bars_rule");
            }
        });
    };
    const auto loaded = [&] {
        const auto found = scores.load("t.mp4");
        return found ? found->first.metric_results.keys().size() : 0;
    };
    const auto metrics = another_display();
    const auto other_displays = [&] {
        const auto listed = lookup_with_displays(scores.cache, scores.folder / "s.mp4", scores.folder / "t.mp4",
                                                 {request.recipe, metrics, {}});
        return listed ? listed->scores.size() : 0U;
    };
    const std::size_t all = every_metric.size();
    for (const std::optional<int> rule : {std::optional<int>(), std::optional<int>(2)}) {
        store(letterbox, rule, every_metric);
        EXPECT_EQ(loaded(), all);
        EXPECT_EQ(other_displays(), 1U);
    }
    // One metric saved again with the same crops: the others' files stay
    store(letterbox, black_bars_rule_version, {request.metrics.front()});
    EXPECT_EQ(loaded(), all);
    // With other crops: the others' files go
    store(std::nullopt, black_bars_rule_version, {request.metrics.front()});
    EXPECT_EQ(loaded(), 1U);
}

// Outside Windows only marked AV1 grain scores are reusable. Keep the write-heavy cases separate.
class Av1GrainMark : public ::testing::Test, protected StoredPair {
protected:
    Av1GrainMark() {
        std::erase_if(request.metrics, [](const auto& spec) { return spec.key != "vmaf" && spec.key != "cvvdp"; });
    }

    // The result with its test video `codec`, its grain `grain` (nothing: not
    // known) scored with it unless `without`, and every score marked `mark`.
    ComparisonResult marked_result(const std::string& codec, std::optional<unsigned> grain, bool without,
                                 std::optional<bool> mark) const {
        auto result = made;
        result.distorted_info.codec_name = codec;
        result.distorted_info.film_grain = grain;
        if (without) {
            result.distorted_info.with_film_grain = false;
        }
        MetricResultSet scores;
        for (const std::string& key : result.metric_results.keys()) {
            if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
                FrameMetricResult copy = *frame;
                copy.av1_grain_dav1d = mark;
                scores.add(std::move(copy));
            } else {
                SequenceMetricResult copy = *result.metric_results.sequence(key);
                copy.av1_grain_dav1d = mark;
                scores.add(std::move(copy));
            }
        }
        result.metric_results = std::move(scores);
        return result;
    }
    fs::path store(const ComparisonResult& result) const { return save("cache", request.recipe, result); }

    std::size_t loaded() const { return metric_count(load("cache", request.recipe)); }

    static json metadata(const fs::path& file) {
        return json::parse(npy_text_value(read_npz(file).value().at("metadata")).value());
    }
    // Whether each saved file has the mark, and how many scores load.
    std::pair<bool, std::size_t> saved(const ComparisonResult& result) const {
        fs::remove_all(folder / "cache");
        const auto directory = store(result);
        std::set<bool> marked;
        for (const auto& file : npz_files(directory)) {
            marked.insert(metadata(file).value("av1_grain_dav1d", 0) == 1);
        }
        const auto loaded = load("cache", request.recipe);
        if (loaded) {
            for (const std::string& key : loaded->first.metric_results.keys()) {
                const FrameMetricResult* frame = loaded->first.metric_results.frame(key);
                EXPECT_EQ(frame ? frame->av1_grain_dav1d : loaded->first.metric_results.sequence(key)->av1_grain_dav1d,
                          std::optional(marked.contains(true))) << key;
            }
        }
        EXPECT_EQ(marked.size(), 1u);
        return {marked.contains(true), metric_count(loaded)};
    }

#ifdef _WIN32
    static constexpr bool marks_count = false;
#else
    static constexpr bool marks_count = true;
#endif
    static constexpr unsigned av1 = film_grain_av1;
};

TEST_F(Av1GrainMark, ThoseThisRunMadeAreMarkedAsThePairSays) {
    ASSERT_EQ(request.metrics.size(), 2u);
    const std::size_t all = request.metrics.size();
    EXPECT_EQ(saved(marked_result("av1", av1, false, std::nullopt)), std::pair(true, all));
    EXPECT_EQ(saved(marked_result("av1", av1, true, std::nullopt)), std::pair(false, all));  // left out: its own identity
    EXPECT_EQ(saved(marked_result("av1", 0u, false, std::nullopt)), std::pair(false, all));   // no grain
    EXPECT_EQ(saved(marked_result("hevc", std::nullopt, false, std::nullopt)), std::pair(false, all));
    EXPECT_EQ(saved(marked_result("av2", unsigned(film_grain_av2), false, std::nullopt)), std::pair(false, all));  // other grain
    // Grain not known (a scan that failed): decoded as dav1d decodes it, so
    // marked and taken.
    EXPECT_EQ(saved(marked_result("av1", std::nullopt, false, std::nullopt)), std::pair(true, all));
}

TEST_F(Av1GrainMark, KeptOnesStayAsSavedAndNeverUnmarkASavedOne) {
    const std::size_t all = request.metrics.size();
    // Kept from an earlier result: as it was saved.
    EXPECT_EQ(saved(marked_result("av1", av1, false, false)), std::pair(false, marks_count ? 0 : all));
    EXPECT_EQ(saved(marked_result("av1", std::nullopt, false, true)), std::pair(true, all));
    // A run file's scores (unmarked) stored again over the marked ones: the
    // saved ones keep their mark, and still load everywhere; over unusable
    // ones they are written.
    saved(marked_result("av1", av1, false, std::nullopt));
    const auto again = store(marked_result("av1", av1, false, false));
    const auto files = npz_files(again);
    ASSERT_EQ(files.size(), all);
    for (const auto& file : files) {
        EXPECT_EQ(metadata(file).value("av1_grain_dav1d", 0), 1) << file;
    }
    EXPECT_EQ(loaded(), all);

    // A broken older file must be replaced even when the replacement lacks a grain mark.
    for (const auto& file : files) {
        auto arrays = read_npz(file).value();
        auto fields = json::parse(npy_text_value(arrays.at("metadata")).value());
        fields["format_version"] = -1;
        arrays["metadata"] = npy_text(fields.dump());
        touch(file, npz_bytes({arrays.begin(), arrays.end()}));
    }
    store(marked_result("av1", av1, false, false));
    for (const auto& file : npz_files(again)) {
        const auto fields = metadata(file);
        EXPECT_NE(fields.value("format_version", -1.0), -1.0) << file;
        EXPECT_FALSE(fields.contains("av1_grain_dav1d")) << file;
    }
}

TEST_F(Av1GrainMark, OnlyMarkedOnesCountOutsideWindows) {
    const std::size_t all = request.metrics.size();
    // A context saved before 2.3 (no film grain written) asks for the mark
    // outside Windows: the same unmarked scores no longer load there.
    const auto directory = store(marked_result("hevc", std::nullopt, false, std::nullopt));
    test::edit_json(directory / "context.json",
                    [](json& context) { context["distorted_info"]["codec_name"] = "av1"; });
    EXPECT_EQ(loaded(), marks_count ? 0 : all);
    // An AV1 video's grain in another shape: not known either. A video with no codec named makes the context unreadable
    // on every system (video_info_from_dict): nothing loads.
    for (const auto& [change, expected] :
         std::vector<std::pair<std::function<void(json&)>, std::size_t>>{
             {[](json& info) { info["film_grain"] = "av1"; }, marks_count ? 0 : all},
             {[](json& info) { info.erase("codec_name"); }, 0}}) {
        test::edit_json(directory / "context.json",
                        [&change](json& context) { change(context["distorted_info"]); });
        EXPECT_EQ(loaded(), expected);
    }

    // A run's scores kept for its next run: outside Windows not a run file's
    // (unmarked) of such a pair; this session's (nothing) and marked ones are.
    const auto kept = [&](const ComparisonResult& result) {
        return reusable_keys(result, request.metrics, request.metric_backends,
                             [](const std::string&) { return true; }, {})
            .size();
    };
    const std::size_t keepable = kept(marked_result("hevc", std::nullopt, false, false));
    ASSERT_GT(keepable, 0u);
    EXPECT_EQ(kept(marked_result("av1", av1, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(marked_result("av1", std::nullopt, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(marked_result("av1", av1, false, std::nullopt)), keepable);
    EXPECT_EQ(kept(marked_result("av1", av1, false, true)), keepable);
}

TEST(MetricCache, AnswersAsThePythonApp) {
    const auto& reference = legacy_fixture();
    for (const json& item : reference.at("answers")) {
        VmafOptions options;
        const VshipBuild build = vship_build_from(item.value("vship_build", std::string("vship-fast")));
        options.devices.set("ssimulacra2", device_of_build(build));
        const AnalysisRequest request =
            analysis_request(options, {"ssimulacra2", "xpsnr", "vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        std::vector<ColourTags> infos;
        for (const json& info : item.at("infos")) {
            infos.push_back({info.at("pix_fmt"), info.at("color_transfer"), {}, {}, {}, 0});  // no siting, matrix, range
        }
        EXPECT_EQ(answers(*request.metric(item.at("key")), test::provenance_from(item.at("provenance")), infos, false),
                  item.at("answers").get<bool>())
            << item.dump();
    }
    for (const json& item : reference.at("made_as_chosen")) {
        const bool can = item.at("gpu_can_score");
        MetricProvenance made;
        made.compute_backend = item.at("produced");
        EXPECT_EQ(made_as_chosen(item.at("key"), device_or_none(item.at("choice")), made,
                                 [can](const std::string&) { return can; }),
                  item.at("counts").get<bool>())
            << item.dump();
    }
    MetricProvenance legacy;
    legacy.compute_backend = "unknown";
    const auto unexpected_probe = [](const std::string&) {
        ADD_FAILURE() << "Unknown provenance must not request a GPU probe";
        return true;
    };
    EXPECT_TRUE(made_as_chosen("ssimulacra2", std::nullopt, legacy, unexpected_probe));
    EXPECT_TRUE(made_as_chosen("ssimulacra2", Device::gpu, legacy, unexpected_probe));
    EXPECT_FALSE(made_as_chosen("ssimulacra2", Device::cpu, legacy, unexpected_probe));
    const auto result = test::result_from(reference.at("reusable").at("result"));
    for (const json& item : reference.at("reusable").at("cases")) {
        const auto asked = test::request_from(item);
        const bool can = item.at("gpu_can_score");
        const auto kept = reusable(result, asked.metrics, item.at("backends"),
                                              [can](const std::string&) { return can; },
                                              colour_tags(result.source_info, result.distorted_info));
        EXPECT_EQ(json(kept.keys()), item.at("kept")) << item.dump();
    }
}

// Older colour rules invalidate a score only if the pair would now decode differently.
TEST(MetricCache, OldScoresAreKeptButForAPairALaterColourFixReadsOtherwise) {
    VmafOptions vship51;
    vship51.devices.set_all(MetricDevice::vship);
    const AnalysisRequest request =
        analysis_request(vship51, {"ssimulacra2", "cvvdp"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    const MetricRequestSpec& spec = *request.metric("ssimulacra2");
    const AnalysisRequest fast_request =
        analysis_request(VmafOptions{}, {"ssimulacra2", "cvvdp"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    const MetricRequestSpec& fast_spec = *fast_request.metric("ssimulacra2");
    const std::vector<ColourTags> guessed_apart{{"yuv420p", "", "", "", "", 720}, {"yuv420p", "", "", "", "", 540}};
    const std::vector<ColourTags> guessed_alike{{"yuv420p", "", "", "", "", 1080}, {"yuv420p", "", "", "", "", 720}};
    const std::vector<ColourTags> one_tagged{{"yuv420p", "", "", "bt709", "", 720}, {"yuv420p", "", "", "", "", 540}};
    const std::vector<ColourTags> tagged{{"yuv420p", "", "", "bt709", "", 720}, {"yuv420p", "", "", "bt470bg", "", 540}};
    const std::vector<ColourTags> siting_apart{{"yuv420p", "bt709", "center", "bt709", "", 1080},
                                               {"yuv420p", "bt709", "", "bt709", "", 1080}};
    const std::vector<ColourTags> siting_left{{"yuv420p", "bt709", "left", "bt709", "", 1080},
                                              {"yuv420p", "bt709", "", "bt709", "", 1080}};
    const std::vector<ColourTags> full_gray{{"yuv420p", "bt709", "", "bt709", "tv", 720},
                                            {"gray", "bt709", "", "bt709", "pc", 720}};
    const std::vector<ColourTags> limited_gray{{"yuv420p", "bt709", "", "bt709", "tv", 720},
                                               {"gray", "bt709", "", "bt709", "tv", 720}};
    MetricProvenance gpu{"Vship/ssimulacra2", "Vship 5.1.2", "gpu", "ssimulacra2-vship-gpu-v1",
                         {{"coverage_step", "1"}, {"color_tags", "\"ffvship-5.1.1\""}}};
    for (const auto& pair : {tagged, guessed_alike, siting_left, limited_gray}) {
        EXPECT_TRUE(answers(spec, gpu, pair, false)) << pair[1].pix_fmt;
    }
    for (const auto& pair : {guessed_apart, one_tagged, siting_apart, full_gray}) {
        EXPECT_FALSE(answers(spec, gpu, pair, false)) << pair[1].pix_fmt;
    }
    gpu.parameters["color_tags"] = json(score_identity::vship_colour_tags_unlent).dump();
    EXPECT_FALSE(answers(spec, gpu, full_gray, false));
    gpu.parameters["color_tags"] = json(score_identity::vship_colour_tags).dump();
    EXPECT_TRUE(answers(spec, gpu, guessed_apart, false));
    EXPECT_TRUE(answers(spec, gpu, siting_apart, false));
    EXPECT_TRUE(answers(spec, gpu, full_gray, false));  // as this version saves them: not calculated again each run
    const MetricProvenance fast{"Vship/ssimulacra2", "Vship-fast 5.1.2", "gpu",
                                score_identity::vship_gpu("ssimulacra2"), gpu.parameters};
    EXPECT_TRUE(answers(fast_spec, fast, full_gray, false));
    EXPECT_FALSE(answers(spec, fast, tagged, false));
    EXPECT_FALSE(answers(fast_spec, gpu, tagged, false));
    const MetricProvenance fast_cvvdp{"Vship/cvvdp", "Vship-fast 5.1.2", "gpu", score_identity::vship_gpu("cvvdp"), {}};
    const MetricProvenance cvvdp51{"Vship/cvvdp", "Vship 5.1.2", "gpu", score_identity::vship51_gpu("cvvdp"), {}};
    EXPECT_TRUE(answers(*fast_request.metric("cvvdp"), fast_cvvdp, tagged, false));
    EXPECT_FALSE(answers(*fast_request.metric("cvvdp"), cvvdp51, tagged, false));
    EXPECT_TRUE(answers(*request.metric("cvvdp"), cvvdp51, tagged, false));
    EXPECT_FALSE(answers(*request.metric("cvvdp"), fast_cvvdp, tagged, false));
    // The same pairs in 10 bits, where the CPU's RGB did not change.
    const auto ten_bit = [](std::vector<ColourTags> pair) {
        for (ColourTags& info : pair) {
            info.pix_fmt = "yuv420p10le";
        }
        return pair;
    };
    MetricProvenance cpu{"ssimulacra2", "libjxl 0.11", "cpu", "ssimulacra2-libjxl-cpu-v1",
                         {{"coverage_step", "1"}, {"color_tags", "\"vship-5.1.1/2\""}}};
    for (const MetricRequestSpec* asked : {&spec, &fast_spec}) {
        EXPECT_FALSE(answers(*asked, cpu, ten_bit(guessed_apart), false));
        EXPECT_FALSE(answers(*asked, cpu, ten_bit(one_tagged), false));
        EXPECT_TRUE(answers(*asked, cpu, ten_bit(guessed_alike), false));
        EXPECT_TRUE(answers(*asked, cpu, ten_bit(tagged), false));
        EXPECT_FALSE(answers(*asked, cpu, tagged, false));  // 8-bit
    }
    cpu.parameters["color_tags"] = json(score_identity::cpu_colour_tags_8_bit_rgb).dump();
    EXPECT_TRUE(answers(spec, cpu, ten_bit(guessed_apart), false));
    EXPECT_FALSE(answers(spec, cpu, guessed_alike, false));  // 8-bit
    cpu.parameters["color_tags"] = json(score_identity::cpu_colour_tags).dump();
    EXPECT_TRUE(answers(spec, cpu, guessed_apart, false));
    // FFmpeg's XPSNR above 8 bits, which it may have read wrongly; the app's
    // is kept.
    const AnalysisRequest xpsnr_request =
        analysis_request(VmafOptions{}, {"xpsnr"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    const MetricRequestSpec& xpsnr_spec = *xpsnr_request.metric("xpsnr");
    MetricProvenance xpsnr = current_ffmpeg_provenance("xpsnr", "9.0.1", {});
    EXPECT_TRUE(answers(xpsnr_spec, xpsnr, tagged, false));
    EXPECT_FALSE(answers(xpsnr_spec, xpsnr, ten_bit(tagged), false));
    xpsnr.implementation = "libvmaf";
    EXPECT_TRUE(answers(xpsnr_spec, xpsnr, ten_bit(tagged), false));
}

TEST(MetricCache, MissingColourTagsUseTheOtherVideoOrTheReferenceGuess) {
    VideoInfo source;
    source.pix_fmt = "yuv420p";
    source.height = 720;
    VideoInfo distorted = source;
    distorted.height = 540;
    auto [source_read, distorted_read] = with_shared_matrix(source, distorted);
    EXPECT_EQ(source_read.color_space, "bt709");
    EXPECT_EQ(distorted_read.color_space, "bt709");
    EXPECT_TRUE(matrix_shared(source, distorted));
    distorted.color_space = "bt470bg";
    std::tie(source_read, distorted_read) = with_shared_matrix(source, distorted);
    EXPECT_EQ(source_read.color_space, "bt470bg");
    EXPECT_TRUE(matrix_shared(source, distorted));
    source.height = 480;
    distorted.color_space.clear();
    EXPECT_FALSE(matrix_shared(source, distorted));
    VideoInfo hlg;
    hlg.pix_fmt = "yuv420p10le";
    hlg.height = 720;
    hlg.color_transfer = "arib-std-b67";
    hlg.color_primaries = "bt2020";
    hlg.color_space = "bt2020nc";
    VideoInfo untagged = hlg;
    untagged.color_transfer.clear();
    untagged.color_primaries.clear();
    untagged.color_space.clear();

    for (const auto& [source_colour, test_colour] :
         {with_shared_colours(hlg, untagged), with_shared_colours(untagged, hlg)}) {
        EXPECT_EQ(source_colour.color_transfer, "arib-std-b67");
        EXPECT_EQ(test_colour.color_transfer, "arib-std-b67");
        EXPECT_EQ(test_colour.color_primaries, "bt2020");
        EXPECT_EQ(test_colour.color_space, "bt2020nc");
    }
    EXPECT_TRUE(colours_lent(hlg, untagged));
    EXPECT_FALSE(colours_lent(hlg, hlg));
    EXPECT_FALSE(colours_lent(untagged, untagged));

    const AnalysisRequest request =
        analysis_request(VmafOptions{}, {"ssimulacra2"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    const MetricRequestSpec& spec = *request.metric("ssimulacra2");
    const MetricProvenance saved{"Vship/ssimulacra2", "Vship-fast 5.1.2", "gpu",
                                 score_identity::vship_gpu("ssimulacra2"),
                                 {{"coverage_step", "1"},
                                  {"color_tags", json(score_identity::vship_colour_tags_unlent).dump()}}};
    EXPECT_FALSE(answers(spec, saved, colour_tags(hlg, untagged), false));
    EXPECT_TRUE(answers(spec, saved, colour_tags(hlg, hlg), false));
}

void check_python_lookup(bool window) {
    SCOPED_TRACE(window ? "window" : "run");
    const auto& saved = legacy_fixture().at("saved");
    const auto& requests = saved.at(window ? "window_loads" : "loads");
    const test::Folder folder;
    const auto base = folder / "cache";
    lay_saved_scores(folder, base, test::request_from(requests.at(0)).recipe);
    const auto check = [&](const json& item) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const auto request = test::request_from(item);
        if (!window) {
            expect_loaded(load_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe,
                                      request.metrics, request.metric_backends), item.at("loaded"), saved.at("label"));
            return;
        }
        const auto options = test::options_from(item.at("options"));
        const auto cvvdp = test::cvvdp_from(item);
        Strings identities;
        Strings extra;
        for (const auto& spec : supplemental_metrics(options, cvvdp, {})) {
            identities.push_back(python_json_compact(spec.identity()));
            if (!request.metric(spec.key)) {
                extra.push_back(identities.back());
            }
        }
        EXPECT_EQ(json(identities), item.at("displayable"));
        const auto shown = supplemental_metrics(options, cvvdp, request);
        Strings actual;
        for (const auto& spec : shown) {
            actual.push_back(python_json_compact(spec.identity()));
        }
        EXPECT_EQ(actual, extra);
        std::optional<CachedComparison> loaded;
        const auto others = lookup_with_displays(base, folder / "s.mp4", folder / "t.mp4", request, shown, {}, nullptr,
                                                  [&](CachedComparison&& result) { loaded = std::move(result); });
        expect_loaded(loaded, item.at("loaded"), saved.at("label"));
        const json& expected = item.at("other_cvvdp");
        ASSERT_EQ(others.has_value(), !expected.is_null());
        if (others) {
            EXPECT_EQ(others->parameters, expected.at("parameters"));
            ASSERT_EQ(others->scores.size(), expected.at("scores").size());
            for (std::size_t i = 0; i < others->scores.size(); ++i) {
                EXPECT_EQ(json(others->scores[i].first.parameters()),
                          expected.at("scores")[i].at("parameters"));
                EXPECT_EQ(others->scores[i].second, *test::reference_number(expected.at("scores")[i].at("score")));
            }
        }
    };
    for (const auto& item : requests) check(item);
}

TEST(MetricCache, LegacyScoresAnswerRunAndWindowRequests) {
    check_python_lookup(false);
    check_python_lookup(true);
}

TEST(MetricCache, ClearsAsThePythonApp) {
    const auto& clears = legacy_fixture().at("saved").at("clears");
    for (const json& item : clears) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const test::Folder folder;
        const auto base = folder / "cache";
        const auto request = test::request_from(item);
        lay_saved_scores(folder, base, request.recipe);
        EXPECT_EQ(clear_metrics(base, folder / "s.mp4", folder / "t.mp4", request.recipe, request.metrics),
                  item.at("removed").get<int>());
        Strings left;
        const fs::path directory = recipe_directory(base, folder / "s.mp4", folder / "t.mp4", request.recipe);
        std::error_code error;
        for (fs::directory_iterator entry(directory, error);
             !error && entry != fs::directory_iterator(); entry.increment(error)) {
            left.push_back(platform::path_text(entry->path().filename()));
        }
        std::sort(left.begin(), left.end());
        EXPECT_EQ(json(left), item.at("left"));
    }
}

// The last save rewrites context.json. VMAF keeps the model from its own score file.
AnalysisRequest model_request(const std::string& model, const std::string& metric = "vmaf") {
    VmafOptions options;
    options.model_choice = model;
    return analysis_request(options, {metric}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
}

TEST(MetricCache, OnlyAMatchingModelAnswersAfterOtherMetricsOrModelsAreSaved) {
    StoredPair pair;
    const auto& made = pair.made;
    const std::string standard = "version=vmaf_v0.6.1";
    const std::string four_k = "version=vmaf_4k_v0.6.1";
    using Models = std::pair<std::string, std::optional<std::string>>;
    // Saves VMAF made with `model` for this model choice; with no model,
    // CVVDP alone.
    const auto save = [&](const std::string& choice, const std::string& model) {
        ComparisonResult result = made;
        result.metric_results = MetricResultSet();
        result.model = model;
        if (model.empty()) {
            result.model_choice.reset();
            result.metric_results.add(*made.metric_results.sequence("cvvdp"));
        } else {
            result.model_choice = choice;
            FrameMetricResult vmaf = *made.metric_results.frame("vmaf");
            vmaf.provenance.parameters["model"] = json(model).dump();
            result.metric_results.add(vmaf);
        }
        pair.request = model_request(choice, model.empty() ? "cvvdp" : "vmaf");
        pair.save("cache", pair.request.recipe, result);
    };
    const auto load = [&](const std::string& choice) {
        pair.request = model_request(choice);
        const auto loaded = pair.load("cache", pair.request.recipe);
        return loaded ? Models(loaded->first.model, loaded->first.model_choice) : Models();
    };

    save(four_k, four_k);
    save(four_k, "");  // another display's CVVDP alone, saved last
    EXPECT_EQ(load(four_k), Models(four_k, four_k));
    save(standard, standard);  // VMAF with another model, saved last
    EXPECT_EQ(load(four_k), Models(four_k, four_k));
    EXPECT_EQ(load(standard), Models(standard, standard));

    const auto standard_spec = model_request(standard).metrics.at(0);
    const auto four_k_spec = model_request(four_k).metrics.at(0);
    MetricProvenance provenance;
    provenance.compute_backend = "gpu";
    provenance.implementation_compatibility_id = standard_spec.implementation_compatibility_id;
    const auto takes = [&](const MetricRequestSpec& asked, const MetricRequestSpec& saved) {
        return run_takes("comparison", asked, metric_path("comparison", saved), provenance, std::nullopt,
                         [](const std::string&) { return true; }, {}, false);
    };
    EXPECT_TRUE(takes(standard_spec, standard_spec));
    EXPECT_FALSE(takes(standard_spec, four_k_spec));
    EXPECT_TRUE(takes(four_k_spec, four_k_spec));
}

// An automatic request may use CPU fallback only from the matching implementation file.
TEST(MetricCache, ARunTakesAPerceptualScoreFromItsImplementationsFile) {
    const auto asked = analysis_request(VmafOptions{}, {"ssimulacra2"}, automatic_metric_backends,
                                                     CvvdpSettings{}, VideoInfo{}, VideoInfo{})
                                        .metrics.at(0);
    const fs::path folder = "comparison";
    MetricProvenance gpu;
    gpu.compute_backend = "gpu";
    gpu.implementation_compatibility_id = score_identity::vship_gpu("ssimulacra2");
    MetricProvenance cpu;
    cpu.compute_backend = "cpu";
    cpu.implementation_compatibility_id = score_identity::libjxl_cpu("ssimulacra2");
    const auto takes = [&](const MetricProvenance& made, const MetricProvenance& filed, bool gpu_can) {
        MetricRequestSpec file = asked;  // as a score made by `filed` is saved
        file.implementation_compatibility_id = filed.implementation_compatibility_id;
        return run_takes(
            folder, asked, metric_path(folder, file), made, Device::gpu,
            [gpu_can](const std::string&) { return gpu_can; }, {}, false);
    };
    EXPECT_TRUE(takes(gpu, gpu, true));
    EXPECT_FALSE(takes(cpu, cpu, true));
    EXPECT_TRUE(takes(cpu, cpu, false));
    EXPECT_FALSE(takes(gpu, cpu, true));  // not the file its implementation is saved in
}

TEST(MetricCache, A3SsimScoreOfEitherDeviceAnswersForBoth) {
    const auto request_on = [](bool gpu) {
        VmafOptions options;
        options.devices.set("3ssim", gpu ? MetricDevice::gpu : MetricDevice::cpu);
        return analysis_request(options, {"3ssim"}, automatic_metric_backends, CvvdpSettings{}, VideoInfo{},
                                VideoInfo{});
    };
    const auto check = [&](bool made_on_gpu) {
        SCOPED_TRACE(made_on_gpu ? "saved by GPU" : "saved by CPU");
        StoredPair pair;
        pair.request = request_on(made_on_gpu);
        auto& result = pair.made;
        FrameMetricResult score = *result.metric_results.frame("ssimulacra2");
        score.key = "3ssim";
        score.provenance = {"3ssim", "structural-v2", made_on_gpu ? "gpu" : "cpu", score_identity::structural("3ssim"),
                            {{"coverage_step", "1"}}};
        result.metric_results = only_metric(score);
        pair.save("cache", pair.request.recipe, result);
        pair.request = request_on(!made_on_gpu);
        const auto read = pair.load("cache", pair.request.recipe);
        ASSERT_TRUE(read);
        EXPECT_TRUE(read->first.metric_results.has("3ssim"));
    };
    check(true);
    check(false);
}

TEST(Npz, ReadsWhatItWrites) {
    const test::Folder folder;
    const std::string bytes = npz_bytes({{"metadata", npy_text("{\"a\":\"réf 動画 🎬\"}")},
                                         {"frame", npy_int32({0, 3, -7})},
                                         {"time", npy_float64({0.0, 0.125, 1e300})},
                                         {"values", npy_float32({1.5f, -0.0f, 3.25f})},
                                         {"score", npy_float64_scalar(9.75)}});
    touch(folder / "a.npz", bytes);
    const auto arrays = read_npz(folder / "a.npz");
    ASSERT_TRUE(arrays.has_value());
    EXPECT_EQ(npy_text_value(arrays->at("metadata")), "{\"a\":\"réf 動画 🎬\"}");
    EXPECT_EQ(npy_numbers(arrays->at("frame")), (std::vector<double>{0, 3, -7}));
    EXPECT_EQ(npy_numbers(arrays->at("time")), (std::vector<double>{0.0, 0.125, 1e300}));
    EXPECT_EQ(npy_numbers(arrays->at("values")), (std::vector<double>{1.5, -0.0, 3.25}));
    EXPECT_EQ(npy_numbers(arrays->at("score")), (std::vector<double>{9.75}));
    EXPECT_EQ(arrays->at("score").shape, std::vector<std::size_t>{});
    touch(folder / "b.npz", "not a zip");
    EXPECT_FALSE(read_npz(folder / "b.npz").has_value());
}

// A Fortran-ordered vector is unambiguous. A multidimensional array is not.
TEST(Npz, RefusesAMatrixInFortranOrder) {
    const test::Folder folder;
    const auto read_array_of = [&folder](const std::string& shape) {
        std::string npy = "{'descr': '|u1', 'fortran_order': True, 'shape': " + shape + ", }";
        npy = std::string("\x93NUMPY\x01\x00", 8) + static_cast<char>(npy.size()) + '\0' + npy + "\1\2\3\4\5\6";
        mz_zip_archive zip{};
        void* bytes = nullptr;
        std::size_t size = 0;
        EXPECT_TRUE(mz_zip_writer_init_heap(&zip, 0, 0));
        EXPECT_TRUE(mz_zip_writer_add_mem(&zip, "a.npy", npy.data(), npy.size(), MZ_NO_COMPRESSION));
        EXPECT_TRUE(mz_zip_writer_finalize_heap_archive(&zip, &bytes, &size));
        touch(folder / "a.npz", std::string(static_cast<const char*>(bytes), size));
        mz_free(bytes);
        mz_zip_writer_end(&zip);
        return read_npz(folder / "a.npz");
    };
    EXPECT_TRUE(read_array_of("(6,)"));
    EXPECT_FALSE(read_array_of("(2, 3)"));
}

// A video set to Vship Vulkan, HIP or CUDA asks for one saved score; set to Vship-fast, for another.
TEST(MetricCache, StockVshipsBuildsShareTheirSavedScores) {
    const auto ids_of = [](VshipBuild build) {
        VmafOptions options;
        options.devices.set_all(device_of_build(build));
        const VideoInfo video;
        Strings ids;
        for (const MetricRequestSpec& spec :
             analysis_request(options, {"ssimulacra2", "cvvdp"}, {}, CvvdpSettings{}, video, video).metrics) {
            ids.push_back(spec.implementation_compatibility_id);
        }
        return ids;
    };
    EXPECT_EQ(ids_of(VshipBuild::hip), ids_of(VshipBuild::stock));
    EXPECT_EQ(ids_of(VshipBuild::cuda), ids_of(VshipBuild::stock));
    EXPECT_NE(ids_of(VshipBuild::fast), ids_of(VshipBuild::stock));
}

// The Videos rule overrides device and engine preferences, then falls back to the newest readable score.
TEST(MetricCache, ASavedScoreIsPickedByTheRule) {
    using std::chrono::hours;
    const auto now = std::chrono::system_clock::now();
    const auto made = [](const char* device, const char* implementation, const char* by) {
        MetricProvenance provenance;
        provenance.compute_backend = device;
        provenance.implementation = implementation;
        provenance.made_by = by;
        return provenance;
    };
    const std::vector<SavedScoreChoice> choices{
        {"old_gpu_app", now - hours(48), made("gpu", "libvmaf/vulkan", "2.10 (aaaaaaaaaaaa)")},
        {"new_cpu_ffmpeg", now - hours(1), made("cpu", "ffmpeg/libvmaf", "2.6 (bbbbbbbbbbbb)")},
        {"newest_unreadable", now, std::nullopt},
        {"mid_cpu_app", now - hours(24), made("cpu", "libvmaf", "2.9 (cccccccccccc)")}};
    const auto pick = [&choices](const char* rule, const char* device, const char* engine,
                                 std::function<bool(const SavedScoreChoice&)> videos = {}) {
        return pick_saved_score(choices, SavedScoreRule{rule, device_rule_named(device), engine}, videos)
            .value_or("none")
            .string();
    };
    EXPECT_EQ(pick("newest", "any", "any"), "new_cpu_ffmpeg");          // the unreadable one never
    EXPECT_EQ(pick("newest", "gpu", "any"), "old_gpu_app");             // the GPU's first
    EXPECT_EQ(pick("newest", "any", "app"), "mid_cpu_app");             // the app's own first
    EXPECT_EQ(pick("newest_app", "any", "any"), "old_gpu_app");         // 2.10 is newer than 2.9 and 2.6
    EXPECT_EQ(pick("newest_app", "cpu", "any"), "mid_cpu_app");         // of the CPU's, the newest app's
    EXPECT_EQ(pick("videos", "gpu", "any",
                   [](const SavedScoreChoice& c) { return c.provenance->compute_backend == "cpu"; }),
              "new_cpu_ffmpeg");  // the Videos tab's; device and engine don't apply
    EXPECT_EQ(pick("videos", "any", "any", [](const SavedScoreChoice&) { return false; }),
              "new_cpu_ffmpeg");  // none it would use: the newest
    EXPECT_EQ(pick_saved_score({{"x", now, std::nullopt}}, SavedScoreRule{}), std::nullopt);
}

TEST(SavedResults, PicksAComparisonsScoreByTheRule) {
    using std::chrono::hours;
    const auto now = std::chrono::system_clock::now();
    SavedComparison saved;
    saved.scores = {{"vmaf_new", "vmaf", now, 0},
                    {"vmaf_outdated_gpu", "vmaf", now - hours(1), 0},
                    {"vmaf_old_gpu", "vmaf", now - hours(2), 0},
                    {"psnr_only", "psnr", now, 0}};
    std::map<fs::path, SavedScore> scores;
    for (const auto& [file, device] : {std::pair{"vmaf_new", "cpu"}, {"vmaf_outdated_gpu", "gpu"},
                                       {"vmaf_old_gpu", "gpu"}}) {
        FrameMetricResult metric;
        metric.provenance.compute_backend = device;
        scores[file] = SavedScore{metric, std::string(file) == "vmaf_outdated_gpu"};
    }
    std::vector<fs::path> read;
    const auto score_of = [&](const fs::path& file) -> const SavedScore* {
        read.push_back(file);
        const auto found = scores.find(file);
        return found == scores.end() ? nullptr : &found->second;
    };
    EXPECT_EQ(saved_score_by_rule(saved, "vmaf", SavedScoreRule{"newest", DeviceRule::gpu, "any"}, score_of),
              "vmaf_old_gpu");
    EXPECT_EQ(saved_score_by_rule(saved, "vmaf", SavedScoreRule{}, score_of), "vmaf_new");
    read.clear();
    EXPECT_EQ(saved_score_by_rule(saved, "psnr", SavedScoreRule{}, score_of), "psnr_only");
    EXPECT_TRUE(read.empty());
    EXPECT_EQ(saved_score_by_rule(saved, "ssim", SavedScoreRule{}, score_of), std::nullopt);
}

TEST(MetricCache, ARelocatedPathTakesTheNewFolderForTheOld) {
    const auto moved = [](const char* path, const char* from, const char* to) {
        const auto found = relocated_path(path, from, to);
        return found ? platform::path_text(*found) : std::string("-");
    };
#ifdef _WIN32
    EXPECT_EQ(moved(R"(Y:\Media\a\b.mkv)", R"(Y:\Media)", R"(\\192.0.2.10\share\Movies)"),
              R"(\\192.0.2.10\share\Movies\a\b.mkv)");
    EXPECT_EQ(moved(R"(\\Server\Share\Movies\b.mkv)", R"(\\server\share\movies\)", R"(\\10.0.0.2\share\Movies)"),
              R"(\\10.0.0.2\share\Movies\b.mkv)");
    EXPECT_EQ(moved("Y:/Media/b.mkv", R"(Y:\Media)", R"(E:\)"), R"(E:\b.mkv)");
    EXPECT_EQ(moved(R"(D:\b.mkv)", R"(D:\)", R"(E:\Films)"), R"(E:\Films\b.mkv)");
    EXPECT_EQ(moved(R"(Y:\Media2\b.mkv)", R"(Y:\Media)", R"(E:\)"), "-");  // not a whole name
    EXPECT_EQ(moved(R"(C:\Movies\b.mkv)", R"(Y:\Media)", R"(E:\)"), "-");
    EXPECT_EQ(moved(R"(Y:\Media\b.mkv)", R"(Y:\Media)", ""), "-");  // no new folder (the command line's "")
#else
    EXPECT_EQ(moved("/Volumes/Old/Movies/b.mkv", "/Volumes/Old", "/Volumes/New"), "/Volumes/New/Movies/b.mkv");
    EXPECT_EQ(moved("/Volumes/Old2/b.mkv", "/Volumes/Old", "/Volumes/New"), "-");
    EXPECT_EQ(moved("/Volumes/old/b.mkv", "/Volumes/Old", "/Volumes/New"), "-");  // case tells names apart
#endif
}

void check_relocation(bool relative) {
    SCOPED_TRACE(relative ? "changed since preview" : "different when checked");
    const test::SavedScores scores(relative ? Strings{"vmaf"}
                                            : Strings{"vmaf", "cvvdp"});
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto old_folder = folder / "old";
    const auto new_folder = folder / "new";
    scores.save("old/a.mp4", "old/r.mp4", "a.mp4");
    scores.save("old/b.mp4", "old/r.mp4", "b.mp4");
    fs::create_directories(new_folder);
    for (const char* name : {"r.mp4", "a.mp4"}) {
        copy_keeping_time(old_folder / name, new_folder / name);
    }
    if (relative) {
        copy_keeping_time(old_folder / "b.mp4", new_folder / "b.mp4");
    } else {
        touch(new_folder / "b.mp4", "another encode");
        fs::remove_all(old_folder);
    }
    std::vector<SavedComparison> before;
    std::vector<PlannedRelocation> plan;
    if (relative) {
        struct RestoreDirectory {
            fs::path previous = fs::current_path();
            ~RestoreDirectory() {
                std::error_code error;
                fs::current_path(previous, error);
                EXPECT_FALSE(error) << error.message();
            }
        } restore;
        fs::current_path(folder.path());
        before = list_saved_comparisons(cache);
        plan = plan_relocation(before, "old", "new");
    } else {
        before = list_saved_comparisons(cache);
        plan = plan_relocation(before, old_folder, new_folder);
    }
    ASSERT_EQ(before.size(), 2u);
    ASSERT_EQ(plan.size(), 2u);
    std::set<std::string> labels;
    for (const auto& item : plan) {
        SCOPED_TRACE(item.label);
        labels.insert(item.label);
        EXPECT_EQ(item.verified(), relative || item.label == "a.mp4");
        if (relative) {
            EXPECT_TRUE(item.test.to.is_absolute());
        } else if (item.label == "b.mp4") {
            EXPECT_EQ(item.reference.check, RelocationCheck::same_file);
            EXPECT_EQ(item.test.check, RelocationCheck::different_file);
        }
    }
    EXPECT_EQ(labels, (std::set<std::string>{"a.mp4", "b.mp4"}));
    if (relative) touch(new_folder / "b.mp4", "written again since the preview");
    const auto done = relocate_saved(plan);
    ASSERT_EQ(done.size(), plan.size());
    const auto refused = relative ? RelocationResult::changed_since : RelocationResult::not_verified;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        EXPECT_EQ(done[i], plan[i].label == "a.mp4" ? RelocationResult::rewritten : refused) << plan[i].label;
    }
    const auto after = list_saved_comparisons(cache);
    ASSERT_EQ(after.size(), before.size());
    for (const auto& listed : after) {
        if (relative) {
            // On macOS /var/... may resolve to /private/var/....
            EXPECT_EQ(identity_path(listed.distorted.parent_path()),
                      identity_path(listed.label == "a.mp4" ? new_folder : old_folder)) << listed.label;
            continue;
        }
        const auto was = std::find_if(before.begin(), before.end(),
                                      [&](const SavedComparison& b) { return b.folder == listed.folder; });
        ASSERT_NE(was, before.end());
        // Its saved date kept (to the microsecond, as the index keeps times).
        const auto us = [](std::chrono::system_clock::time_point time) {
            return std::chrono::floor<std::chrono::microseconds>(time);
        };
        EXPECT_EQ(us(listed.saved), us(was->saved)) << listed.label;
        if (listed.label == "a.mp4") {
            EXPECT_EQ(listed.source, new_folder / "r.mp4");
            EXPECT_EQ(listed.distorted, new_folder / "a.mp4");
            EXPECT_TRUE(listed.reference_found);
        } else {
            EXPECT_EQ(listed.source, old_folder / "r.mp4");  // left as it is
            EXPECT_FALSE(listed.reference_found);
        }
    }
    if (relative) return;
    const auto moved = scores.load("new/a.mp4", "new/r.mp4");
    ASSERT_TRUE(moved);
    EXPECT_EQ(moved->first.metric_results.keys().size(), scores.request.metrics.size());
}

TEST(MetricCache, RelocationUsesVerifiedFilesAndRechecksAfterPreview) {
    check_relocation(false);
    check_relocation(true);
}

TEST(MetricCache, ARelocationPlanCancelledPlansNothing) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    scores.save("old/a.mp4", "old/r.mp4");
    const auto saved = list_saved_comparisons(scores.cache);
    EXPECT_EQ(plan_relocation(saved, folder / "old", folder / "new").size(), 1u);
    CancelToken cancel;
    cancel.cancel();
    EXPECT_TRUE(plan_relocation(saved, folder / "old", folder / "new", {}, cancel).empty());
}

// Verify a moved file by timestamp or stream before rewriting saved paths.
TEST(MetricCache, RelocateVouchesOnlyForAFileAsScored) {
    const test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto old_folder = folder / "old";
    const auto new_folder = folder / "new";
    const auto scored = fine_time(folder.write("old/a.mp4", "the test video"));
    scores.save("old/a.mp4", "old/r.mp4");
    fs::create_directories(new_folder);
    copy_keeping_time(old_folder / "r.mp4", new_folder / "r.mp4");
    copy_keeping_time(old_folder / "a.mp4", new_folder / "a.mp4");
    const auto test_check = [&] {
        const auto plan = plan_relocation(list_saved_comparisons(cache), old_folder,
                                                                    new_folder);
        EXPECT_EQ(plan.size(), 1u);
        EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
        return plan.empty() ? RelocationCheck::not_found : plan.front().test.check;
    };
    fs::last_write_time(new_folder / "a.mp4", on_fat(scored));  // a FAT disk's 2 s
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
    fs::last_write_time(new_folder / "a.mp4", scored + std::chrono::hours(1));
    EXPECT_EQ(test_check(), RelocationCheck::written_since);
    EXPECT_EQ(relocate_saved(plan_relocation(list_saved_comparisons(cache), old_folder, new_folder)).front(),
              RelocationResult::not_verified);

    // Its stream recorded, and streams read: the stream decides, another
    // stream being another file.
    bool same_stream = true;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&same_stream](const fs::path& file, int,
                                            const CancelToken&) -> std::optional<std::string> {
        const auto name = platform::path_text(file.filename());
        return same_stream || name != "a.mp4" ? name : platform::path_text(file);  // the test video's alone
    });
    ASSERT_TRUE(record_streams(cache, old_folder / "a.mp4"));
    same_stream = false;
    EXPECT_EQ(test_check(), RelocationCheck::different_file);
    same_stream = true;
    fs::last_write_time(new_folder / "a.mp4", scored + std::chrono::hours(2));  // read again
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
}

// A synthetic resolution test follows its reference and has no separate file identity.
TEST(MetricCache, ARelocatedResolutionTestFollowsItsReference) {
    test::SavedScores scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    ResampleTarget target{1280, "720p"};
    target.scaler = "lanczos";
    scores.request.recipe.resample_test = target;
    const auto old_folder = folder / "old";
    const auto new_folder = folder / "new";
    folder.write("old/r.mp4", "the reference");
    ComparisonResult& result = scores.result;
    result.source = old_folder / "r.mp4";
    result.distorted = synthetic_resample_distorted_path(result.source, target);
    result.distorted_info.path = result.source;
    result.resample_target = target;
    result.scale_algorithm = target.scaler;
    // As a run saves it (SaveTarget::test): the reference's file for the test's.
    store_result(cache, result.source, result.source, scores.request.recipe, result, "r [720p]",
                 scores.request.metrics);
    fs::create_directories(new_folder);
    copy_keeping_time(old_folder / "r.mp4", new_folder / "r.mp4");
    fs::remove_all(old_folder);
    const auto before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 1u);

    const auto plan = plan_relocation(before, old_folder, new_folder);
    ASSERT_EQ(plan.size(), 1u);
    const auto test_path = synthetic_resample_distorted_path(new_folder / "r.mp4", target);
    EXPECT_EQ(plan[0].reference.check, RelocationCheck::same_file);
    EXPECT_TRUE(plan[0].test.moves);
    EXPECT_EQ(plan[0].test.check, RelocationCheck::follows_reference);
    EXPECT_EQ(plan[0].test.to, test_path);
    EXPECT_TRUE(plan[0].verified());
    EXPECT_EQ(relocate_saved(plan), std::vector<RelocationResult>{RelocationResult::rewritten});

    const auto after = list_saved_comparisons(cache);
    ASSERT_EQ(after.size(), 1u);
    EXPECT_EQ(after[0].source, new_folder / "r.mp4");
    EXPECT_EQ(after[0].distorted, test_path);
    EXPECT_TRUE(after[0].reference_found);
    const auto identity = test::read_json(after[0].folder / "identity.json");
    EXPECT_EQ(identity["distorted"]["path"], file_identity(new_folder / "r.mp4"));
    EXPECT_EQ(identity["distorted"]["path"], identity["source"]["path"]);
    const auto context = test::read_json(after[0].folder / "context.json");
    EXPECT_EQ(platform::path_from_text(context["distorted_info"]["path"].get<std::string>()), new_folder / "r.mp4");
    EXPECT_TRUE(scores.load("new/r.mp4", "new/r.mp4"));
}

// Audit stale, missing, duplicate, damaged and older scores, then fill gaps from recorded speeds.
TEST(MetricCache, ReportsTellEachSavedComparisonsHealthAndGaps) {
    test::SavedScores scores;
    const auto& folder = scores.folder;
    std::map<std::string, fs::path> saved;
    for (const std::string name : {"healthy", "stale", "lost", "twice"}) {
        saved[name] = scores.save(name + ".mp4", name + "_ref.mp4", name);
    }
    scores.request.recipe.range_end = 30;
    scores.save("twice.mp4", "twice_ref.mp4", "twice");
    touch(folder / "stale.mp4", "written again since, at another size");
    fs::remove(folder / "lost_ref.mp4");
    fs::remove(folder / "lost.mp4");
    const json old_metadata{{"format_version", 1}, {"kind", "frame"}, {"key", "psnr"}, {"provenance", {}}};
    std::ofstream(saved["stale"] / "psnr_0123456789abcdef.npz", std::ios::binary)
        << npz_bytes({{"metadata", npy_text(old_metadata.dump())}});
    std::ofstream(saved["lost"] / "ssim_0123456789abcdef.npz", std::ios::binary) << "PK cut short";
    json no_score = old_metadata;
    no_score["format_version"] = metric_cache_format_version;
    std::ofstream(saved["lost"] / "psnr_0123456789abcdef.npz", std::ios::binary)
        << npz_bytes({{"metadata", npy_text(no_score.dump())}});

    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    pc.scoring_gpu = "GeForce RTX 3060 Ti";
    SpeedHistory speeds;
    speeds.add("vmaf", SpeedSample{Device::gpu, 1920LL * 1080, 0.01, speed_machine(pc, Device::gpu)});
    AuditOptions options;
    options.machine = pc;
    options.wanted = {"vmaf", "psnr", "ssim"};
    options.speeds = &speeds;
    options.device_of = [](const std::string& key) { return key == "vmaf" ? Device::gpu : Device::cpu; };
    const SavedAudit audit = audit_saved(list_saved_comparisons(scores.cache), options);
    ASSERT_EQ(audit.health.size(), 5U);
    std::map<std::string, const HealthRow*> health;
    std::map<std::string, const CardRow*> card;
    for (std::size_t i = 0; i < audit.health.size(); ++i) {
        const std::string name = audit.health[i].label + (audit.health[i].partial.empty() ? "" : " (range)");
        health[name] = &audit.health[i];
        card[name] = &audit.card[i];
    }
    ASSERT_EQ(health.size(), 5U);
    const HealthRow& healthy = *health["healthy"];
    EXPECT_EQ(healthy.reference_file, AuditFile::here);
    EXPECT_EQ(healthy.test_file, AuditFile::here);
    EXPECT_TRUE(healthy.older_format.empty() && healthy.outdated.empty() && healthy.duplicates.empty());
    EXPECT_EQ(healthy.format_version, metric_cache_format_version);
    EXPECT_EQ(healthy.devices.size(), 1U);
    EXPECT_EQ(health["stale"]->test_file, AuditFile::stale);
    EXPECT_TRUE(health["stale"]->stale());
    EXPECT_FALSE(health["stale"]->lost());
    EXPECT_TRUE(health["lost"]->lost());
    EXPECT_EQ(health["stale"]->older_format, Strings{"psnr"});
    EXPECT_EQ(health["lost"]->older_format, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(card["lost"]->missing, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(health["twice"]->duplicates, Strings{health["twice (range)"]->id});
    EXPECT_EQ(health["twice (range)"]->duplicates, Strings{health["twice"]->id});
    EXPECT_EQ(health["twice (range)"]->partial, "range 0-30 s");
    EXPECT_EQ(card["twice (range)"]->range, "0-30 s");
    const AuditCounts counts = audit_counts(audit);
    EXPECT_EQ(counts.stale, 1);
    EXPECT_EQ(counts.lost, 1);
    EXPECT_EQ(counts.duplicates, 2);
    EXPECT_EQ(counts.older_format, 2);

    // The Card: VMAF's score and worst 1 %; PSNR and SSIM missing (an older format's PSNR too).
    const CardRow& scored = *card["stale"];
    ASSERT_EQ(scored.scores.size(), 1U);
    EXPECT_EQ(scored.scores[0].key, "vmaf");
    EXPECT_TRUE(scored.scores[0].score && scored.scores[0].worst_1_percent);
    EXPECT_EQ(scored.missing, (Strings{"psnr", "ssim"}));
    EXPECT_FALSE(scored.fill.seconds);  // neither has a speed
    EXPECT_EQ(scored.fill.unknown, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(estimate_text(scored.fill), "unknown");

    // A speed of PSNR's on the CPU, at a quarter of the pixels: scaled up to the reference's.
    speeds.add("psnr", SpeedSample{Device::cpu, 960LL * 540, 0.001, speed_machine(pc, Device::cpu)});
    SavedAudit again = audit;
    audit_gaps(again, options);
    const CardRow& filled = again.card[static_cast<std::size_t>(&scored - audit.card.data())];
    ASSERT_GT(filled.reference_frames, 0);
    ASSERT_TRUE(filled.fill.seconds);
    EXPECT_DOUBLE_EQ(*filled.fill.seconds, 0.004 * static_cast<double>(filled.reference_frames));
    EXPECT_EQ(filled.fill.unknown, Strings{"ssim"});
    EXPECT_NE(estimate_text(filled.fill).find(" + unknown (SSIM)"), std::string::npos);
    EXPECT_FALSE(health["stale"]->rescore.nothing());  // its older PSNR to score again, its speed unknown then
}

}  // namespace
}  // namespace vml

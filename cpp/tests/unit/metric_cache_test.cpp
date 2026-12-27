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
#include <memory>
#include <stdexcept>
#include <tuple>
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
#include "score_validity.h"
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
using namespace std::chrono_literals;
using std::nullopt;
using std::optional;
using std::string;
using std::string_view;
using std::vector;
using Paths = vector<fs::path>;
using Specs = vector<MetricRequestSpec>;
using StringSet = std::set<string>;
using Strings = vector<string>;

// Parse the legacy fixture once. Every writer still gets its own copy of the result and fresh files.
const json& legacy_fixture() {
    static const auto data = test::load_reference("metric_cache.json");
    return data;
}

string comparison_hash(const string& source, const string& test, const json& recipe) {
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

std::size_t metric_count(const optional<CachedComparison>& loaded) {
    return loaded ? loaded->first.metric_results.keys().size() : 0U;
}

Paths npz_files(const fs::path& directory) {
    Paths files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() == ".npz") files.push_back(entry.path());
    }
    return files;
}

optional<Device> device_or_none(const json& data) {
    if (data.is_null()) return nullopt;
    return data.get<Device>();
}

void touch(const fs::path& path, const string& text) { std::ofstream(path, std::ios::binary) << text; }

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
optional<SavedBitrate> saved_bitrate_of_file(const fs::path& base, const string& hash, const fs::path& path) {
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
void lay_saved_scores(const test::Folder& folder, const fs::path& base, const ComparisonRecipe& recipe) {
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const auto directory = recipe_directory(base, folder / "s.mp4", folder / "t.mp4", recipe);
    fs::create_directories(directory);
    const auto from = fs::path(VML_REFERENCE_DIR) / "metric_cache";
    for (const fs::directory_entry& entry : fs::directory_iterator(from)) {
        fs::copy_file(entry.path(), directory / entry.path().filename());
    }
}

template<class T>
const T& required(const T* value, string_view key) {
    if (!value) throw std::runtime_error("Missing metric: " + string(key));
    return *value;
}

FrameMetricResult frame_of(const MetricResultSet& scores, const string& key) {
    return required(scores.frame(key), key);
}

SequenceMetricResult sequence_of(const MetricResultSet& scores) {
    return required(scores.sequence("cvvdp"), "cvvdp");
}

json metadata(const fs::path& file) {
    return json::parse(npy_text_value(read_npz(file).value().at("metadata")).value());
}

void patch_metadata(const fs::path& file, const std::function<void(json&)>& edit, fs::path out = {}) {
    auto arrays = read_npz(file).value();
    auto fields = json::parse(npy_text_value(arrays.at("metadata")).value());
    edit(fields);
    arrays["metadata"] = npy_text(fields.dump());
    touch(out.empty() ? file : out, npz_bytes({arrays.begin(), arrays.end()}));
}

Specs another_display() {
    const auto& stored = legacy_fixture().at("stored");
    auto display = test::cvvdp_from(stored);
    display.resize_to_display = !display.resize_to_display;
    return analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {}, display, {}, {}).metrics;
}

// A real folder per scenario. Only the request filters which of the fixture's four scores are written.
// Leave edits unannounced by default, as when another process changes a file.
struct Cache : test::SavedScores {
    using SavedScores::SavedScores;
    fs::path source = folder / "s.mp4", distorted = folder / "t.mp4";
    fs::path root() const { return cache / "v2"; }
    fs::path index_path() const { return saved_index::file(cache); }
    void seed() const {
        save("a.mp4");
        save("b.mp4");
        EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
    }

    MetricRequestSpec spec(const string& key) const { return required(request.metric(key), key); }
    FrameMetricResult frame(const string& key) const { return frame_of(result.metric_results, key); }
    fs::path store() const { return save("t.mp4"); }
    auto lookup() const { return load("t.mp4"); }
    MetricResultSet found() const { return lookup().value().first.metric_results; }
    auto list() const { return list_saved_comparisons(cache); }
    SavedComparison single() const {
        const auto rows = list();
        EXPECT_EQ(rows.size(), 1U);
        return rows.at(0);
    }
    auto index() const { return saved_index::comparisons(cache).value(); }
    auto directory(const string& test, const string& ref = "s.mp4") const {
        return recipe_directory(cache, folder / ref, folder / test, request.recipe);
    }
    WrittenScores write(const Specs& specs) const {
        WrittenScores files;
        store_result(cache, source, distorted, request.recipe, result, "t", specs, &files);
        return files;
    }
    auto displays(const ComparisonRecipe& recipe, const StringSet& again = {}) const {
        return lookup_with_displays(cache, source, distorted, {recipe, another_display(), {}}, {}, again);
    }
};

// The original Python metadata contains relative paths. Supply the real inputs separately to store_result.
struct LegacyPair : Cache {
    explicit LegacyPair(const char* name = "stored") : stored(legacy_fixture().at(name)) {
        touch(source, "s");
        touch(distorted, "t");
        request = test::request_from(stored);
        result = test::result_from(stored.at("result"));
    }
    const json& stored;
    fs::path put(const fs::path& base, const ComparisonRecipe& recipe, const ComparisonResult& made,
                 const string& label = "t") const {
        return store_result(base, source, distorted, recipe, made, label, request.metrics);
    }
    auto read(const fs::path& base, const ComparisonRecipe& recipe, const StringSet& again = {}) const {
        return load_result(base, source, distorted, recipe, request.metrics, request.metric_backends, {}, again);
    }
};

// Each YUV score also exposes Y under the plain metric key.
void expect_loaded(const optional<CachedComparison>& loaded, const json& expected, const string& label) {
    if (expected.empty()) {
        EXPECT_FALSE(loaded.has_value());
        return;
    }
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->second, label);
    const MetricResultSet& results = loaded->first.metric_results;
    std::size_t luma_planes = 0;
    for (const string& key : results.keys()) {
        if (const string plain(saved_as(key)); plain != key) {
            SCOPED_TRACE(key);
            EXPECT_EQ(frame_of(results, key).values, frame_of(results, plain).values);
            ++luma_planes;
        }
    }
    ASSERT_EQ(results.keys().size(), expected.size() + luma_planes);
    for (const json& metric : expected) {
        const string key = metric.at("key");
        SCOPED_TRACE(key);
        const MetricProvenance wanted = test::provenance_from(metric.at("provenance"));
        const MetricProvenance* provenance = nullptr;
        if (metric.at("kind") == "sequence") {
            const SequenceMetricResult* sequence = results.sequence(key);
            ASSERT_NE(sequence, nullptr);
            EXPECT_EQ(sequence->score, test::reference_number(metric.at("score")).value());
            EXPECT_EQ(sequence->values,
                      metric.contains("values") ? test::floats_from(metric.at("values")) : vector<float>{});
            provenance = &sequence->provenance;
        } else {
            const FrameMetricResult* frame = results.frame(key);
            ASSERT_NE(frame, nullptr);
            EXPECT_EQ(frame->frame, metric.at("frame").get<vector<int>>());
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
    SCOPED_TRACE(item.at("name").get<string>());
    const auto request = test::request_from(item);
    const json identity = request.recipe.identity();
    EXPECT_EQ(python_json_compact(identity), item.at("recipe").get<string>());
    EXPECT_EQ(comparison_hash("S", "D", identity), item.at("recipe_hash").get<string>());
    EXPECT_EQ(json(request.metric_backends), item.at("perceptual_backends"));
    ASSERT_EQ(request.metrics.size(), item.at("specs").size());
    for (std::size_t i = 0; i < request.metrics.size(); ++i) {
        const auto& spec = item.at("specs")[i];
        EXPECT_EQ(python_json_compact(request.metrics[i].identity()), spec.at("identity").get<string>());
        EXPECT_EQ(metric_identity_hash(request.metrics[i]), spec.at("hash").get<string>());
    }
}

TEST(MetricCache, ExecutionOptionsPreserveSavedScoresAndSampleIdentity) {
    Cache scores({"psnr"});
    const auto request = [&](const VmafOptions& options, const Strings& keys) {
        return analysis_request(options, keys, {}, {}, scores.result.source_info, scores.result.distorted_info);
    };
    VmafOptions run;
    run.n_threads = 4;
    run.gpu_decode = false;
    run.gpu_vendor = GpuVendor::amd;
    run.vvc_on_gpu = true;
    run.range_seeks.source.emplace().landed = 240;
    run.range_seeks.distorted.emplace().start = 1.5;
    run.structural_beside = {"3ssim"};
    run.vship_beside = {"cvvdp"};
    run.cvvdp_beside.resize_to_display = !run.cvvdp_beside.resize_to_display;
    run.source_lead_near = 5;
    run.test_lead_near = 4;
    run.ssim_step = 3;
    run.range_unit = RangeUnit::frames;
    run.manual_source_crop = {1, 2, 3, 4};  // inactive until manual mode
    run.manual_test_crop = {2, 2, 0, 0};

    const auto ids = [&](const VmafOptions& options) {
        const auto asked = request(options, {"psnr", "xpsnr", "3ssim", "hdr_ssim", "cvvdp"});
        std::map<string, string> keys{{"recipe", asked.recipe.identity().dump()}};
        for (const auto& spec : asked.metrics) keys[spec.key] = spec.identity().dump();
        return keys;
    };
    const auto base = ids({});
    EXPECT_EQ(ids(run), base);
    auto sampled = run;
    sampled.n_subsample = 7;
    const auto sparse = ids(sampled);
    for (auto key : {"recipe", "cvvdp", "xpsnr"}) EXPECT_EQ(base.at(key), sparse.at(key)) << key;
    for (auto key : {"psnr", "3ssim", "hdr_ssim"}) EXPECT_NE(base.at(key), sparse.at(key)) << key;

    scores.request = request({}, {"psnr"});
    scores.store();
    scores.request = request(run, {"psnr"});
    EXPECT_EQ(scores.found().keys(), Strings{"psnr"});
    run.crop_mode = CropMode::manual;
    scores.request = request(run, {"psnr"});
    EXPECT_FALSE(scores.lookup());
}

// Compare serialized bytes too. For instance, 204 and 204.0 hash to different folders.
TEST(MetricCache, ChoicesKeepLegacyFolderNames) {
    VideoInfo source;
    source.fps = 24;
    source.nb_frames = 240;
    source.duration = 10;
    auto test = source;
    VmafOptions options;
    const auto check = [&](const json& changes) {
        auto expected = ComparisonRecipe{}.identity();
        expected.update(changes);
        const auto request = analysis_request(options, {"psnr"}, {}, {}, source, test);
        EXPECT_EQ(python_json_compact(request.recipe.identity()), python_json_compact(expected));
    };
    options.crop_mode = CropMode::source_only;
    check({{"crop_mode", "source"}});
    options.crop_mode = CropMode::manual;
    options.manual_source_crop = {1, 2, 3, 4};
    options.manual_test_crop = {5, 6, 7, 8};
    check(json::parse(R"({"crop_mode":"manual",
        "manual_source_crop":{"top":1,"bottom":2,"left":3,"right":4},
        "manual_distorted_crop":{"top":5,"bottom":6,"left":7,"right":8}})"));
    options = {};
    options.scale_algorithm = "lanczos";
    check({{"scale_algorithm", "lanczos"}});
    options.resample_test = ResampleTarget{1280, "720p"};  // resolution tests have their own scaler
    check({{"resample_test", {{"width", 1280}, {"label", "720p"}}}});
    options.resample_test->scaler = "lanczos";
    check({{"resample_test", {{"width", 1280}, {"label", "720p"}, {"scaler", "lanczos"}}}});
    options = {};
    options.leads.test = 36;
    check({{"duration_limit", 204.0}, {"range_unit", "frames"}, {"lead_frames", {{"source", 0}, {"distorted", 36}}}});
    options = {};
    source.coded_at_another_size = true;
    test.monochrome_h264 = true;
    test.format_name = test.codec_name = "h264";
    test.fps = 24000.0 / 1001.0;
    check({{"coded_at_another_size", true}, {"monochrome_h264", true}, {"test_rate", 23.976}});
    // Preserve the literal legacy markers, even if the engine names change.
    source = test = VideoInfo{};
    source.codec_name = "av1";
    source.film_grain = film_grain_av1;
    source.with_film_grain = false;
    test.codec_name = "vvc";
    test.pix_fmt = "yuv420p10le";
    test.film_grain = film_grain_h274;
    check({{"film_grain", {{"source", "without"}, {"distorted", "h274-vvdec-v2"}}}});
}

// Missing videos use -1 for both size and time. Missing custom models use just the path.
TEST(MetricCache, FilesRequestsAndRecipesAsThePythonApp) {
    for (const auto& item : legacy_fixture().at("requests")) check_request(item);

    // A file's path, size and time contribute to the cache folder name.
    const test::Folder folder;
    touch(folder / "there.mkv", "12345");
    const auto here = platform::path_text(fs::canonical(folder.path()) / "");
    const string there = here + "there.mkv:5:" + std::to_string(platform::modified_ns(folder / "there.mkv").value());
    const string gone = here + "gone.mkv";
    EXPECT_EQ(file_identity(folder / "there.mkv"), there);
    EXPECT_EQ(file_identity(folder / "gone.mkv"), gone + ":-1:-1");
    for (const auto& [file, identity] : {std::pair{"there.mkv", there}, std::pair{"gone.mkv", gone}}) {
        VmafOptions options;
        options.model_choice = string(custom_model_choice);
        options.custom_model_path = platform::path_text(folder / file);
        const AnalysisRequest request = analysis_request(options, {"vmaf"}, {}, {}, {}, {});
        EXPECT_EQ(required(request.metric("vmaf"), "vmaf").identity().at("parameters").at("custom_model"), identity);
    }
    const ComparisonRecipe recipe;
    EXPECT_EQ(recipe_hash(folder / "there.mkv", folder / "gone.mkv", recipe),
              comparison_hash(there, gone + ":-1:-1", recipe.identity()));
}

TEST(MetricCache, SyntheticPathsPreserveScalerAndDisplayIdentity) {
    const ResampleTarget legacy{1920, "1080p"}, lanczos{1920, "1080p", "lanczos"};
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", legacy), "film [downscale-1080p-upscale].mkv");
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", lanczos), "film [downscale-1080p-lanczos-upscale].mkv");
    EXPECT_EQ(resample_target_to_dict(legacy).dump(), R"({"width":1920,"label":"1080p"})");
    for (const auto& target : {legacy, lanczos}) {
        EXPECT_EQ(resample_target_from_dict(resample_target_to_dict(target)), target);
    }
    json unknown = resample_target_to_dict(lanczos);
    unknown["scaler"] = "../x";  // it goes into a path and FFmpeg's filters
    EXPECT_THROW(resample_target_from_dict(unknown), std::invalid_argument);

    // Only a complete display suffix identifies a companion, including on a grain variant.
    const fs::path film("encodes/film.mkv");
    const auto on_hdr = synthetic_cvvdp_display_variant_path(film, "HDR TV: 1000 nits / P3?");
    EXPECT_EQ(on_hdr, fs::path("encodes/film [CVVDP on HDR TV- 1000 nits - P3-].mkv"));
    EXPECT_EQ(cvvdp_display_variant_parent(on_hdr), film);
    const auto twin = synthetic_film_grain_variant_path(film, false);
    EXPECT_EQ(cvvdp_display_variant_parent(synthetic_cvvdp_display_variant_path(twin, "sdr")), twin);
    EXPECT_EQ(cvvdp_display_variant_parent(film), nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent(twin), nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent("encodes/film [CVVDP on sdr] cut.mkv"), nullopt);
}

// Only the older in-app CPU engine skipped scaling. A tool score or a score with a size mark is reusable.
TEST(MetricCache, ResolutionTestsRejectUnscaledCpuScores) {
    Cache scores;
    const Strings keys{"psnr", "ssimulacra2", "butteraugli"};
    const auto gpu = scores.frame("ssimulacra2");
    VmafOptions options;
    options.resample_test = ResampleTarget{160, "160w"};
    MetricBackends devices{{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
    auto& result = scores.result;
    const auto cpu_scores = [&](const string& version, bool marked) {
        for (const string key : {"ssimulacra2", "butteraugli"}) {
            auto score = gpu;
            score.key = key;
            score.provenance = {key, version, "cpu", score_identity::libjxl_cpu(key), gpu.provenance.parameters};
            auto& params = score.provenance.parameters;
            params["color_tags"] = json(score_identity::cpu_colour_tags).dump();
            if (marked) params[string(score_identity::cpu_resample_via)] = "[160,90]";
            result.metric_results.add(score);
        }
    };
    const auto check = [&](const Strings& expected, bool save) {
        scores.request = analysis_request(options, keys, devices, {}, {}, {});
        result.resample_target = options.resample_test;
        const auto tags = colour_tags(result.source_info, result.distorted_info);
        EXPECT_EQ(reusable_keys(result, scores.request.metrics, devices, [](const string&) { return true; }, tags),
                  expected);
        if (!save) return;
        const auto files = cache_parts::score_files(scores.store(), "butteraugli");
        ASSERT_EQ(files.size(), 1U);
        EXPECT_EQ(read_saved_score(files.front()).value().outdated, expected.size() == 1);
        EXPECT_EQ(scores.found().keys(), expected);
    };
    const string engine(in_app_scoring_version);
    cpu_scores(engine, false);
    check({"psnr"}, true);
    options.resample_test.reset();
    check(keys, true);
    options.resample_test = ResampleTarget{160, "160w"};
    cpu_scores("libjxl 0.12.0", false);
    check(keys, false);
    cpu_scores(engine, true);
    check(keys, false);
    result.metric_results.add(gpu);
    devices.at("ssimulacra2") = Device::gpu;
    check(keys, true);
}

TEST(MetricCache, ExactLumaIsSharedWithPlainPsnr) {
    Cache pair({"psnr"});
    const auto plain = pair.spec("psnr");
    auto luma = plain;
    auto y = pair.frame("psnr");
    luma.key = y.key = "psnr_yuv_y";
    y.exact.assign(y.values.begin(), y.values.end());
    y.exact.at(0) += 1e-7;  // lost by rounding to six decimals
    pair.request.metrics = {luma};
    pair.result.metric_results = only_metric(y);
    const auto dir = pair.store();
    const auto file = metric_path(dir, plain);
    EXPECT_EQ(metric_path(dir, luma), file);
    EXPECT_EQ(npz_files(dir), Paths{file});
    const auto check = [&](const MetricRequestSpec& spec) {
        pair.request.metrics = {spec};
        const auto read = frame_of(pair.found(), spec.key);
        EXPECT_EQ(read.values, y.values);
        EXPECT_EQ(read.exact, y.exact);
    };
    check(plain);
    check(luma);
    auto rounded = y;
    rounded.exact.clear();
    rounded.values.at(0) += 1;
    pair.result.metric_results = only_metric(rounded);
    pair.store();
    check(plain);
    clear_metrics(pair.cache, pair.source, pair.distorted, pair.request.recipe, {luma});
    EXPECT_FALSE(fs::exists(file));
}

TEST(MetricCache, MigrateSeparateLumaFileIntoPlainPsnr) {
    Cache pair({"psnr"});
    const auto plain = pair.spec("psnr");
    pair.request.metrics.clear();
    for (auto key : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}) {
        auto plane = pair.frame("psnr");
        auto spec = plain;
        plane.key = spec.key = key;
        pair.result.metric_results.add(plane);
        pair.request.metrics.push_back(spec);
    }
    const auto dir = pair.store();
    const auto& y = pair.request.metrics.front();
    const auto shared = metric_path(dir, plain);
    const auto legacy = dir / ("psnr_yuv_y_" + metric_identity_hash(y) + ".npz");
    const auto check = [&](const fs::path& expected) {
        const auto row = pair.single();
        std::map<string, SavedScoreFile> files;
        for (const auto& score : row.scores) EXPECT_TRUE(files.emplace(score.key, score).second);
        EXPECT_EQ(files.size(), 4U);
        EXPECT_TRUE(files.contains("psnr_yuv_u") && files.contains("psnr_yuv_v"));
        EXPECT_EQ(files.at("psnr").file, shared);
        EXPECT_EQ(files.at(y.key).file, expected);
        EXPECT_EQ(files.at(y.key).bytes, expected == shared ? 0U : fs::file_size(legacy));
    };
    check(shared);
    fs::copy_file(shared, legacy);
    ASSERT_EQ(saved_index::rebuild(pair.cache), 1);
    check(legacy);
    pair.write({y});
    EXPECT_FALSE(fs::exists(legacy));
    check(shared);
}

// Before #40 there was no verdict. Infer it from the saved lengths and scores.
TEST(MetricCache, AFramePairingVerdictIsSavedOrMadeOnLoad) {
    Cache scores({"psnr"});
    ComparisonResult& result = scores.result;
    result.metric_results = only_metric(scores.frame("psnr"));
    const long long pairs = scored_frame_pairs(result);
    for (VideoInfo* video : {&result.source_info, &result.distorted_info}) {
        video->fps = 24.0;
        video->duration = static_cast<double>(pairs + 10) / 24.0;  // 10 frames more than were scored
    }
    result.frames_short = frames_short_of_lengths(result, true, 1);
    ASSERT_TRUE(result.frames_short);
    result.frames_short->counts_refused = true;
    const auto directory = scores.store();
    EXPECT_EQ(scores.lookup().value().first.frames_short, result.frames_short);
    test::edit_json(directory / "context.json", [](json& context) { context.erase("frames_short"); });
    const auto loaded = scores.lookup().value().first;
    ASSERT_TRUE(loaded.frames_short);
    EXPECT_EQ(loaded.frames_short->scored_pairs, pairs);
    EXPECT_FALSE(loaded.frames_short->counted());
    EXPECT_EQ(frame_pairing_json(loaded).at("status"), "may_be_out_of_sync");
}

TEST(MetricCache, RetryObsoleteFrameCountsExceptForMp4Pairs) {
    auto context = json::parse(legacy_fixture().at("stored").at("context").get<string>());
    auto& saved = context["frames_short"];
    saved = {{"scored_pairs", 200}, {"length_frames", 240}, {"source_frames", 240}, {"test_frames", 240},
             {"source_length", 240}, {"test_length", 240}};
    const auto verdict = [&](const char* source, const char* test) {
        context["source"] = source;
        context["distorted"] = test;
        return cache_parts::comparison_of(context).value().first.frames_short.value();
    };
    const FramesShort counted{200, 240, 240, 240, 240, 240};
    EXPECT_EQ(verdict("s.mp4", "t.MOV"), counted);
    EXPECT_TRUE(verdict("s.avi", "t.mp4").to_count());
    EXPECT_TRUE(verdict("s.mp4", "t.DivX").to_count());
    saved["counts_rule"] = 2;
    const auto stale = verdict("s.mkv", "t.mkv");
    EXPECT_TRUE(stale.to_count());
    EXPECT_EQ(stale.scored_pairs, 200);
    EXPECT_EQ(stale.source_length, 240);
    saved["counts_rule"] = 3;
    EXPECT_EQ(verdict("s.avi", "t.avi"), counted);
    saved = {{"scored_pairs", 200}, {"length_frames", 240}, {"counts_refused", true}};
    EXPECT_TRUE(verdict("s.264", "t.mp4").to_count());
    EXPECT_TRUE(verdict("s.mov", "t.m4v").counts_refused);
}

// Two frames per second. Score values identify the original frame, even after a lead or trim.
struct Timeline : Cache {
    explicit Timeline(int source_frames = 4, int test_frames = 4)
        : Cache({"vmaf", "psnr", "ssimulacra2", "cvvdp"}), original(result.metric_results) {
        result.source_info.fps = result.distorted_info.fps = result.fps = 2;
        result.source_info.nb_frames = source_frames;
        result.distorted_info.nb_frames = test_frames;
        result.metric_results = {};
    }
    MetricResultSet original;
    void add(const string& key, const vector<int>& frames, const string& mark = {}) {
        auto metric = frame_of(original, key);
        metric.frame = frames;
        metric.time.clear();
        metric.values.clear();
        for (int number : frames) {
            metric.time.push_back(number / 2.0);
            metric.values.push_back(40.0f + static_cast<float>(number));
            if (key == "psnr") metric.exact.push_back(40.0000001 + number);
        }
        if (!mark.empty()) metric.provenance.parameters["range_frames"] = mark;
        result.metric_results.add(metric);
    }
    void windows(vector<int> frames, vector<float> values, int reached = 0) {
        auto sequence = sequence_of(original);
        sequence.frame = frames;
        sequence.time.clear();
        for (int number : frames) sequence.time.push_back(number / 2.0);
        sequence.values = values;
        if (reached) sequence.provenance.parameters["cvvdp_frames_reached"] = std::to_string(reached);
        result.metric_results.add(sequence);
    }
    ComparisonRecipe range(int start, int end, RangeUnit unit = RangeUnit::seconds) const {
        auto recipe = request.recipe;
        recipe.range_start = start;
        recipe.range_end = end;
        recipe.range_unit = unit;
        return recipe;
    }
    ComparisonResult cut(const ComparisonRecipe& recipe, const StringSet& again = {}) const {
        return load_result(cache, source, distorted, recipe, request.metrics, request.metric_backends, {}, again)
            .value().first;
    }
};

void expect_frames(const MetricResultSet& scores, const string& key, vector<int> frames, vector<float> values,
                   const string& mark) {
    SCOPED_TRACE(key + " " + mark);
    const auto metric = frame_of(scores, key);
    EXPECT_EQ(metric.frame, frames);
    EXPECT_EQ(metric.values, values);
    ASSERT_EQ(metric.time.size(), frames.size());
    for (std::size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(metric.time[i], frames[i] / 2.0);
        if (key == "psnr") {
            EXPECT_EQ(metric.exact.at(i), 40.0000001 + frames[i]);
        }
    }
    EXPECT_EQ(metric.provenance.parameters.at("range_frames"), mark);
}

void expect_windows(const MetricResultSet& scores, vector<int> frames, vector<float> values, const string& mark,
                    double pooled) {
    SCOPED_TRACE(mark);
    const auto sequence = sequence_of(scores);
    EXPECT_EQ(sequence.frame, frames);
    EXPECT_EQ(sequence.values, values);
    EXPECT_EQ(sequence.score, pooled);
    EXPECT_EQ(sequence.provenance.parameters.at("range_frames"), mark);
    EXPECT_FALSE(sequence.provenance.parameters.contains("cvvdp_frames_reached"));
}

TEST(MetricCache, LegacyDurationNeedsVmafMotionLookahead) {
    const auto limited = [](int seconds, const vector<int>& frames) {
        Timeline t;
        t.request.recipe = t.range(0, seconds);
        for (auto key : {"vmaf", "psnr"}) t.add(key, frames);
        t.windows({0, 2}, {8.5f, 9});
        t.store();
        return t.found();
    };
    const auto complete = limited(1, {0, 1, 2, 3});
    for (auto key : {"vmaf", "psnr"}) expect_frames(complete, key, {0, 1}, {40, 41}, "[0,2]");
    expect_windows(complete, {0}, {8.5f}, "[0,2]", pool_cvvdp_windows({{0, 2, 8.5f}}));
    const auto short_run = limited(1, {0, 1});
    EXPECT_FALSE(short_run.has("vmaf"));
    expect_frames(short_run, "psnr", {0, 1}, {40, 41}, "[0,2]");
    const auto partial = limited(2, {0, 1, 2});
    EXPECT_FALSE(partial.has("psnr"));
    EXPECT_TRUE(partial.has("cvvdp"));
}

TEST(MetricCache, ExplicitRangeNeverSuppliesWholeVideo) {
    Timeline t;
    t.add("vmaf", {0, 1}, "[0,2]");
    t.store();
    EXPECT_FALSE(t.lookup());
    t.request.recipe = t.range(1, 2);
    t.add("psnr", {0, 1});  // legacy unmarked score can't start in the middle
    t.store();
    const auto saved = t.found();
    EXPECT_EQ(saved.keys(), Strings{"vmaf"});
    expect_frames(saved, "vmaf", {0, 1}, {40, 41}, "[0,2]");
}

TEST(MetricCache, WholeRunSlicesRequireKnownFinalWindowLength) {
    Timeline t;
    for (auto key : {"vmaf", "psnr"}) t.add(key, {0, 1, 2, 3});
    t.windows({0, 2}, {8.5f, 9});
    t.result.scored_bit_rate = 1234;
    t.store();
    const auto last = t.range(1, 2);
    const auto tail = t.range(1, 0);
    EXPECT_FALSE(t.cut(last).has_metric("cvvdp"));
    EXPECT_FALSE(t.cut(tail).has_metric("cvvdp"));
    expect_windows(t.cut(t.range(0, 1)).metric_results, {0}, {8.5f}, "[0,2]", pool_cvvdp_windows({{0, 2, 8.5f}}));

    t.windows({0, 2}, {8.5f, 9}, 4);
    t.store();
    ASSERT_EQ(t.lookup().value().first.scored_bit_rate, 1234);
    for (const auto& recipe : {last, tail, t.range(900, 2000, RangeUnit::milliseconds)}) {
        SCOPED_TRACE(recipe.identity().dump());
        const auto cut = t.cut(recipe);
        EXPECT_EQ(cut.compared_frame_count, 2);
        EXPECT_FALSE(cut.scored_bit_rate);
        const string mark = recipe.range_end ? "[2,4]" : "[2,null]";
        for (auto key : {"psnr", "vmaf"}) expect_frames(cut.metric_results, key, {2, 3}, {42, 43}, mark);
    }
    const auto again = t.cut(last, {"vmaf"});
    EXPECT_FALSE(again.has_metric("vmaf"));
    expect_windows(again.metric_results, {2}, {9}, "[2,4]", pool_cvvdp_windows({{2, 2, 9}}));

    // A different crop on the saved range blocks all scores from the whole comparison.
    t.request.recipe = last;
    t.result.source_crop = CropBox{100, 100, 2, 2};
    t.result.metric_results = only_metric(frame_of(again.metric_results, "psnr"));
    t.store();
    EXPECT_EQ(t.found().keys(), Strings{"psnr"});
}

TEST(MetricCache, LeadAlignsFrameScoresAndPartialCvvdpWindows) {
    for (int length : {8, 5}) {
        SCOPED_TRACE(length);
        Timeline t(8, length);
        t.request.recipe.leads.source = 3;
        if (length == 8) {
            t.add("psnr", {3, 4, 5, 6, 7}, "[3,null]");
            t.add("vmaf", {3, 4, 5, 6, 7}, "[4,null]");
            t.add("ssimulacra2", {3, 4, 5, 6, 7}, "[3,8]");
        } else {
            t.result.leads.source = 3;  // test consists of reference frames 3 through 7
        }
        t.windows({3, 4, 6}, {7, 8, 9}, 8);
        t.store();
        const auto last = t.cut(t.range(6, 8, RangeUnit::frames)).metric_results;
        const auto early = t.cut(t.range(2, 6, RangeUnit::frames)).metric_results;
        expect_windows(last, {6}, {9}, "[6,8]", pool_cvvdp_windows({{6, 2, 9}}));
        expect_windows(early, {3, 4}, {7, 8}, "[3,6]", pool_cvvdp_windows({{3, 1, 7}, {4, 2, 8}}));
        if (length == 5) continue;
        const auto whole = t.found();
        for (const auto* set : {&whole, &last, &early}) EXPECT_EQ(set->keys(), (Strings{"psnr", "cvvdp"}));
        expect_frames(whole, "psnr", {3, 4, 5, 6, 7}, {43, 44, 45, 46, 47}, "[3,null]");
        expect_frames(last, "psnr", {6, 7}, {46, 47}, "[6,8]");
        expect_frames(early, "psnr", {3, 4, 5}, {43, 44, 45}, "[3,6]");
    }
}

TEST(MetricCache, SampledRunsRequireAlignedLeadAndCannotBeCut) {
    for (bool lead : {false, true}) {
        SCOPED_TRACE(lead);
        Timeline t(lead ? 8 : 4, lead ? 8 : 4);
        for (auto& spec : t.request.metrics) {
            if (spec.coverage) spec.coverage = FrameCoverage{"sampled", 2};
        }
        if (lead) {
            t.request.recipe.leads.source = 3;
            t.request.recipe.leads.test = 2;
            t.add("psnr", {4, 6}, "[4,null]");
            t.add("ssimulacra2", {4, 6}, "[3,null]");
        } else {
            t.add("psnr", {0, 2});
        }
        t.store();
        const auto scores = t.found();
        EXPECT_EQ(scores.keys(), Strings{"psnr"});
        if (lead) {
            expect_frames(scores, "psnr", {4, 6}, {44, 46}, "[4,null]");
        } else {
            t.request.recipe = t.range(1, 2);
            EXPECT_FALSE(t.lookup());
        }
    }
}

TEST(MetricCache, WithdrawalMatchesWrittenFilesAndValues) {
    LegacyPair scores;
    scores.request.metrics = {scores.spec("psnr"), scores.spec("ssimulacra2")};
    const auto written = scores.write(scores.request.metrics);
    const auto psnr = metric_path(scores.directory("t.mp4"), scores.spec("psnr"));
    ASSERT_EQ(written.size(), 2U);
    auto score = scores.frame("ssimulacra2");
    const auto original = only_metric(score);
    score.values.at(0) -= 1.0f;
    EXPECT_TRUE(withdraw_scores(original, {}).empty());
    EXPECT_TRUE(withdraw_scores(only_metric(score), written).empty());
    EXPECT_EQ(scores.found().keys(), (Strings{"psnr", "ssimulacra2"}));
    EXPECT_TRUE(withdraw_scores(original, written).empty());
    EXPECT_EQ(scores.found().keys(), Strings{"psnr"});
    touch(psnr, "not a score file");
    EXPECT_EQ(withdraw_scores(only_metric(scores.frame("psnr")), written), (WrittenScores{{psnr, "psnr"}}));
    EXPECT_TRUE(fs::exists(psnr));
}

TEST(MetricCache, QueuedWithdrawalPreservesRetry) {
    LegacyPair scores;
    scores.request.metrics = {scores.spec("psnr"), scores.spec("ssimulacra2")};
    scores.result.source = scores.source;
    scores.result.distorted = scores.distorted;
    const auto original = std::make_shared<ComparisonResult>(scores.result);
    auto replacement = scores.frame("ssimulacra2");
    const auto withdrawn = only_metric(replacement);
    replacement.values.at(0) -= 1.0f;
    const SaveTarget target{scores.cache, scores.result.distorted, scores.request.recipe, "t", scores.request.metrics};
    WriteQueue queue;
    int saved = 0;
    RunEventSink sink = [&](RunEvent event) {
        EXPECT_TRUE(std::holds_alternative<run_events::ScoresSaved>(event));
        if (++saved == 1) throw 1;
    };
    RunSaves run(queue, sink);
    run.save(0, target, original);
    run.take_back(0, withdrawn);
    run.end();
    EXPECT_EQ(scores.found().keys(), Strings{"psnr"});
    run.save(0, target, original);
    run.take_back(0, withdrawn);
    scores.result.metric_results = only_metric(replacement);
    run.save(0, target, std::make_shared<ComparisonResult>(scores.result));
    run.end();
    ASSERT_EQ(saved, 3);
    const auto retried = scores.found();
    EXPECT_EQ(frame_of(retried, "ssimulacra2").values, replacement.values);
    EXPECT_TRUE(retried.has("psnr"));
}

// Y aliases an earlier plain score, even if this run also saved the plain key.
TEST(MetricCache, AYuvMetricsWithdrawnYLeavesThePlainMetricSavedBefore) {
    for (const string plain : {"vmaf", "ms_ssim"}) {
        const string luma = plain + "_yuv_y";
        SCOPED_TRACE(luma);
        Cache scores({"psnr"});
        FrameMetricResult own = scores.frame("psnr");
        MetricRequestSpec plain_spec = scores.spec("psnr");
        own.key = plain_spec.key = plain;
        auto luma_spec = plain_spec;
        luma_spec.key = luma;
        scores.result.metric_results = only_metric(own);
        scores.request.metrics = {plain_spec};
        const auto file = metric_path(scores.store(), plain_spec);
        own.key = luma;
        scores.result.metric_results.add(own);
        const auto withdrawn = only_metric(own);
        for (const Specs& asked : {vector{luma_spec}, {plain_spec, luma_spec}}) {
            const WrittenScores written = scores.write(asked);
            EXPECT_EQ(written.size(), asked.size() - 1);
            EXPECT_TRUE(withdraw_scores(withdrawn, written).empty());
            EXPECT_TRUE(fs::exists(file));
        }
    }
}

class ScalerReuse : public ::testing::Test, protected LegacyPair {
protected:
    ComparisonRecipe automatic = request.recipe, source_only = automatic, lanczos = automatic, bilinear = automatic;
    ComparisonResult whole_test = result, unscaled = result;

    ScalerReuse() {
        source_only.crop_mode = CropMode::source_only;
        lanczos.scale_algorithm = "lanczos";
        bilinear.scale_algorithm = "bilinear";
        whole_test.distorted_crop = CropBox{1920, 1080, 0, 0};
        unscaled.source_crop.reset();
    }
    auto load(const ComparisonRecipe& recipe, const StringSet& again = {}) const { return read(cache, recipe, again); }
    auto save(const ComparisonRecipe& recipe, const ComparisonResult& made) const { return put(cache, recipe, made); }
    auto named(const ComparisonRecipe& recipe) const { return root() / recipe_hash(source, distorted, recipe); }
    auto clear(const ComparisonRecipe& recipe) const {
        return clear_metrics(cache, source, distorted, recipe, request.metrics);
    }
    ComparisonResult psnr(float value) const {
        auto score = frame("psnr");
        score.values.at(0) = value;
        auto copy = whole_test;
        copy.metric_results = only_metric(score);
        return copy;
    }
    void expect_psnr(const ComparisonRecipe& recipe, float first, std::size_t count = 1) const {
        SCOPED_TRACE(recipe.identity().dump());
        const auto loaded = load(recipe);
        ASSERT_EQ(metric_count(loaded), count);
        EXPECT_EQ(frame_of(loaded.value().first.metric_results, "psnr").values.at(0), first);
    }
    // v2.4–v3.1.1 sometimes renamed another scaler's folder. Keep the original context intact.
    void misplace(const ComparisonRecipe& recipe, const ComparisonResult& made, const ComparisonRecipe& under) const {
        const auto saved = put(folder / "elsewhere", recipe, made);
        fs::create_directories(root());
        fs::rename(saved, named(under));
    }
    void expect_folders(std::size_t listed, std::size_t files) const {
        EXPECT_EQ(list().size(), listed);
        std::size_t total = 0;
        for (const auto& entry : fs::recursive_directory_iterator(cache)) {
            if (entry.path().extension() == ".npz") ++total;  // count set-aside scores too
        }
        EXPECT_EQ(total, files);
    }
};

TEST_F(ScalerReuse, AutoCanSupplySourceOnlyWhenItKeptTheTestFrame) {
    save(automatic, whole_test);
    const auto loaded = load(source_only).value().first;
    EXPECT_EQ(loaded.source_crop, result.source_crop);
    EXPECT_FALSE(loaded.distorted_crop);
    EXPECT_EQ(loaded.metric_results.keys(), result.metric_results.keys());
    const auto again = load(source_only, {"vmaf"}).value().first;
    EXPECT_FALSE(again.has_metric("vmaf"));
    EXPECT_EQ(again.metric_results.keys().size(), request.metrics.size() - 1);

    auto own = psnr(1);
    own.source_crop = CropBox{1920, 804, 0, 138};
    save(source_only, own);
    expect_psnr(source_only, 1);  // conflicting bars
    save(source_only, psnr(1));
    expect_psnr(source_only, 1, request.metrics.size());
}

TEST_F(ScalerReuse, ReuseRespectsDirectionAndResolutionTests) {
    auto cropped = result;
    cropped.distorted_crop = result.source_crop;
    save(automatic, cropped);
    EXPECT_FALSE(load(source_only));
    put(folder / "reverse", source_only, whole_test);
    EXPECT_FALSE(read(folder / "reverse", automatic));

    automatic.resample_test = source_only.resample_test = ResampleTarget{1280, "720p"};
    save(automatic, cropped);
    const auto tested = load(source_only);
    ASSERT_EQ(metric_count(tested), request.metrics.size());
    EXPECT_EQ(tested->first.distorted_crop, result.source_crop);
}

TEST_F(ScalerReuse, UnscaledScoresCanChangeScalerOrDirection) {
    save(automatic, unscaled);
    const auto other = load(lanczos).value().first;
    EXPECT_EQ(other.scale_algorithm, "lanczos");
    EXPECT_FALSE(other.source_crop);
    EXPECT_EQ(metric_count(load(lanczos, {"vmaf"})), request.metrics.size() - 1);
    auto up = automatic;
    up.scale_direction = ScaleDirection::distorted_to_source;
    EXPECT_EQ(load(up).value().first.scale_direction, up.scale_direction);

    auto own = psnr(1);
    own.distorted_crop = result.source_crop;
    save(lanczos, own);
    expect_psnr(lanczos, 1);
    own.source_crop.reset();
    own.distorted_crop.reset();
    save(lanczos, own);
    expect_psnr(lanczos, 1, request.metrics.size());
}

TEST_F(ScalerReuse, OldAndNewFolderNamesRespectScaling) {
    const auto dir = save(lanczos, result);
    for (const auto& other : {automatic, bilinear}) {
        EXPECT_FALSE(load(other));
        EXPECT_EQ(clear(other), 0);
    }
    EXPECT_EQ(recipe_directory(cache, source, distorted, lanczos), dir);
    EXPECT_EQ(metric_count(load(lanczos)), request.metrics.size());

    // Early versions explicitly included bicubic in the folder hash.
    auto identity = automatic.identity();
    identity["scale_algorithm"] = "bicubic";
    const auto old = comparison_hash(file_identity(source), file_identity(distorted), identity);
    for (bool scaled : {true, false}) {
        const auto base = folder / (scaled ? "scaled" : "same");
        const auto now = put(base, automatic, scaled ? result : unscaled);
        fs::rename(now, now.parent_path() / old);
        EXPECT_EQ(metric_count(read(base, lanczos)), scaled ? 0U : request.metrics.size());
        EXPECT_EQ(metric_count(read(base, automatic)), request.metrics.size());
    }
}

TEST_F(ScalerReuse, RankScoresAcrossFoldersAndFilterRecalculatedDisplays) {
    save(automatic, whole_test);
    auto cpu = frame("ssimulacra2");
    cpu.provenance = {"ssimulacra2", "libjxl 0.11", "cpu", score_identity::libjxl_cpu("ssimulacra2"),
                      cpu.provenance.parameters};
    cpu.provenance.parameters["color_tags"] = json(score_identity::cpu_colour_tags).dump();
    result.metric_results = only_metric(cpu);
    const auto dir = save(source_only, result);
    for (bool recalculate : {false, true}) {
        const StringSet again = recalculate ? StringSet{"ssimulacra2", "cvvdp"} : StringSet{};
        const auto scores = load(source_only, again).value().first.metric_results;
        EXPECT_EQ(frame_of(scores, "ssimulacra2").provenance.compute_backend, recalculate ? "cpu" : "gpu");
        EXPECT_EQ(displays(source_only, again).value().scores.size(), recalculate ? 0U : 1U);
    }
    touch(dir / "context.json", "[]");
    const auto fallback = load(source_only).value().first.metric_results;
    EXPECT_EQ(fallback.keys().size(), request.metrics.size());
    EXPECT_EQ(frame_of(fallback, "ssimulacra2").provenance.compute_backend, "gpu");
}

TEST_F(ScalerReuse, MisplacedScoresAnswerOnlyTheirOwnRecipeAndMoveBackAtSave) {
    misplace(lanczos, whole_test, automatic);
    auto range = automatic;
    range.range_end = 2;
    for (const auto& other : {automatic, range, source_only}) EXPECT_FALSE(load(other));
    EXPECT_TRUE(displays(automatic).value().scores.empty());
    EXPECT_EQ(displays(lanczos).value().scores.size(), 1U);

    StreamReads reads;
    int delivered = 0;
    const auto cancelled = lookup_with_displays(
        cache, source, distorted, {lanczos, request.metrics, request.metric_backends}, {}, {}, &reads,
        [&](CachedComparison&& answer) {
            EXPECT_EQ(answer.first.metric_results.keys().size(), request.metrics.size());
            ++delivered;
            reads.cancel.cancel();
        });
    EXPECT_EQ(delivered, 1);
    EXPECT_FALSE(cancelled);
    EXPECT_EQ(save(lanczos, psnr(1)), named(lanczos));
    EXPECT_FALSE(fs::exists(named(automatic)));
    EXPECT_EQ(save(automatic, psnr(2)), named(automatic));
    expect_psnr(automatic, 2);
    expect_psnr(lanczos, 1, request.metrics.size());
}

class ConflictingScaler : public ScalerReuse, public ::testing::WithParamInterface<bool> {};

TEST_P(ConflictingScaler, ClearingPreservesBothVersions) {
    misplace(lanczos, psnr(1), automatic);
    misplace(lanczos, psnr(2), lanczos);
    if (GetParam()) touch(named(lanczos) / "context.json", "{");
    EXPECT_EQ(clear(automatic), 0);
    EXPECT_FALSE(fs::exists(named(automatic)));
    expect_psnr(lanczos, 1);
    expect_folders(1, 2);
}

INSTANTIATE_TEST_SUITE_P(DamagedDestination, ConflictingScaler, ::testing::Bool());

TEST_F(ScalerReuse, SaveRestoresEachRecipeThroughTwoRenames) {
    misplace(lanczos, psnr(1), automatic);
    misplace(bilinear, psnr(3), lanczos);
    EXPECT_FALSE(load(automatic));
    expect_psnr(lanczos, 1);
    expect_psnr(bilinear, 3);
    save(automatic, psnr(2));
    expect_psnr(automatic, 2);
    expect_psnr(lanczos, 1);
    expect_psnr(bilinear, 3);
    expect_folders(3, 3);
}

TEST_F(ScalerReuse, PreferOriginalToFolderWithMixedScores) {
    auto mixed = psnr(3);
    mixed.metric_results.add(frame("ssimulacra2"));
    misplace(lanczos, psnr(1), automatic);
    misplace(lanczos, mixed, lanczos);
    expect_psnr(lanczos, 1);
    save(automatic, psnr(2));
    expect_psnr(lanczos, 1);
    expect_folders(2, 4);
}

TEST_F(ScalerReuse, BlockedRestorationKeepsScoresInPlace) {
    misplace(lanczos, psnr(1), automatic);
    misplace(lanczos, psnr(3), lanczos);
    touch(root() / ".replaced", "");
    whole_test.metric_results = only_metric(frame("ssimulacra2"));
    EXPECT_EQ(save(lanczos, whole_test), named(automatic));
    expect_psnr(lanczos, 1, 2);
    EXPECT_THROW(save(automatic, psnr(2)), std::runtime_error);
    EXPECT_EQ(npz_files(named(automatic)).size() + npz_files(named(lanczos)).size(), 3U);
}

TEST_F(ScalerReuse, NeitherSaveNorClearCanClaimUnreadableContext) {
    misplace(lanczos, psnr(1), automatic);
    const auto context = named(automatic) / "context.json";
    fs::rename(context, folder / "kept.json");
    fs::create_directory(context);
    for (const auto& asked : {automatic, lanczos}) {
        EXPECT_THROW(save(asked, psnr(2)), std::runtime_error);
        EXPECT_THROW(clear(asked), std::runtime_error);
    }
    fs::remove(context);
    fs::rename(folder / "kept.json", context);
    EXPECT_FALSE(load(automatic));
    expect_psnr(lanczos, 1);

    cache = folder / "other";
    fs::create_directories(named(lanczos) / "context.json");
    EXPECT_EQ(save(automatic, psnr(2)), named(automatic));
}

TEST_F(ScalerReuse, MisplacedScoresSurviveAnotherSaveAndCanShareUnscaledPictures) {
    misplace(lanczos, whole_test, automatic);
    save(automatic, psnr(2));
    expect_psnr(automatic, 2);
    EXPECT_EQ(metric_count(load(lanczos)), request.metrics.size());
    cache = folder / "same";
    misplace(lanczos, unscaled, automatic);
    EXPECT_EQ(metric_count(load(automatic)), request.metrics.size());
}

#ifdef _WIN32
// Deny other readers and writers until release, including on a failed assertion.
class HeldFile {
public:
    explicit HeldFile(const fs::path& file, int sharing = _SH_DENYRW) {
        if (_wsopen_s(&fd_, file.c_str(), _O_RDONLY | _O_BINARY, sharing, 0)) fd_ = -1;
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
#endif

// Compare filenames and metadata byte for byte, except the build stamp and black-bar rule added later.
TEST(MetricCache, StoresAResultAsThePythonApp) {
    for (const auto* name : {"stored", "stored_resolution_test"}) {
        SCOPED_TRACE(name);
        const LegacyPair pair(name);
        const auto& stored = pair.stored;
        const auto dir = pair.put(pair.cache, pair.request.recipe, pair.result, stored.at("label"));
        auto context = test::read_json(dir / "context.json");
        EXPECT_EQ(context.at("saved_by"), build_stamp());
        EXPECT_EQ(context.at("black_bars_rule"), black_bars_rule_version);
        context.erase("saved_by");
        context.erase("black_bars_rule");
        EXPECT_EQ(python_json_compact(context), stored.at("context").get<string>());
        json files = json::object();
        for (const auto& file : npz_files(dir)) {
            const auto arrays = read_npz(file).value();
            files[platform::path_text(file.filename())] = npy_text_value(arrays.at("metadata")).value();
        }
        EXPECT_EQ(files, stored.at("files"));
        const auto loaded = pair.read(pair.cache, pair.request.recipe);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->first.resample_target, pair.result.resample_target);
        expect_loaded(loaded, stored.at("result").at("metrics"), stored.at("label"));
    }
}

TEST(MetricCache, AReferenceCanBeTouchedButNotReplacedOrRemoved) {
    const Cache scores;
    const auto& folder = scores.folder;
    const auto first = scores.save("t.mp4", "here.mp4", "here");
    change_time(scores.distorted, 1h);
    const auto second = scores.save("t.mp4", "other.mp4", "other");
    EXPECT_FALSE(saved_file_at(first, false, scores.distorted));
    EXPECT_TRUE(saved_file_at(second, false, scores.distorted));
    EXPECT_TRUE(saved_file_at(first, true, folder / "here.mp4"));
    change_time(folder / "here.mp4", -1h);
    touch(folder / "other.mp4", "another file, of another size");
    EXPECT_TRUE(reference_where_saved(first));
    EXPECT_FALSE(reference_where_saved(second));
    EXPECT_FALSE(saved_file_at(second, true, folder / "other.mp4"));
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& row : rows) EXPECT_EQ(row.reference_found, row.label == "here") << row.label;
    fs::remove(folder / "other.mp4");
    EXPECT_FALSE(reference_where_saved(second));
    EXPECT_FALSE(saved_file_at(second, true, folder / "other.mp4"));
}

TEST(MetricCache, CleanupBySaveDateIncludesMissingAndUnreadableComparisons) {
    const Cache scores;
    const auto old = scores.save("t.mp4", "old.mp4");
    const auto missing = scores.save("t.mp4", "gone.mp4");
    const auto fresh = scores.save("t.mp4", "new.mp4");
    const auto broken = scores.root() / "unreadable";
    fs::copy(old, broken);
    fs::remove(scores.folder / "gone.mp4");
    touch(broken / "context.json", "{");
    for (const auto& dir : {old, missing, broken}) change_score_times(dir, -40 * 24h);
    change_time(old / "identity.json", 41 * 24h);  // a later fingerprint must not change the save date
    saved_index::changed(old);
    const auto summary = cache_summary(scores.cache);
    ASSERT_EQ(summary.saved.size(), 4U);
    EXPECT_EQ(summary.saved.front().folder, fresh);
    EXPECT_GT(summary.saved.back().bytes, 0U);
    const auto now = summary.saved.front().saved;
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows.front().folder, fresh);
    auto chosen = list_saved_comparisons(scores.cache, {}, ReferenceCheck::now, UnreadableSaves::listed);
    ASSERT_EQ(chosen.size(), 4U);
    std::erase_if(chosen, [&](const auto& row) { return row.saved < now - 50 * 24h || row.saved >= now - 30 * 24h; });
    ASSERT_EQ(chosen.size(), 3U);
    EXPECT_EQ(std::count_if(chosen.begin(), chosen.end(), [](const auto& row) { return !row.reference_found; }), 2);
    EXPECT_EQ(delete_saved_comparisons(scores.cache, chosen), vector<bool>(3, true));
    for (const auto& dir : {old, missing, broken}) EXPECT_FALSE(fs::exists(dir));
    EXPECT_TRUE(fs::exists(fresh / "context.json"));
}

TEST(MetricCache, ListsFrameAndSequenceScoresAndSkipsUnreadableChoice) {
    Cache scores({"vmaf", "cvvdp"});
    const auto saved = scores.store();
    const auto first = scores.single();
    EXPECT_EQ(first.source, scores.source);
    EXPECT_EQ(first.distorted, scores.distorted);
    EXPECT_EQ(first.keys(), (Strings{"vmaf", "cvvdp"}));
    const auto [result, label] = load_saved_comparison(first).value();
    EXPECT_EQ(label, "t.mp4");
    EXPECT_EQ(frame_of(result.metric_results, "vmaf").values, scores.frame("vmaf").values);
    const auto sequence = sequence_of(result.metric_results);
    const auto expected = sequence_of(scores.result.metric_results);
    EXPECT_EQ(sequence.score, expected.score);
    EXPECT_EQ(sequence.values, expected.values);

    const auto broken = saved / "vmaf_ffff.npz";
    touch(broken, "not a score");
    change_time(broken, 5min);
    saved_index::changed(saved);
    const auto newest = scores.single();
    const auto files = score_files_in_load_order(newest, "vmaf", {});
    ASSERT_EQ(files.size(), 2U);
    EXPECT_EQ(files[0]->file, broken);
    EXPECT_FALSE(read_saved_score(broken));
    const auto chosen = load_saved_comparison(newest, {{"vmaf", broken}}).value();
    EXPECT_EQ(frame_of(chosen.first.metric_results, "vmaf").values, scores.frame("vmaf").values);
}

TEST(MetricCache, DeletingAComparisonNeverFollowsLinksOrPartlyDeletesHeldScores) {
    Cache scores({"vmaf", "cvvdp"});
    const auto dir = scores.store();
    const auto row = scores.single();
    const auto remove = [&](const SavedComparison& item) {
        return delete_saved_comparisons(scores.cache, {item});
    };
    auto outside = row;
    outside.folder = scores.source;
    EXPECT_EQ(remove(outside), vector<bool>{false});
    EXPECT_TRUE(fs::exists(scores.source));

    const auto aside = scores.root() / ".deleted";
    const auto keep = scores.folder.write("pointed/keep.txt", "keep");
    fs::remove_all(aside);
    std::error_code error;  // Windows may not allow symlinks
    fs::create_directory_symlink(keep.parent_path(), aside, error);
    if (!error) {
        EXPECT_EQ(remove(row), vector<bool>{false});
        EXPECT_TRUE(fs::exists(keep));
        EXPECT_TRUE(fs::exists(dir / "context.json"));
        fs::remove(aside);
    }
#ifdef _WIN32
    {
        const HeldFile held(row.scores.at(0).file, _SH_DENYNO);
        ASSERT_TRUE(held.open());
        EXPECT_EQ(remove(row), vector<bool>{false});
        EXPECT_TRUE(fs::exists(dir / "context.json"));
        EXPECT_EQ(scores.single().scores.size(), 2U);
    }
    // A previous failed deletion under the same name must not block the new one.
    const auto leftover = aside / dir.filename();
    fs::create_directories(leftover);
    touch(leftover / "vmaf_0.npz", "held");
    const HeldFile still_open(leftover / "vmaf_0.npz", _SH_DENYNO);
    ASSERT_TRUE(still_open.open());
#endif
    EXPECT_EQ(remove(row), vector<bool>{true});
    EXPECT_FALSE(fs::exists(dir));
    EXPECT_TRUE(scores.list().empty());
}

TEST(MetricCache, ChosenFileComesFirstWithoutReorderingTheRest) {
    SavedComparison row;
    row.scores = {{"a", "vmaf", {}, 0}, {"b", "psnr", {}, 0}, {"c", "vmaf", {}, 0}, {"d", "vmaf", {}, 0}};
    const auto order = [&](const std::map<string, fs::path>& choice) {
        Paths paths;
        for (const auto* file : score_files_in_load_order(row, "vmaf", choice)) paths.push_back(file->file);
        return paths;
    };
    const Paths original{"a", "c", "d"};
    EXPECT_EQ(order({}), original);
    EXPECT_EQ(order({{"vmaf", "c"}}), (Paths{"c", "a", "d"}));
    EXPECT_EQ(order({{"vmaf", "missing"}, {"psnr", "d"}}), original);
}

TEST(MetricCache, CancelledCountAndListingCanRetry) {
    const Cache scores;
    scores.save("a.mp4");
    scores.save("b.mp4");
    const auto stopped = cache_summary(scores.cache, [] { return true; });
    EXPECT_EQ(stopped.comparisons, 0);
    EXPECT_TRUE(stopped.saved.empty());
    test::remove_index(scores.cache);
    int asked = 0;
    const auto cancel = [&] { return ++asked > 1; };
    EXPECT_TRUE(list_saved_comparisons(scores.cache, cancel).empty());
    EXPECT_EQ(scores.list().size(), 2U);
    EXPECT_EQ(cache_summary(scores.cache).comparisons, 2);
    asked = 0;
    EXPECT_EQ(list_saved_comparisons(scores.cache, cancel, ReferenceCheck::later).size(), 2U);
    EXPECT_EQ(asked, 0);
}

TEST(MetricCache, DeferredReferenceChecksCanBeCancelled) {
    Cache scores;
    scores.seed();
    scores.save("c.mp4", "r.mp4");
    fs::remove(scores.source);
    for (bool defer : {true, false}) {
        SCOPED_TRACE(defer);
        const auto when = defer ? ReferenceCheck::later : ReferenceCheck::now;
        const auto rows = list_saved_comparisons(scores.cache, {}, when);
        ASSERT_EQ(rows.size(), 3U);
        vector<bool> expected;
        for (const auto& row : rows) {
            expected.push_back(row.source.filename() == "r.mp4");
            EXPECT_EQ(row.reference_checked, !defer);
            EXPECT_EQ(row.reference_found, defer || expected.back());
        }
        if (!defer) fs::remove(scores.folder / "r.mp4");  // already checked
        EXPECT_EQ(references_found(rows), expected);
        if (defer) {
            EXPECT_TRUE(references_found(rows, [] { return true; }).empty());
        }
    }
}

TEST(MetricCache, ListingTracksNotifiedAndExternalChanges) {
    Cache scores;
    scores.seed();
    scores.save("c.mp4");
    EXPECT_EQ(scores.list().size(), 3U);
    fs::copy(scores.directory("a.mp4"), scores.root() / "copied");
    fs::remove_all(scores.directory("b.mp4"));
    Strings names;
    for (const auto& row : scores.list()) names.push_back(row.label);
    std::sort(names.begin(), names.end());
    EXPECT_EQ(names, (Strings{"a.mp4", "a.mp4", "c.mp4"}));
}

// #286. Change the scores between reading two folders to catch a stale overwrite.
enum class DuringScan { clear, rebuild, erase };

void change_during_reading(DuringScan action) {
    const bool erase = action == DuringScan::erase;
    const Cache scores(erase ? Strings{"vmaf"} : Strings{"vmaf", "psnr"});
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    auto before = scores.list();
    ASSERT_EQ(before.size(), 2U);
    if (before[1].folder < before[0].folder) std::swap(before[0], before[1]);
    int calls = 0;
    const auto between_folders = [&] {
        if (++calls != 2) return false;
        if (erase) {
            EXPECT_EQ(delete_saved_comparisons(cache, {before.front()}), vector<bool>{true});
        } else {
            for (const char* name : {"a.mp4", "b.mp4"}) {
                const auto path = scores.folder / name;
                clear_metrics(cache, scores.source, path, scores.request.recipe, {scores.spec("psnr")});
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
    const auto listed = scores.list();
    ASSERT_EQ(listed.size(), 2U);
    for (const auto& row : listed) EXPECT_EQ(row.keys(), Strings{"vmaf"}) << row.label;
}

TEST(MetricCache, ClearingDuringFirstListing) { change_during_reading(DuringScan::clear); }
TEST(MetricCache, ClearingDuringRebuild) { change_during_reading(DuringScan::rebuild); }
TEST(MetricCache, DeletingDuringFirstListing) { change_during_reading(DuringScan::erase); }

TEST(MetricCache, InterruptedSaveKeepsItsMarkUntilCompleted) {
    Cache scores;
    const auto saved = scores.save("a.mp4");
    const auto initial = scores.single();
    ASSERT_EQ(initial.scores.size(), 1U);
    saved_index::changing(saved);
    for (const auto* name : {"vmaf_0001.npz", "vmaf_0002.npz"}) {
        fs::copy_file(initial.scores.at(0).file, saved / name);
        EXPECT_EQ(scores.single().scores.size(), npz_files(saved).size());
    }
}

TEST(MetricCache, ManualScoreDeletionRequiresAnIndexRebuild) {
    Cache scores({"vmaf", "psnr"});
    const auto saved = scores.save("a.mp4");
    const auto original = scores.single();
    ASSERT_EQ(original.scores.size(), 2U);
    fs::remove(original.scores.at(0).file);
    EXPECT_EQ(scores.single().keys(), original.keys());
    EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
    EXPECT_EQ(scores.single().keys(), Strings{original.scores.at(1).key});
    // Clear also sweeps partial saves and a blocked staging path.
    const auto stray = scores.root() / "partial";
    fs::create_directory(stray);
    touch(stray / "psnr_1.npz", "orphan");
    touch(scores.root() / ".deleted", "not a directory");
    const auto cleared = clear_saved_results(scores.cache);
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_TRUE(cleared.failed.empty());
    EXPECT_FALSE(fs::exists(stray));
    EXPECT_TRUE(scores.list().empty());
    EXPECT_EQ(cache_summary(scores.cache).comparisons, 0);
    EXPECT_FALSE(fs::exists(saved));
}

// Use one rollback journal even when two paths point to the same cache.
TEST(MetricCache, ReopenLegacyWalJournal) {
    const Cache scores;
    scores.save("a.mp4");
    ASSERT_EQ(scores.list().size(), 1U);
    const auto journal = [&scores] {
        std::ifstream file(scores.index_path(), std::ios::binary);
        char header[20] = {};
        file.read(header, sizeof header);
        return std::pair<int, int>(header[18], header[19]);
    };
    EXPECT_EQ(journal(), std::pair(1, 1));
    EXPECT_FALSE(fs::exists(scores.index_path().string() + "-wal"));

    {  // As an earlier build left it.
        std::fstream file(scores.index_path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(18);
        file.write("\x02\x02", 2);
    }
    EXPECT_EQ(scores.list().size(), 1U);
    EXPECT_EQ(journal(), std::pair(1, 1));
}

#ifdef _WIN32
// A denied directory listing must not turn into an empty index or delete the bitrate store.
TEST(MetricCache, AListingThatCannotOpenTheFolderKeepsTheIndex) {
    const Cache scores;
    const auto& cache = scores.cache;
    scores.seed();
    const auto v2 = scores.root();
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
    EXPECT_EQ(scores.list().size(), 2U);
}
#endif

// Corrupt an interior page after the schema or the header itself.
void check_index_damage(std::streamoff offset) {
    const Cache scores;
    scores.seed();
    const auto path = scores.index_path();
    // Each access repairs the index, so damage it afresh before each check.
    const auto damage = [&] {
        const auto size = static_cast<std::streamoff>(fs::file_size(path));
        ASSERT_GT(size, offset);
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(file.seekp(offset) << string(static_cast<std::size_t>(size - offset), 'x'));
    };
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(scores.index().size(), 2U);
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(cache_summary(scores.cache).comparisons, 2);
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(saved_index::rebuild(scores.cache), 2);
    EXPECT_EQ(scores.index().size(), 2U);
}

TEST(MetricCache, RecoverDamagedIndexPage) { check_index_damage(4096); }
TEST(MetricCache, RecoverDamagedIndexHeader) { check_index_damage(0); }

#ifdef _WIN32
TEST(MetricCache, RebuildRetriesLockedFiles) {
    const Cache scores;
    scores.seed();
    const auto dir = scores.directory("a.mp4");
    {
        const HeldFile held(dir / "context.json");
        ASSERT_TRUE(held.open());
        EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
    }
    EXPECT_EQ(scores.list().size(), 2U);
    {
        const HeldFile held(dir / "identity.json");
        ASSERT_TRUE(held.open());
        saved_index::rebuild(scores.cache);
    }
    const auto indexed = scores.index();
    ASSERT_EQ(indexed.size(), 2U);
    for (const auto& row : indexed) EXPECT_FALSE(row.source_identity.empty()) << row.label;
}

TEST(MetricCache, ChangeRetriesLockedContext) {
    const Cache scores({"vmaf", "psnr"});
    const auto saved = scores.store();
    ASSERT_EQ(scores.single().scores.size(), 2U);
    HeldFile held(saved / "context.json");
    ASSERT_TRUE(held.open());
    {
        const saved_index::Change change(saved);
        fs::remove(metric_path(saved, scores.spec("psnr")));
    }
    EXPECT_EQ(scores.list().size(), 1U);
    held.release();
    EXPECT_EQ(scores.single().keys(), Strings{"vmaf"});
}
#endif

void check_stale_listing(bool locked) {
    SCOPED_TRACE(locked ? "locked" : "stale reading markers");
    const Cache scores;
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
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
    const auto listed = scores.index();
    ASSERT_EQ(listed.size(), 1U);
    EXPECT_EQ(listed.at(0).source_identity, "Y:/elsewhere/s.mp4");
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading.1-2"));
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading"));
}

TEST(MetricCache, CancelledScanRetainsStaleMarker) {
    const Cache scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(scores.list().size(), 1U);
    touch(cache / "saved_results.stale", "");
    EXPECT_FALSE(saved_index::comparisons(cache, [] { return true; }));
    Paths pending;
    for (const auto& entry : fs::directory_iterator(cache)) {
        if (entry.path().filename().string().starts_with("saved_results.stale.reading.")) {
            pending.push_back(entry.path());
        }
    }
    ASSERT_EQ(pending.size(), 1U);
    EXPECT_EQ(scores.index().size(), 1U);
    EXPECT_FALSE(fs::exists(pending.front()));
}

TEST(MetricCache, RecoverInterruptedStaleScan) { check_stale_listing(false); }
#ifdef _WIN32
TEST(MetricCache, RecoverLockedStaleScan) { check_stale_listing(true); }
// Changes blocked by a read-only index must be visible immediately and after recovery.
TEST(MetricCache, AChangeTheIndexCannotTakeIsReadLater) {
    const Cache scores({"vmaf", "psnr"});
    const auto& cache = scores.cache;
    scores.store();
    ASSERT_EQ(scores.index().size(), 1U);
    const auto index = scores.index_path();

    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_READONLY));
    clear_metrics(cache, scores.source, scores.distorted, scores.request.recipe, {scores.spec("psnr")});
    const auto held = scores.list();
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_NORMAL));
    ASSERT_EQ(held.size(), 1U);
    EXPECT_EQ(held.at(0).keys(), Strings{"vmaf"});
    EXPECT_EQ(scores.single().keys(), Strings{"vmaf"});
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale"));
}

// A failed move to .deleted must keep the entire folder and its saved bitrate.
TEST(MetricCache, ADeleteAllLeavesOneInUseWholeAndSaysSo) {
    const Cache scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.seed();
    const Paths saved{scores.directory("a.mp4"), scores.directory("b.mp4")};
    SavedBitrate bitrate;
    bitrate.data = bitrate_data(folder / "a.mp4", {0.0}, {1 / 24.0}, {1000}, {true});
    const string hash_a = saved_content_hash(saved[0], false);
    const string hash_b = saved_content_hash(saved[1], false);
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
    const auto listed = scores.single();
    EXPECT_EQ(listed.folder, saved[0]);

    // Its identity.json held: which bitrate is its files' cannot be told, so none goes.
    {
        const HeldFile identity(saved[0] / "identity.json");
        ASSERT_TRUE(identity.open());
        EXPECT_EQ(clear_saved_results(cache).failed.size(), 1U);
    }
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));

    SavedComparison gone;
    gone.folder = saved[1];
    const ClearedResults again = delete_and_count(cache, {listed, gone});
    EXPECT_EQ(again.removed, 1);
    EXPECT_TRUE(again.failed.empty());
    // On a drive that went away, nothing is known to be gone.
    const auto unplugged = folder / "unplugged";
    gone.folder = unplugged / "v2" / saved[1].filename();
    EXPECT_EQ(delete_and_count(unplugged, {gone}).failed.size(), 1U);
}

// An unavailable junction target is temporary. The index must survive without a rescan.
TEST(MetricCache, AJunctionAwayForOneListingKeepsTheIndex) {
    const Cache scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.seed();
    const auto target = folder / "elsewhere";
    fs::rename(cache / "v2", target);
    const string link = "cmd /c mklink /J \"" + (cache / "v2").string() + "\" \"" + target.string() + "\" >nul";
    ASSERT_EQ(std::system(link.c_str()), 0);
    ASSERT_EQ(scores.list().size(), 2U);
    fs::rename(target, folder / "away");
    EXPECT_TRUE(scores.list().empty());  // nothing there to open meanwhile
    fs::rename(folder / "away", target);
    int read = 0;
    const auto listed = saved_index::comparisons(cache, [&] {
        ++read;
        return false;
    });
    fs::remove(cache / "v2");  // the link only
    ASSERT_TRUE(listed);
    EXPECT_EQ(listed->size(), 2U);
    EXPECT_EQ(read, 0) << "folders read again: the index was emptied";
}
#endif

TEST(MetricCache, BulkDeleteRefusesOutsidePathsAndKeepsTheUnselectedRow) {
    const Cache scores;
    scores.seed();
    scores.save("c.mp4");
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 3U);
    SavedComparison outside;
    outside.folder = scores.folder / "elsewhere";
    const auto deleted = delete_saved_comparisons(scores.cache, {rows[0], outside, rows[2]});
    EXPECT_EQ(deleted, (vector<bool>{true, false, true}));
    const auto index = scores.index();
    ASSERT_EQ(index.size(), 1U);
    EXPECT_EQ(index.front().name, platform::path_text(rows[1].folder.filename()));
    EXPECT_EQ(scores.single().folder, rows[1].folder);
}

// A sampled digest is independent of the path. Fingerprint times snap to frames.
TEST(MetricCache, FilesAreKnownByTheirContent) {
    const test::Folder folder;
    // One known v1 digest covers both edges, the middle and a deliberately
    // unsampled gap. It was calculated independently with Python's hashlib.
    string bytes(3 << 20, 'x');
    bytes.front() = 'a';
    bytes.back() = 'b';
    bytes[bytes.size() / 2] = 'c';
    bytes[1 << 20] = 'd';
    EXPECT_EQ(sampled_file_hash(folder.write("large.mkv", bytes)),
              "10aca5d154bbc77e3ad68c815acb7ff26d51d82f0d447e41e68ec0d9c5d8883b");
    const auto original = sampled_file_hash(folder.write("a.mkv", "small"));
    ASSERT_TRUE(original);
    EXPECT_EQ(sampled_file_hash(folder.write("copy.mkv", "small")), original);
    const auto edited = sampled_file_hash(folder.write("edited.mkv", "Small"));
    ASSERT_TRUE(edited);
    EXPECT_NE(edited, original);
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

json identity_of(const fs::path& directory) { return test::read_json(directory / "identity.json"); }

// Read a test against its original reference unless a particular copy or remux is under test.
struct StreamPair : Cache {
    using Cache::Cache;
    fs::path put_pair() const { return save("t.mkv", "s.mkv"); }
    bool record(const string& test = "t.mkv") const { return record_streams(cache, folder / test); }
    bool wanted(const string& test = "t.mkv") const { return streams_wanted(cache, folder / test); }
    void confirm(const string& test, const string& ref = "s.mkv") const {
        record_saved_files(cache, folder / ref, folder / test, request.recipe);
    }
    void copy(const string& from, const string& to, std::chrono::seconds later = 0s) const {
        fs::copy_file(folder / from, folder / to);
        fs::last_write_time(folder / to, fs::last_write_time(folder / from) + later);
    }
    auto with_stream(const string& test, const string& ref = "s.mkv") const {
        StreamReads whole{.whole = true};
        return load(test, ref, &whole);
    }
};

void fake_reference_pictures(int& fingerprinted) {
    set_video_fingerprinter([&fingerprinted](const fs::path& file, const CancelToken&) -> optional<string> {
        ++fingerprinted;
        return file.filename() == "other.mp4" ? "another stream" : "the reference's stream";
    });
}

TEST(MetricCache, CopiesKeepPathsAndCanAcquireMissingIdentity) {
    StreamPair scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    scores.result.source_info.path = folder / "s.mkv";
    scores.result.distorted_info.path = folder / "t.mkv";
    int fingerprinted = 0;
    const test::FingerprintersOff off_at_the_end;
    fake_reference_pictures(fingerprinted);
    const auto saved = scores.put_pair();
    EXPECT_TRUE(fs::exists(saved / "identity.json"));

    // Copied and renamed: the same bytes.
    scores.copy("s.mkv", "s copy.mkv");
    scores.copy("t.mkv", "t renamed.mkv");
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
    scores.confirm("t.mkv", "s.mkv");
    EXPECT_TRUE(fs::exists(saved / "identity.json"));
}

// Matching pictures are insufficient. A remux requires confirmation from the whole stream.
TEST(MetricCache, RemuxedReferenceRequiresMatchingStreamAndTest) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    int fingerprinted = 0;
    std::map<string, int> reads;
    const test::FingerprintersOff off_at_the_end;
    fake_reference_pictures(fingerprinted);
    const auto saved = scores.put_pair();

    // A remuxed reference: other bytes, the same stream.
    touch(folder / "remux.mp4", string(5100, 'm'));
    const int before = fingerprinted;
    EXPECT_FALSE(scores.load("t.mkv", "remux.mp4"));
    set_stream_fingerprinter([&reads](const fs::path& file, int packets, const CancelToken&) -> optional<string> {
        const auto name = platform::path_text(file.filename());
        reads[name] += packets == 0 ? 1 : 0;
        return name == "re-exported.mkv" ? string("another stream") : string("the reference's stream");
    });
    EXPECT_TRUE(scores.wanted());
    EXPECT_TRUE(scores.record());
    EXPECT_FALSE(scores.wanted());
    EXPECT_EQ(identity_of(saved)["source"]["stream"], "the reference's stream");
    StreamReads no_whole;
    EXPECT_FALSE(scores.load("t.mkv", "remux.mp4", &no_whole));  // a lookup that may not read whole streams
    EXPECT_TRUE(no_whole.whole_wanted);
    StreamReads whole{.whole = true};
    ASSERT_TRUE(scores.load("t.mkv", "remux.mp4", &whole));
    // The same five pictures, another stream: not this comparison's.
    touch(folder / "re-exported.mkv", string(5100, 'e'));
    EXPECT_FALSE(scores.load("t.mkv", "re-exported.mkv", &whole));
    EXPECT_GT(fingerprinted, before);

    // Found by its stream for that comparison, and recorded with it
    // (record_saved_files): another comparison of it takes that, unread.
    scores.confirm("t.mkv", "remux.mp4");
    ASSERT_EQ(identity_of(saved)["source"]["confirmed"].size(), 1u);
    // Another file confirmed so (by another process): a new comparison of
    // it takes its stream from there, without reading it.
    touch(folder / "remux moved.mp4", string(5100, 'm'));
    test::edit_json(saved / "identity.json", [&folder](json& identity) {
        identity["source"]["confirmed"] = json::array({file_identity(folder / "remux moved.mp4")});
    });
    cache_parts::recorded_changed(saved);  // its identity.json read again
    const auto other = scores.save("u.mkv", "remux moved.mp4");
    EXPECT_EQ(identity_of(other)["source"]["stream"], "the reference's stream");
    EXPECT_EQ(reads["remux moved.mp4"], 0);
    set_stream_fingerprinter(nullptr);

    // Another reference: not this comparison's.
    touch(folder / "other.mp4", string(5100, 'o'));
    EXPECT_FALSE(scores.load("t.mkv", "other.mp4"));

    // A new test video: nothing saved for it, nothing decoded to find out.
    touch(folder / "new.mkv", string(4100, 'n'));
    const int asked = fingerprinted;
    EXPECT_FALSE(scores.load("new.mkv", "remux.mp4"));
    EXPECT_EQ(fingerprinted, asked);
}

// A sampled digest cannot detect between-sample changes. Check changed timestamps against the whole stream.
TEST(MetricCache, AFileKnownByItsSamplesAloneIsConfirmed) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();

    // No stream recorded: moved or copied keeping its time, found; written since, scored again.
    scores.copy("t.mkv", "t moved.mkv");
    scores.copy("s.mkv", "s moved.mkv");
    EXPECT_TRUE(scores.load("t moved.mkv", "s moved.mkv"));
    scores.copy("t.mkv", "t touched.mkv", 1h);
    scores.copy("s.mkv", "s touched.mkv", 1h);
    EXPECT_FALSE(scores.load("t touched.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t.mkv", "s touched.mkv"));

    // Its streams recorded (after the save, streams read): the whole stream
    // decides, read by a lookup allowed to; one changed between the samples
    // has another.
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const fs::path& file, int, const CancelToken&) -> optional<string> {
        const auto name = platform::path_text(file.filename());
        return name.starts_with("s") ? "s's" : name == "t changed.mkv" ? "another" : "t's";
    });
    ASSERT_TRUE(scores.record());
    scores.copy("t.mkv", "t changed.mkv", 1h);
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
    scores.confirm("t touched.mkv", "s.mkv");
    EXPECT_EQ(identity_of(saved)["distorted"]["confirmed"], json::array({file_identity(folder / "t touched.mkv")}));
    set_stream_fingerprinter(nullptr);
    EXPECT_TRUE(scores.load("t touched.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t changed.mkv", "s.mkv"));
}

// Accept the FAT timestamp only when it identifies the saved file unambiguously.
TEST(MetricCache, AFileKnownByItsSamplesKeepsItsTimeToTwoSeconds) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    const auto scored = fine_time(folder.write("t.mkv", "the test video"));
    const auto reference_scored = fine_time(folder.write("s.mkv", "the reference"));
    scores.put_pair();
    const auto copy_at = [&](const string& name, fs::file_time_type time, const char* from = "t.mkv") {
        fs::copy_file(folder / from, folder / name);
        fs::last_write_time(folder / name, time);
    };
    copy_at("on fat.mkv", on_fat(scored));
    copy_at("a second later.mkv", scored + 1s);
    copy_at("on fat later.mkv", on_fat(scored) + 2s);
    EXPECT_TRUE(scores.with_stream("on fat.mkv"));
    EXPECT_FALSE(scores.with_stream("a second later.mkv"));
    EXPECT_FALSE(scores.with_stream("on fat later.mkv"));
    // That copy a second later scored too (its own comparison): a file on the
    // FAT grain is near both, so which it is is not known. Scored again.
    scores.save("a second later.mkv", "s.mkv");
    EXPECT_FALSE(scores.with_stream("on fat.mkv"));
    // The same for the reference: one a second later scored against t.mkv too, and a copy on the FAT grain near both.
    copy_at("s later.mkv", reference_scored + 1s, "s.mkv");
    copy_at("s on fat.mkv", on_fat(reference_scored), "s.mkv");
    EXPECT_TRUE(scores.load("t.mkv", "s on fat.mkv"));
    scores.save("t.mkv", "s later.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "s on fat.mkv"));
    // Streams read, none recorded; then one recorded, and the file's read fails.
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const fs::path& file, int, const CancelToken&) -> optional<string> {
        const auto name = platform::path_text(file.filename());
        return name == "dropped.mkv" ? nullopt : optional(string("same"));
    });
    copy_at("moved.mkv", scored);
    EXPECT_TRUE(scores.with_stream("moved.mkv"));
    ASSERT_TRUE(scores.record());
    copy_at("dropped.mkv", scored);
    EXPECT_TRUE(scores.with_stream("dropped.mkv"));
}

struct Database {
    sqlite3* handle = nullptr;
    explicit Database(const fs::path& base) {
        EXPECT_EQ(sqlite3_open(platform::path_text(saved_index::file(base)).c_str(), &handle), SQLITE_OK);
    }
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;
    ~Database() { sqlite3_close(handle); }
};

TEST(MetricCache, ContentLookupUsesCommittedIndexDuringWrite) {
    StreamPair scores;
    const auto& folder = scores.folder;
    folder.write("t.mkv", "the test video");
    scores.copy("t.mkv", "t renamed.mkv");
    for (bool indexed : {true, false}) {
        SCOPED_TRACE(indexed);
        scores.cache = folder / (indexed ? "indexed" : "files");
        const auto saved = scores.put_pair();
        if (indexed) {
            EXPECT_EQ(scores.index().size(), 1U);
        }
        test::edit_json(saved / "identity.json", [](json& data) { data["distorted"]["sampled"] = "changed"; });
        if (!indexed) {
            EXPECT_FALSE(fs::exists(scores.index_path()));
            EXPECT_NE(scores.directory("t renamed.mkv", "s.mkv"), saved);
            continue;
        }
        fs::copy(saved, scores.cache / "v2" / "0000 made by another program");
        const Database writer(scores.cache);
        ASSERT_EQ(sqlite3_exec(writer.handle, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
        EXPECT_EQ(scores.directory("t renamed.mkv", "s.mkv"), saved);
        EXPECT_EQ(sqlite3_exec(writer.handle, "ROLLBACK", nullptr, nullptr, nullptr), SQLITE_OK);
    }
}

// The warm index, the index at a new location and a cold scan must agree.
void check_lookups(const StreamPair& scores, const auto& cases) {
    const auto& folder = scores.folder;
    const auto check_all = [&](const fs::path& path) {
        SCOPED_TRACE(platform::path_text(path));
        StreamReads whole{.whole = true};
        const auto check = [&](const string& ref, const string& test, const fs::path& expected) {
            SCOPED_TRACE(ref + " / " + test);
            const auto at = recipe_directory(path, folder / ref, folder / test, scores.request.recipe, &whole);
            EXPECT_EQ(fs::exists(at) ? at.filename() : fs::path(), expected.filename());
        };
        cases(check);
    };
    check_all(scores.cache);
    const auto indexed = folder / "indexed";
    fs::rename(scores.cache, indexed);
    check_all(indexed);
    const auto files = folder / "files";
    fs::rename(indexed, files);
    test::remove_index(files);
    check_all(files);
    EXPECT_FALSE(fs::exists(saved_index::file(files)));
}

TEST(MetricCache, IndexedAndScannedLookupsDistinguishRemuxesAndRenamedPairs) {
    StreamPair scores({"psnr"});
    const auto& folder = scores.folder;
    const test::FingerprintersOff reset;
    set_video_fingerprinter([](const fs::path& file, const CancelToken&) -> optional<string> {
        const auto name = platform::path_text(file.filename());
        return name == "remux.mp4" ? string("s.mkv") : name;
    });
    set_stream_fingerprinter([](const fs::path& file, int, const CancelToken&) -> optional<string> {
        string name = platform::path_text(file.filename());
        for (const string_view copied : {" renamed", " copy"}) {
            if (const std::size_t at = name.find(copied); at != string::npos) name.erase(at, copied.size());
        }
        return name == "remux.mp4" ? string("s.mkv") : name;
    });
    folder.write("s.mkv", string(5000, 's'));
    folder.write("s2.mkv", string(5200, '2'));
    folder.write("t.mkv", string(4000, 't'));
    const auto first = scores.put_pair();
    const auto second = scores.save("t.mkv", "s2.mkv");
    ASSERT_TRUE(scores.record());
    ASSERT_EQ(scores.index().size(), 2U);
    fs::create_directories(folder / "moved");
    for (auto name : {"s.mkv", "t.mkv"}) scores.copy(name, string("moved/") + name);
    scores.copy("t.mkv", "t renamed.mkv");
    scores.copy("s2.mkv", "s2 copy.mkv");
    folder.write("remux.mp4", string(5100, 'm'));
    folder.write("other.mp4", string(5100, 'o'));
    check_lookups(scores, [&](const auto& check) {
        check("s.mkv", "t renamed.mkv", first);
        check("moved/s.mkv", "moved/t.mkv", first);
        check("remux.mp4", "t.mkv", first);
        check("s2 copy.mkv", "t renamed.mkv", second);
        check("other.mp4", "t.mkv", {});
    });
}

TEST(MetricCache, IndexedAndScannedLookupsIgnoreDeletedFoldersButFindLegacyPairs) {
    StreamPair scores({"psnr"});
    const auto& folder = scores.folder;
    folder.write("g.mkv", string(4100, 'g'));
    const auto gone = scores.save("g.mkv", "s.mkv");
    folder.write("s3.mkv", string(5300, '3'));
    folder.write("t3.mkv", string(4300, 'u'));
    const auto legacy = scores.save("t3.mkv", "s3.mkv");
    fs::remove(legacy / "identity.json");
    ASSERT_EQ(scores.index().size(), 2U);
    fs::remove_all(gone);
    fs::create_directories(folder / "moved");
    for (auto name : {"s3.mkv", "t3.mkv"}) fs::rename(folder / name, folder / "moved" / name);
    scores.copy("g.mkv", "g renamed.mkv");
    folder.write("t3 other.mkv", string(4400, 'u'));
    check_lookups(scores, [&](const auto& check) {
        check("s.mkv", "g renamed.mkv", {});
        check("moved/s3.mkv", "moved/t3.mkv", legacy);
        check("moved/s3.mkv", "t3 other.mkv", {});
    });
}

#ifdef _WIN32
TEST(MetricCache, LockedPendingIdentityCannotUseOldIndexRow) {
    StreamPair scores({"psnr"});
    const auto original = scores.put_pair();
    auto& folder = scores.folder;
    scores.copy("t.mkv", "t renamed.mkv");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto copy = folder / "copy";
    fs::copy(scores.cache, copy, fs::copy_options::recursive);
    const auto a = copy / "v2" / original.filename();
    StreamReads whole{.whole = true};
    const auto lookup = [&](const fs::path& base) {
        return recipe_directory(base, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe, &whole);
    };
    // Warm only the original. The copied index must answer independently.
    ASSERT_EQ(lookup(scores.cache), original);
    for (const auto& directory : {original, a}) {
        SCOPED_TRACE(platform::path_text(directory));
        cache_parts::FolderEdit edit(directory);
        test::edit_json(directory / "identity.json", [](json& identity) {
            identity["distorted"]["path"] = "elsewhere.mkv:1:1";
            identity["distorted"]["sampled"] = "another";
        });
        if (directory == original) edit.changed(directory);  // a local update also invalidates the in-memory listing
        const HeldFile held(directory / "identity.json");
        ASSERT_TRUE(held.open());
        EXPECT_FALSE(fs::exists(lookup(directory == original ? scores.cache : copy)));
    }
}

// Remove leftover change markers for manually deleted folders, even ones without an index row.
TEST(MetricCache, ALeftoverMarkOfAFolderRemovedByHandIsDropped) {
    const StreamPair scores;
    const auto& cache = scores.cache;
    const auto indexed = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto unindexed = cache / "v2" / "0000 made by another program";
    fs::copy(indexed, unindexed);
    {
        const HeldFile first(indexed / "context.json");
        ASSERT_TRUE(first.open());
        const HeldFile second(unindexed / "context.json");
        ASSERT_TRUE(second.open());
        saved_index::changed(Paths{indexed, unindexed});
    }
    fs::remove_all(indexed);
    fs::remove_all(unindexed);

    const auto listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed);
    EXPECT_TRUE(listed->empty());
    const Database db(cache);
    sqlite3_stmt* statement = nullptr;
    const int status = sqlite3_prepare_v2(db.handle, "SELECT count(*) FROM folder_state", -1, &statement, nullptr);
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> rows(statement, sqlite3_finalize);
    ASSERT_EQ(status, SQLITE_OK);
    ASSERT_EQ(sqlite3_step(rows.get()), SQLITE_ROW);
    EXPECT_EQ(sqlite3_column_int(rows.get(), 0), 0);
}
#endif

// #205. A previous process may already have recorded the reference fingerprint.
void check_saved_reference(bool missing) {
    SCOPED_TRACE(missing ? "non-object source" : "recorded source");
    const StreamPair scores;
    const auto& folder = scores.folder;
    set_video_fingerprinter(nullptr);
    const auto saved = scores.put_pair();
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
        scores.copy("s.mkv", "s copy.mkv");
        optional<CachedComparison> copied;
        EXPECT_NO_THROW(copied = scores.load("t.mkv", "s copy.mkv"));
        EXPECT_FALSE(copied.has_value());

        EXPECT_NO_THROW(scores.put_pair());
        EXPECT_EQ(test::read_json(identity_file)["source"].value("path", string()), file_identity(folder / "s.mkv"));
        return;
    }

    // As another process recorded it.
    ASSERT_EQ(test::read_json(identity_file)["source"]["path"], file_identity(folder / "s.mkv"));
    test::edit_json(identity_file, [](json& identity) { identity["source"]["video"] = "recorded"; });

    int decoded = 0;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&decoded](const fs::path&, const CancelToken&) -> optional<string> {
        ++decoded;
        return string("decoded");
    });
    scores.put_pair();
    EXPECT_EQ(decoded, 0);
    EXPECT_EQ(test::read_json(identity_file)["source"]["video"], "recorded");

    // Another reference at that path since: worked out again.
    touch(folder / "s.mkv", string(6000, 'S'));
    scores.put_pair();
    EXPECT_EQ(decoded, 1);
}

TEST(MetricCache, ReusePreviouslyRecordedFingerprint) { check_saved_reference(false); }
TEST(MetricCache, RepairMissingIdentityAfterIndexing) { check_saved_reference(true); }

// Both browsing and lookup must reject malformed fields with no valid fallback.
TEST(MetricCache, ADamagedSavedFieldReadsAsSavedOrNotAtAll) {
    StreamPair scores;
    scores.request.recipe.leads.source = 36;
    scores.request.recipe.scale_direction = ScaleDirection::distorted_to_source;
    scores.result.leads.source = 36;
    scores.result.scale_direction = ScaleDirection::distorted_to_source;
    set_video_fingerprinter(nullptr);
    const auto saved = scores.store();
    const auto context = test::read_json(saved / "context.json");
    ASSERT_TRUE(context.at("recipe").contains("lead_frames"));
    const auto check = [&](const json& patch, bool expected) {
        SCOPED_TRACE(patch.dump());
        test::edit_json(saved / "context.json", [&](json& changed) {
            changed = context;
            changed.merge_patch(patch);
        });
        saved_index::changed(saved);
        const auto list = scores.list();
        const optional<CachedComparison> listed = list.empty() ? nullopt : load_saved_comparison(list.at(0));
        for (const auto& answer : {listed, scores.lookup()}) {
            ASSERT_EQ(answer.has_value(), expected);
            if (!expected) continue;
            EXPECT_EQ(answer->first.leads.source, 36);
            EXPECT_EQ(answer->first.scale_direction, ScaleDirection::distorted_to_source);
        }
    };
    check(json::object(), true);
    check({{"recipe", {{"lead_frames", "36"}}}}, false);
    check({{"scale_direction", 5}}, true); // recover from the recipe
    check({{"scale_direction", 5}, {"recipe", {{"scale_direction", "sideways"}}}}, false);
    check({{"compared_frame_count", "72"}}, false);
}

// An invalid path field must not prevent a stream confirmation from being recorded.
TEST(MetricCache, AConfirmedFileIsRecordedBesideAPathThatIsNotAText) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    // The remux holds the reference's pictures and stream.
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([](const fs::path&, const CancelToken&) -> optional<string> {
        return "the reference's pictures";
    });
    set_stream_fingerprinter([](const fs::path&, int, const CancelToken&) -> optional<string> {
        return "the reference's stream";
    });
    const auto saved = scores.put_pair();
    ASSERT_TRUE(scores.record());
    touch(folder / "remux.mp4", string(5100, 'm'));
    StreamReads whole{.whole = true};
    ASSERT_TRUE(scores.load("t.mkv", "remux.mp4", &whole));
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"]["path"] = 5; });

    EXPECT_NO_THROW(scores.confirm("t.mkv", "remux.mp4"));
    EXPECT_EQ(identity_of(saved)["source"]["confirmed"], json::array({file_identity(folder / "remux.mp4")}));
}

// A cancelled decode is retried. Concurrent readers share the successful retry.
TEST(MetricCache, AFingerprintBeingMadeIsWaitedForAndAStoppedOneIsNotKept) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    folder.write("s.mkv", "the reference");
    std::mutex mutex;
    std::condition_variable changed;
    int decoded = 0;
    bool release = false;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&](const fs::path&, const CancelToken& cancel) -> optional<string> {
        std::unique_lock lock(mutex);
        ++decoded;
        changed.notify_all();
        changed.wait(lock, [&] { return release || cancel.cancelled(); });
        return cancel.cancelled() ? nullopt : optional<string>("made");
    });
    const auto decodes_reach = [&](int count) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, 30s, [&] { return decoded >= count; });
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
    const auto saved = scores.put_pair();
    EXPECT_EQ(decoded, 2);
    EXPECT_EQ(identity_of(saved)["source"]["video"], "made");
}

// #136. Folder times track external changes. Our own changes should invalidate the listing immediately.
TEST(MetricCache, ListingReusesUnchangedFoldersAndRecognizesSavesAndDeletes) {
    StreamPair scores;
    const auto& folder = scores.folder;
    const auto cache = scores.cache;
    const auto folder_of = [&](const string& name) {
        return recipe_directory(cache, folder / "s.mkv", folder / (name + " renamed.mkv"), scores.request.recipe);
    };
    for (const string name : {"t", "u", "w"}) {
        folder.write(name + ".mkv", name);
        scores.copy(name + ".mkv", name + " renamed.mkv");
    }
    const auto t = scores.put_pair();
    const auto v2 = cache / "v2";
    // As another process would (saved here before the lookup, which takes what this process saves).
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
    fs::last_write_time(v2, listed + 1s);
    EXPECT_EQ(folder_of("u"), u);

    // Saved by this process: found without a listing.
    const auto w = scores.save("w.mkv", "s.mkv");
    fs::last_write_time(v2, listed + 1s);
    EXPECT_EQ(folder_of("w"), w);

    // Deleted by another process, the folder's time left: not picked.
    fs::remove_all(t);
    fs::last_write_time(v2, listed + 1s);
    EXPECT_NE(folder_of("t"), t);
    EXPECT_FALSE(fs::exists(t));

    // Leave the directory time and file size untouched. The warm identity
    // still matches even though a fresh read would find only blanks.
    const auto identity = w / "identity.json";
    ASSERT_EQ(folder_of("w"), w);
    {
        std::fstream file(identity, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(file << string(fs::file_size(identity), ' '));
    }
    EXPECT_EQ(folder_of("w"), w);
}

// Match raw streams and remuxes by packet prefix, whole stream and frame rate.
optional<string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&) {
    std::ifstream in(file, std::ios::binary);
    string stream;
    std::getline(in, stream, '|');
    return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
}

TEST(MetricCache, ARemuxedTestStreamKeepsItsScores) {
    StreamPair scores({"vmaf", "cvvdp"});  // one by frame, one by second
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    touch(folder / "s.mkv", string(5000, 's'));
    // "<first packets>/<rest>|<container bytes>": the fake fingerprinter's
    // stream, which a remux keeps and its container's bytes do not.
    touch(folder / "t.mkv", "A/a|" + string(4000, 'k'));
    ComparisonRecipe& recipe = scores.request.recipe;
    recipe.test_rate = 24000.0 / 1001.0;
    int heads = 0;
    int wholes = 0;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&](const fs::path& file, int packets, const CancelToken& cancel) {
        ++(packets > 0 ? heads : wholes);
        return read_fixture_stream(file, packets, cancel);
    });
    const auto saved = scores.put_pair();
    // The save reads no stream: recorded after it, once.
    EXPECT_EQ(heads + wholes, 0);
    EXPECT_FALSE(identity_of(saved)["distorted"].contains("stream"));
    EXPECT_TRUE(scores.wanted());
    const auto saved_time = fs::last_write_time(saved / "identity.json");
    EXPECT_TRUE(scores.record());
    EXPECT_EQ(wholes, 2);  // the test video's and its reference's
    // As when the save and the record fall in one tick of the clock files
    // are stamped from (about 16 ms on Windows by default): the file's time
    // does not show the record.
    fs::last_write_time(saved / "identity.json", saved_time);
    EXPECT_FALSE(scores.wanted());
    EXPECT_FALSE(scores.record());
    EXPECT_EQ(wholes, 2);
    EXPECT_FALSE(scores.wanted("never saved.mkv"));
    const auto identity = identity_of(saved);
    EXPECT_EQ(identity["distorted"]["rate"], "23.98");
    EXPECT_EQ(identity["distorted"]["stream_head"], "A");
    EXPECT_EQ(identity["distorted"]["stream"], "A/a");
    EXPECT_EQ(identity["source"]["stream"], string(5000, 's'));
    EXPECT_EQ(identity["source"]["stream_format"], stream_fingerprint_format);
    ComparisonRecipe raw = recipe;
    raw.test_raw = true;
    EXPECT_FALSE(recipe.identity().contains("test_rate"));
    EXPECT_DOUBLE_EQ(raw.identity()["test_rate"].get<double>(), 23.976);
    Paths announced;
    const auto load_as = [&](const ComparisonRecipe& asked, const string& test, const string& reference = "s.mkv") {
        StreamReads whole{.whole = true,
                          .announce = [&announced](const fs::path& file) { announced.push_back(file); }};
        return load_result(cache, folder / reference, folder / test, asked, scores.request.metrics,
                           scores.request.metric_backends, {}, {}, &whole);
    };
    // A cancelled lookup reads nothing. An ordinary lookup may only request a whole-stream read.

    touch(folder / "t.265", "A/a|" + string(3900, 'r'));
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
    EXPECT_EQ(announced, Paths{folder / "t.265"});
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

    // Re-encoded in its later scenes only: the same first packets, another stream.
    touch(folder / "zoned.mkv", "A/b|" + string(4000, 'z'));
    EXPECT_FALSE(load_as(recipe, "zoned.mkv"));
    touch(folder / "other.mkv", "B/b|" + string(4000, 'o'));
    read = wholes;
    EXPECT_FALSE(load_as(recipe, "other.mkv"));
    EXPECT_EQ(wholes, read);

    // The same stream against another reference: not this comparison's.
    touch(folder / "other reference.mkv", string(5100, 'x'));
    touch(folder / "t.mp4", "A/a|" + string(4100, 'p'));
    EXPECT_FALSE(load_as(recipe, "t.mp4", "other reference.mkv"));
    EXPECT_TRUE(load_as(recipe, "t.mp4"));

    // Saved by an older version: no identity.json, so no stream.
    touch(folder / "old.mkv", "O/o|" + string(4200, 'k'));
    const auto old_saved = scores.save("old.mkv", "s.mkv");
    fs::remove(old_saved / "identity.json");
    EXPECT_FALSE(scores.wanted("old.mkv"));  // nothing recorded of it yet
    ASSERT_TRUE(load_as(recipe, "old.mkv"));
    record_saved_files(cache, folder / "s.mkv", folder / "old.mkv", recipe);
    EXPECT_TRUE(scores.wanted("old.mkv"));
    touch(folder / "old.mp4", "O/o|" + string(4300, 'p'));
    EXPECT_FALSE(load_as(recipe, "old.mp4"));  // its remux, before the stream is read
    EXPECT_TRUE(scores.record("old.mkv"));
    EXPECT_FALSE(scores.wanted("old.mkv"));
    EXPECT_TRUE(load_as(recipe, "old.mp4"));
}

// Count full stream reads. Empty means no coded stream, nullopt means a read failure.
struct StreamsSaved : StreamPair {
    StreamsSaved() : StreamPair({"psnr"}) {
        set_stream_fingerprinter([this](const fs::path& file, int packets, const CancelToken&) -> optional<string> {
            const auto name = platform::path_text(file.filename());
            if (packets == 0) ++reads[name];
            if (name == "broken.mkv") return nullopt;
            return name.ends_with(".y4m") ? string() : name;
        });
    }

    StreamsSaved(const StreamsSaved&) = delete;
    StreamsSaved& operator=(const StreamsSaved&) = delete;

    fs::path store(const string& ref, const string& test) {
        if (!fs::exists(folder / ref)) touch(folder / ref, string(5000 + ref.size(), 's'));
        touch(folder / test, string(4000 + test.size(), 't'));
        return save(test, ref);
    }
    std::map<string, int> reads;
    test::FingerprintersOff reset;
};

TEST(MetricCache, AvoidRereadingAnAlreadyRecordedStream) {
    StreamsSaved saved;
    const auto first = saved.store("s.mkv", "t1.mkv");
    test::edit_json(first / "identity.json", [](json& identity) {
        identity["source"]["video"] = "recorded pictures";
        identity["source"]["stream"] = "recorded elsewhere";
        identity["source"]["stream_format"] = stream_fingerprint_format;
    });
    set_video_fingerprinter([](const fs::path& file, const CancelToken&) -> optional<string> {
        ADD_FAILURE() << "Decoded an already recorded reference " << file;
        return nullopt;
    });
    const auto second = saved.store("s.mkv", "t2.mkv");
    EXPECT_TRUE(saved.record("t2.mkv"));
    fingerprint_ahead(saved.folder / "s.mkv", saved.cache, CancelToken());
    const auto source = identity_of(second).at("source");
    EXPECT_EQ(source.at("stream"), "recorded elsewhere");
    EXPECT_EQ(source.at("video"), "recorded pictures");
    EXPECT_EQ(saved.reads["s.mkv"], 0);
    EXPECT_EQ(saved.reads["t2.mkv"], 1);
}

TEST(MetricCache, StreamReadsSkipMissingAndFailedInputs) {
    StreamsSaved saved;
    for (const auto& [reference, test] : {std::pair{"raw.y4m", "raw test.y4m"}, {"broken.mkv", "t4.mkv"}}) {
        SCOPED_TRACE(reference);
        const auto directory = saved.store(reference, test);
        EXPECT_TRUE(saved.record(test));
        if (string_view(reference) == "raw.y4m") {
            const auto identity = identity_of(directory);
            EXPECT_EQ(identity.at("source").at("stream"), "");
            EXPECT_EQ(identity.at("distorted").at("stream"), "");
        }
        EXPECT_FALSE(saved.wanted(test));
        EXPECT_FALSE(saved.record(test));
    }
    EXPECT_EQ(saved.reads["broken.mkv"], 1);
}

// A confirmation is valid only against the stream it was checked with.
TEST(MetricCache, ConfirmationsGoWithTheStreamTheyWereMadeAgainst) {
    StreamsSaved saved;
    const fs::path folder = saved.store("s.mkv", "t.mkv");
    const auto confirm = [&](const optional<string>& stream) {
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
    confirm(nullopt);
    ASSERT_TRUE(saved.record("t.mkv"));
    EXPECT_FALSE(identity_of(folder)["distorted"].contains("confirmed"));
    // Another stream recorded by a save (a metric added): the same.
    confirm(string("an older stream"));
    saved.save("t.mkv", "s.mkv", "t");
    EXPECT_EQ(identity_of(folder)["distorted"]["stream"], "t.mkv");
    EXPECT_FALSE(identity_of(folder)["distorted"].contains("confirmed"));
}

// Prior to v3.2 a cover image could be recorded as the video stream.
TEST(MetricCache, AStreamThatMayBeACoversIsNotTrusted) {
    StreamsSaved saved;
    const fs::path folder = saved.store("s.mkv", "a.mp4");
    const fs::path other = saved.folder / "b.mp4";
    touch(other, string(3000, 'b'));
    const auto finds_other = [&](const string& codec, const string& stream) {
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
    EXPECT_FALSE(finds_other("av1", stream_fingerprint_of(string(digest_of_nothing), info, 0)));
    EXPECT_TRUE(finds_other("av1", "a stream of its own"));
    EXPECT_TRUE(finds_other("hevc", "a stream"));
    EXPECT_FALSE(finds_other("wmv2", "a stream"));
    ASSERT_TRUE(saved.record("a.mp4"));
    const auto again = identity_of(folder)["distorted"];
    EXPECT_EQ(again["stream"], "a.mp4");
    EXPECT_FALSE(again.contains("confirmed"));
    EXPECT_FALSE(saved.wanted("a.mp4"));  // trusted from now on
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
    const auto identity = identity_of(folder);
    HeldFile held(folder / "context.json");
    ASSERT_TRUE(held.open());
    cache_parts::FolderEdit edit(folder);
    cache_parts::record_identity(edit, folder, saved.folder / "s.mkv", saved.folder / "a.mp4", saved.request.recipe,
                                 false);
    cache_parts::note_confirmed(folder, cache_parts::VideoSide::test, "another path");
    EXPECT_FALSE(cache_parts::record_confirmed(folder));
    EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, folder, saved.folder / "s.mkv", nullopt),
                 std::runtime_error);
    held.release();
    EXPECT_EQ(identity_of(folder), identity);
}
#endif

TEST(MetricCache, MovedPathsKeepWhatThisVersionDoesNotKnow) {
    const StreamPair scores;
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();
    for (const char* file : {"identity.json", "context.json"}) {
        test::edit_json(saved / file, [](json& data) { data["later"] = {1, nullptr}; });
    }
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"]["later"] = "kept"; });
    json identity = identity_of(saved);
    json context = test::read_json(saved / "context.json");
    const fs::path moved = folder.write("moved.mkv", "s.mkv");

    cache_parts::FolderEdit edit(saved);
    cache_parts::rewrite_saved_paths(edit, saved, moved, nullopt);

    identity["source"]["path"] = file_identity(moved);
    context["source"] = context["source_info"]["path"] = platform::path_text(moved);
    EXPECT_EQ(identity_of(saved), identity);
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
}

// Match the visible stream only, excluding covers and packets before the edit-list start.
TEST(MetricCache, RemuxLookupRequiresCurrentFingerprintsAndEnabledRecognition) {
    StreamPair scores;
    const auto& folder = scores.folder;
    touch(folder / "s.mkv", string(5000, 's'));
    touch(folder / "t.mkv", "A/a|" + string(4000, 'k'));
    touch(folder / "t.mp4", "A/a|" + string(4100, 'p'));
    scores.request.recipe.test_rate = 24.0;
    const test::FingerprintersOff off_at_the_end;
    const auto saved = scores.put_pair();
    set_stream_fingerprinter(nullptr);
    EXPECT_FALSE(scores.record());
    set_stream_fingerprinter(read_fixture_stream);
    ASSERT_TRUE(scores.record());
    EXPECT_EQ(identity_of(saved)["distorted"]["stream_format"], stream_fingerprint_format);
    EXPECT_TRUE(scores.with_stream("t.mp4"));

    test::edit_json(saved / "identity.json", [](json& identity) {
        identity["distorted"].erase("stream_format");  // as recorded before
    });
    change_time(saved, 2s);
    EXPECT_FALSE(scores.with_stream("t.mp4"));
    EXPECT_TRUE(scores.wanted());
    ASSERT_TRUE(scores.record());
    EXPECT_TRUE(scores.with_stream("t.mp4"));
    set_stream_fingerprinter(nullptr);
    EXPECT_FALSE(scores.with_stream("t.mp4"));
}

// Identical packets can decode differently when the container changes colour or geometry.
TEST(MetricCache, StreamIdentityFollowsEffectiveColourSizeAndShape) {
    const Strings command = stream_fingerprint_command("t.mp4", "h264", "ffmpeg", 0);
    const auto bsf = std::find(command.begin(), command.end(), "-bsf:v");
    ASSERT_NE(bsf, command.end());
    ASSERT_NE(bsf + 1, command.end());
    EXPECT_NE(std::find(command.begin(), command.end(), "0:V:0"), command.end());  // never a cover
    EXPECT_EQ(*(bsf + 1), "noise=drop=lt(pts\\,0)*gt(pts\\,nopts),h264_mp4toannexb,filter_units=pass_types=1-5");

    const auto fingerprint = [](const VideoInfo& video) { return stream_fingerprint_of(string(64, 'a'), video, 0); };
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
    bitrate.frame_types = vector<std::uint8_t>{1, 2, 3};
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

    bitrate.frame_types = nullopt;  // the command line's
    save_bitrate(cache, "unread", bitrate);
    bitrate.frame_types = vector<std::uint8_t>{};  // read, not known
    save_bitrate(cache, "unknown", bitrate);
    EXPECT_FALSE(saved_bitrate_of_file(cache, "unread", folder / "a.mkv").value().frame_types);
    EXPECT_EQ(saved_bitrate_of_file(cache, "unknown", folder / "a.mkv").value().frame_types, vector<std::uint8_t>{});
    // A pre-#205 record lacks both frame type and file identity guarantees.
    const auto dir = bitrate_store_folder(cache);
    patch_metadata(dir / "unknown.npz", [](json& fields) {
        fields.erase("frame_types_whole");
        fields.erase("identity");
    }, dir / "earlier.npz");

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
    fs::last_write_time(folder / "b moved.mkv", fs::last_write_time(folder / "b.mkv") + 1h);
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
    const Cache scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto saved = scores.store();
    const string hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = folder / "t.mp4";
    bitrate.data = bitrate_data(bitrate.info.path, {0.0}, {1 / 24.0}, {1000}, {true});
    save_bitrate(cache, hash, bitrate);
    const auto exported = [&] {
        return load_saved_bitrate(cache, hash, folder / "t.mp4", saved_video_identity(saved, false).files, true);
    };
    // Another encode under its name since: the comparison's reading still.
    change_time(folder / "t.mp4", 1h);
    EXPECT_TRUE(exported());
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash, folder / "t.mp4"));  // the Bitrate tab reads the new one
    EXPECT_TRUE(saved_bitrate_stats(cache, saved, false));
    SavedBitrateStats known;
    const auto stats = [&] { return saved_bitrate_stats(cache, saved, false, &known); };
    EXPECT_EQ(stats().value().bytes, 1000);
    ASSERT_EQ(known.size(), 1U);
    bitrate.data.sizes = {2000};
    save_bitrate(cache, hash, bitrate);
    EXPECT_FALSE(exported());
    EXPECT_FALSE(saved_bitrate_stats(cache, saved, false));
    EXPECT_EQ(stats().value().bytes, 1000);  // already memoized for the original identity
    SavedBitrateStats fresh;
    EXPECT_FALSE(saved_bitrate_stats(cache, saved, false, &fresh));
    EXPECT_TRUE(fresh.empty());  // a failed lookup must remain retryable

    // Same sampled hash, different file confirmation. Reuse must now find the new reading.
    test::edit_json(saved / "identity.json", [&folder](json& identity) {
        identity["distorted"]["confirmed"] = json::array({file_identity(folder / "t.mp4")});
    });
    EXPECT_TRUE(saved_file_at(saved, false, folder / "t.mp4"));
    EXPECT_TRUE(exported());
    EXPECT_EQ(stats().value().bytes, 2000);
    EXPECT_EQ(saved_bitrate_stats(cache, saved, false, &fresh).value().bytes, 2000);
    EXPECT_EQ(known.size(), 2U);
    fs::remove(saved / "identity.json");
    EXPECT_FALSE(stats());
}

TEST(MetricCache, ResavedScoresKeepTheirOwnBuild) {
    Cache scores({"vmaf", "psnr"});
    auto vmaf = scores.frame("vmaf");
    vmaf.provenance.made_by = "2.3 (0123456789ab)";
    vmaf.provenance.implementation_build = "9.1-full_build-www.gyan.dev";
    scores.result.metric_results.add(vmaf);
    for (int pass : {1, 2}) {
        SCOPED_TRACE(pass);
        scores.store();
        scores.result = scores.lookup().value().first;
        const auto made = scores.frame("vmaf").provenance;
        EXPECT_EQ(made.made_by, vmaf.provenance.made_by);
        EXPECT_EQ(made.implementation_build, vmaf.provenance.implementation_build);
        const auto older = scores.frame("psnr").provenance;
        EXPECT_TRUE(older.made_by.empty());
        EXPECT_TRUE(older.implementation_build.empty());
    }
}

// Earlier builds lacked a decoder mark for MPEG-2/4 and lossless H.264.
void check_decoder_mark(bool h264) {
    SCOPED_TRACE(h264 ? "H.264 profile" : "MPEG codec");
    Cache scores({"vmaf", "cvvdp"});
    auto& video = scores.result.distorted_info;
    if (h264) video.codec_name = "h264";
    std::map<string, fs::path> saved;
    const auto loaded_after = [&](const string& saved_as, const optional<string>& now, const string& read_now = "") {
        if (h264) {
            scores.request.recipe.distorted_profile = read_now;
            video.profile = saved_as;
        } else {
            video.codec_name = saved_as;
        }
        // Vary the stored metadata without rewriting identical scores.
        if (!saved.contains(saved_as)) {
            scores.cache = scores.folder / std::to_string(saved.size());
            saved[saved_as] = scores.store();
        }
        scores.cache = saved.at(saved_as).parent_path().parent_path();
        test::edit_json(saved.at(saved_as) / "context.json", [&](json& context) {
            auto& info = context["distorted_info"];
            const char* field = h264 ? "profile" : "codec_name";
            if (now) info[field] = *now;
            else info.erase(field);
        });
        return metric_count(scores.lookup());
    };
    const auto all = scores.request.metrics.size();
    if (h264) {
        EXPECT_EQ(loaded_after("High", "High"), all);
        EXPECT_EQ(loaded_after("High", "High 4:4:4 Predictive"), 0U);  // saved as by a build without the mark
        EXPECT_EQ(loaded_after("High", nullopt), 0U);
        EXPECT_EQ(loaded_after("High", nullopt, "High 10"), all);  // a context of before v2.1
        EXPECT_EQ(loaded_after("High", nullopt, "High 4:4:4 Predictive"), 0U);
        EXPECT_EQ(loaded_after("High 4:4:4 Predictive", "High 4:4:4 Predictive"), all);
    } else {
        EXPECT_EQ(loaded_after("hevc", "hevc"), all);
        EXPECT_EQ(loaded_after("hevc", "mpeg2video"), 0U);
        EXPECT_EQ(loaded_after("mpeg2video", "mpeg2video"), all);
        EXPECT_EQ(loaded_after("hevc", "mpeg4"), 0U);
    }
}
TEST(MetricCache, LegacyH264ProfileMustMatch) { check_decoder_mark(true); }
TEST(MetricCache, LegacyMpegDecoderMustMatch) { check_decoder_mark(false); }

// Older black-bar rules remain valid until a new result replaces the crop.
TEST(MetricCache, ScoresOfAnOlderBlackBarRuleAreReadAsSaved) {
    Cache scores({"vmaf", "cvvdp"});  // one by frame, one by second
    AnalysisRequest& request = scores.request;
    request.recipe.crop_mode = CropMode::automatic;
    const Specs every_metric = request.metrics;
    const auto [width, height] = scores.result.source_info.frame_size();
    const CropBox letterbox{width, height - 40, 0, 20};
    // Saved with `crop` by `rule` (nothing: rule 1, which wrote none)
    const auto store = [&](const optional<CropBox>& crop, optional<int> rule, const Specs& metrics) {
        scores.result.source_crop = crop;
        request.metrics = metrics;
        const auto directory = scores.store();
        request.metrics = every_metric;
        test::edit_json(directory / "context.json", [&rule](json& context) {
            if (rule) {
                context["black_bars_rule"] = *rule;
            } else {
                context.erase("black_bars_rule");
            }
        });
    };
    const auto loaded = [&] { return metric_count(scores.lookup()); };
    const std::size_t all = every_metric.size();
    for (const optional<int> rule : {optional<int>(), optional<int>(2)}) {
        store(letterbox, rule, every_metric);
        EXPECT_EQ(loaded(), all);
        EXPECT_EQ(scores.displays(request.recipe).value().scores.size(), 1U);
    }
    // One metric saved again with the same crops: the others' files stay
    store(letterbox, black_bars_rule_version, {request.metrics.front()});
    EXPECT_EQ(loaded(), all);
    // With other crops: the others' files go
    store(nullopt, black_bars_rule_version, {request.metrics.front()});
    EXPECT_EQ(loaded(), 1U);
}

// Outside Windows only marked AV1 grain scores are reusable.
class Av1GrainMark : public ::testing::Test, protected Cache {
protected:
    Av1GrainMark() : Cache({"vmaf", "cvvdp"}) {}
    ComparisonResult marked_result(const string& codec, optional<unsigned> grain, bool without,
                                   optional<bool> mark) const {
        auto scored = result;
        scored.distorted_info.codec_name = codec;
        scored.distorted_info.film_grain = grain;
        if (without) scored.distorted_info.with_film_grain = false;
        auto vmaf = frame("vmaf");
        auto cvvdp = sequence_of(result.metric_results);
        vmaf.av1_grain_dav1d = cvvdp.av1_grain_dav1d = mark;
        scored.metric_results = only_metric(vmaf);
        scored.metric_results.add(cvvdp);
        return scored;
    }
    fs::path store(const ComparisonResult& scored) {
        const auto previous = std::exchange(result, scored);
        const auto path = Cache::store();
        result = previous;
        return path;
    }
    std::size_t loaded() const { return metric_count(lookup()); }

    std::pair<bool, std::size_t> saved(const ComparisonResult& scored) {
        cache = folder / std::to_string(++scenario);
        const auto files = npz_files(store(scored));
        EXPECT_EQ(files.size(), 2U);
        const bool marked = metadata(files.at(0)).value("av1_grain_dav1d", 0) == 1;
        EXPECT_EQ(metadata(files.at(1)).value("av1_grain_dav1d", 0), marked ? 1 : 0);
        const auto reloaded = lookup();
        if (reloaded) {
            const auto& metrics = reloaded->first.metric_results;
            EXPECT_EQ(frame_of(metrics, "vmaf").av1_grain_dav1d, optional(marked));
            EXPECT_EQ(sequence_of(metrics).av1_grain_dav1d, optional(marked));
        }
        return {marked, metric_count(reloaded)};
    }
    int scenario = 0;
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
    EXPECT_EQ(saved(marked_result("av1", av1, false, nullopt)), std::pair(true, all));
    EXPECT_EQ(saved(marked_result("av1", av1, true, nullopt)), std::pair(false, all));  // left out: its own identity
    // These differ only in how the mark is selected. Check both input
    // positions without writing and reloading the same unmarked scores.
    for (const auto& input : {marked_result("av1", 0u, false, nullopt), marked_result("hevc", nullopt, false, nullopt),
                              marked_result("av2", unsigned(film_grain_av2), false, nullopt)}) {
        SCOPED_TRACE(input.distorted_info.codec_name);
        cache_parts::DecodingMarks marks;
        cache_parts::add_grain_marks(marks, input.source_info, input.distorted_info);
        EXPECT_FALSE(marks.av1_grain || marks.av1_grain_unknown);
        cache_parts::add_grain_marks(marks, input.distorted_info, input.source_info);
        EXPECT_FALSE(marks.av1_grain || marks.av1_grain_unknown);
    }
    // Grain not known (a scan that failed): decoded as dav1d decodes it, so marked and taken.
    EXPECT_EQ(saved(marked_result("av1", nullopt, false, nullopt)), std::pair(true, all));
}

TEST_F(Av1GrainMark, KeptOnesStayAsSavedAndNeverUnmarkASavedOne) {
    const std::size_t all = request.metrics.size();
    // Kept from an earlier result: as it was saved.
    EXPECT_EQ(saved(marked_result("av1", av1, false, false)), std::pair(false, marks_count ? 0 : all));
    EXPECT_EQ(saved(marked_result("av1", nullopt, false, true)), std::pair(true, all));
    // A run file's scores (unmarked) stored again over the marked ones: the
    // saved ones keep their mark, and still load everywhere; over unusable
    // ones they are written.
    saved(marked_result("av1", av1, false, nullopt));
    const auto again = store(marked_result("av1", av1, false, false));
    const auto files = npz_files(again);
    ASSERT_EQ(files.size(), all);
    for (const auto& file : files) {
        EXPECT_EQ(metadata(file).value("av1_grain_dav1d", 0), 1) << file;
    }
    EXPECT_EQ(loaded(), all);

    // A broken older file must be replaced even when the replacement lacks a grain mark.
    for (const auto& file : files) {
        patch_metadata(file, [](json& fields) { fields["format_version"] = -1; });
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
    const auto directory = store(marked_result("hevc", nullopt, false, nullopt));
    test::edit_json(directory / "context.json",
                    [](json& context) { context["distorted_info"]["codec_name"] = "av1"; });
    EXPECT_EQ(loaded(), marks_count ? 0 : all);
    // An AV1 video's grain in another shape: not known either.
    for (const auto& [change, expected] :
         vector<std::pair<std::function<void(json&)>, std::size_t>>{
             {[](json& info) { info["film_grain"] = "av1"; }, marks_count ? 0 : all},
             {[](json& info) { info.erase("codec_name"); }, 0}}) {
        test::edit_json(directory / "context.json", [&change](json& context) { change(context["distorted_info"]); });
        EXPECT_EQ(loaded(), expected);
    }

    // A run's scores kept for its next run: outside Windows not a run file's
    // (unmarked) of such a pair; this session's (nothing) and marked ones are.
    const auto kept = [&](const ComparisonResult& scored) {
        return reusable_keys(scored, request.metrics, request.metric_backends,
                             [](const string&) { return true; }, {})
            .size();
    };
    const std::size_t keepable = kept(marked_result("hevc", nullopt, false, false));
    ASSERT_GT(keepable, 0u);
    EXPECT_EQ(kept(marked_result("av1", av1, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(marked_result("av1", nullopt, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(marked_result("av1", av1, false, nullopt)), keepable);
    EXPECT_EQ(kept(marked_result("av1", av1, false, true)), keepable);
}

TEST(MetricCache, AnswersAsThePythonApp) {
    const auto& reference = legacy_fixture();
    for (const json& item : reference.at("answers")) {
        VmafOptions options;
        const VshipBuild build = vship_build_from(item.value("vship_build", string("vship-fast")));
        options.devices.set("ssimulacra2", device_of_build(build));
        const AnalysisRequest request = analysis_request(options, {"ssimulacra2", "xpsnr", "vmaf"}, {}, {}, {}, {});
        vector<ColourTags> infos;
        for (const json& info : item.at("infos")) {
            infos.push_back({info.at("pix_fmt"), info.at("color_transfer"), {}, {}, {}, 0});  // no siting, matrix, range
        }
        const string key = item.at("key");
        const auto provenance = test::provenance_from(item.at("provenance"));
        EXPECT_EQ(answers(required(request.metric(key), key), provenance, infos, false),
                  item.at("answers").get<bool>())
            << item.dump();
    }
    for (const json& item : reference.at("made_as_chosen")) {
        const bool can = item.at("gpu_can_score");
        MetricProvenance made;
        made.compute_backend = item.at("produced");
        EXPECT_EQ(made_as_chosen(item.at("key"), device_or_none(item.at("choice")), made,
                                 [can](const string&) { return can; }), item.at("counts").get<bool>())
            << item.dump();
    }
    MetricProvenance legacy;
    legacy.compute_backend = "unknown";
    const auto unexpected_probe = [](const string&) {
        ADD_FAILURE() << "Unknown provenance must not request a GPU probe";
        return true;
    };
    EXPECT_TRUE(made_as_chosen("ssimulacra2", nullopt, legacy, unexpected_probe));
    EXPECT_TRUE(made_as_chosen("ssimulacra2", Device::gpu, legacy, unexpected_probe));
    EXPECT_FALSE(made_as_chosen("ssimulacra2", Device::cpu, legacy, unexpected_probe));
    const auto result = test::result_from(reference.at("reusable").at("result"));
    for (const json& item : reference.at("reusable").at("cases")) {
        const auto asked = test::request_from(item);
        const bool can = item.at("gpu_can_score");
        const auto kept = reusable(result, asked.metrics, item.at("backends"),
                                              [can](const string&) { return can; },
                                              colour_tags(result.source_info, result.distorted_info));
        EXPECT_EQ(json(kept.keys()), item.at("kept")) << item.dump();
    }
}

// Older colour rules invalidate a score only if the pair would now decode differently.
TEST(MetricCache, OldScoresAreKeptButForAPairALaterColourFixReadsOtherwise) {
    VmafOptions vship51;
    vship51.devices.set_all(MetricDevice::vship);
    const AnalysisRequest request = analysis_request(vship51, {"ssimulacra2", "cvvdp"}, {}, {}, {}, {});
    const MetricRequestSpec& spec = required(request.metric("ssimulacra2"), "ssimulacra2");
    const AnalysisRequest fast_request = analysis_request(VmafOptions{}, {"ssimulacra2", "cvvdp"}, {}, {}, {}, {});
    const MetricRequestSpec& fast_spec = required(fast_request.metric("ssimulacra2"), "ssimulacra2");
    const vector<ColourTags> guessed_apart{{"yuv420p", "", "", "", "", 720}, {"yuv420p", "", "", "", "", 540}};
    const vector<ColourTags> guessed_alike{{"yuv420p", "", "", "", "", 1080}, {"yuv420p", "", "", "", "", 720}};
    const vector<ColourTags> one_tagged{{"yuv420p", "", "", "bt709", "", 720}, {"yuv420p", "", "", "", "", 540}};
    const vector<ColourTags> tagged{{"yuv420p", "", "", "bt709", "", 720}, {"yuv420p", "", "", "bt470bg", "", 540}};
    const vector<ColourTags> siting_apart{{"yuv420p", "bt709", "center", "bt709", "", 1080},
                                               {"yuv420p", "bt709", "", "bt709", "", 1080}};
    const vector<ColourTags> siting_left{{"yuv420p", "bt709", "left", "bt709", "", 1080},
                                              {"yuv420p", "bt709", "", "bt709", "", 1080}};
    const vector<ColourTags> full_gray{{"yuv420p", "bt709", "", "bt709", "tv", 720},
                                            {"gray", "bt709", "", "bt709", "pc", 720}};
    const vector<ColourTags> limited_gray{{"yuv420p", "bt709", "", "bt709", "tv", 720},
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
    EXPECT_TRUE(answers(required(fast_request.metric("cvvdp"), "cvvdp"), fast_cvvdp, tagged, false));
    EXPECT_FALSE(answers(required(fast_request.metric("cvvdp"), "cvvdp"), cvvdp51, tagged, false));
    EXPECT_TRUE(answers(required(request.metric("cvvdp"), "cvvdp"), cvvdp51, tagged, false));
    EXPECT_FALSE(answers(required(request.metric("cvvdp"), "cvvdp"), fast_cvvdp, tagged, false));
    // The same pairs in 10 bits, where the CPU's RGB did not change.
    const auto ten_bit = [](vector<ColourTags> pair) {
        for (ColourTags& info : pair) info.pix_fmt = "yuv420p10le";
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
    // FFmpeg's XPSNR above 8 bits, which it may have read wrongly; the app's is kept.
    const AnalysisRequest xpsnr_request = analysis_request(VmafOptions{}, {"xpsnr"}, {}, {}, {}, {});
    const MetricRequestSpec& xpsnr_spec = required(xpsnr_request.metric("xpsnr"), "xpsnr");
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

    const AnalysisRequest request = analysis_request(VmafOptions{}, {"ssimulacra2"}, {}, {}, {}, {});
    const MetricRequestSpec& spec = required(request.metric("ssimulacra2"), "ssimulacra2");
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
        SCOPED_TRACE(item.at("name").get<string>());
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
            if (!request.metric(spec.key)) extra.push_back(identities.back());
        }
        EXPECT_EQ(json(identities), item.at("displayable"));
        const auto shown = supplemental_metrics(options, cvvdp, request);
        Strings actual;
        for (const auto& spec : shown) actual.push_back(python_json_compact(spec.identity()));
        EXPECT_EQ(actual, extra);
        optional<CachedComparison> loaded;
        const auto others = lookup_with_displays(base, folder / "s.mp4", folder / "t.mp4", request, shown, {}, nullptr,
                                                  [&](CachedComparison&& result) { loaded = std::move(result); });
        expect_loaded(loaded, item.at("loaded"), saved.at("label"));
        const json& expected = item.at("other_cvvdp");
        ASSERT_EQ(others.has_value(), !expected.is_null());
        if (others) {
            EXPECT_EQ(others->parameters, expected.at("parameters"));
            ASSERT_EQ(others->scores.size(), expected.at("scores").size());
            for (std::size_t i = 0; i < others->scores.size(); ++i) {
                EXPECT_EQ(json(others->scores[i].first.parameters()), expected.at("scores")[i].at("parameters"));
                EXPECT_EQ(others->scores[i].second, test::reference_number(expected.at("scores")[i].at("score")).value());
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
        SCOPED_TRACE(item.at("name").get<string>());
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
AnalysisRequest model_request(const string& model, const string& metric = "vmaf") {
    VmafOptions options;
    options.model_choice = model;
    return analysis_request(options, {metric}, {}, {}, {}, {});
}

TEST(MetricCache, OnlyAMatchingModelAnswersAfterOtherMetricsOrModelsAreSaved) {
    Cache pair;
    const auto made = pair.result;
    const string standard = "version=vmaf_v0.6.1";
    const string four_k = "version=vmaf_4k_v0.6.1";
    using Models = std::pair<string, optional<string>>;
    // Saves VMAF made with `model` for this model choice; with no model, CVVDP alone.
    const auto save = [&](const string& choice, const string& model) {
        ComparisonResult result = made;
        result.metric_results = MetricResultSet();
        result.model = model;
        if (model.empty()) {
            result.model_choice.reset();
            result.metric_results.add(sequence_of(made.metric_results));
        } else {
            result.model_choice = choice;
            FrameMetricResult vmaf = frame_of(made.metric_results, "vmaf");
            vmaf.provenance.parameters["model"] = json(model).dump();
            result.metric_results.add(vmaf);
        }
        pair.request = model_request(choice, model.empty() ? "cvvdp" : "vmaf");
        pair.result = result;
        pair.store();
    };
    const auto load = [&](const string& choice) {
        pair.request = model_request(choice);
        const auto loaded = pair.lookup();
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
        return run_takes("comparison", asked, metric_path("comparison", saved), provenance, nullopt,
                         [](const string&) { return true; }, {}, false);
    };
    EXPECT_TRUE(takes(standard_spec, standard_spec));
    EXPECT_FALSE(takes(standard_spec, four_k_spec));
    EXPECT_TRUE(takes(four_k_spec, four_k_spec));
}

// An automatic request may use CPU fallback only from the matching implementation file.
TEST(MetricCache, ARunTakesAPerceptualScoreFromItsImplementationsFile) {
    const auto asked = analysis_request(VmafOptions{}, {"ssimulacra2"}, automatic_metric_backends,
                                                     {}, {}, {})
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
            [gpu_can](const string&) { return gpu_can; }, {}, false);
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
        Cache pair;
        pair.request = request_on(made_on_gpu);
        auto& result = pair.result;
        FrameMetricResult score = pair.frame("ssimulacra2");
        score.key = "3ssim";
        score.provenance = {"3ssim", "structural-v2", made_on_gpu ? "gpu" : "cpu", score_identity::structural("3ssim"),
                            {{"coverage_step", "1"}}};
        result.metric_results = only_metric(score);
        pair.store();
        pair.request = request_on(!made_on_gpu);
        const auto read = pair.lookup();
        ASSERT_TRUE(read);
        EXPECT_TRUE(read->first.metric_results.has("3ssim"));
    };
    check(true);
    check(false);
}

TEST(Npz, ReadsWhatItWrites) {
    const test::Folder folder;
    const string bytes = npz_bytes({{"metadata", npy_text("{\"a\":\"réf 動画 🎬\"}")},
                                         {"frame", npy_int32({0, 3, -7})},
                                         {"time", npy_float64({0.0, 0.125, 1e300})},
                                         {"values", npy_float32({1.5f, -0.0f, 3.25f})},
                                         {"score", npy_float64_scalar(9.75)}});
    touch(folder / "a.npz", bytes);
    const auto arrays = read_npz(folder / "a.npz");
    ASSERT_TRUE(arrays.has_value());
    EXPECT_EQ(npy_text_value(arrays->at("metadata")), "{\"a\":\"réf 動画 🎬\"}");
    EXPECT_EQ(npy_numbers(arrays->at("frame")), (vector<double>{0, 3, -7}));
    EXPECT_EQ(npy_numbers(arrays->at("time")), (vector<double>{0.0, 0.125, 1e300}));
    EXPECT_EQ(npy_numbers(arrays->at("values")), (vector<double>{1.5, -0.0, 3.25}));
    EXPECT_EQ(npy_numbers(arrays->at("score")), (vector<double>{9.75}));
    EXPECT_EQ(arrays->at("score").shape, vector<std::size_t>{});
    touch(folder / "b.npz", "not a zip");
    EXPECT_FALSE(read_npz(folder / "b.npz").has_value());
}

// A Fortran-ordered vector is unambiguous. A multidimensional array is not.
TEST(Npz, RefusesAMatrixInFortranOrder) {
    const test::Folder folder;
    const auto read_array_of = [&folder](const string& shape) {
        string npy = "{'descr': '|u1', 'fortran_order': True, 'shape': " + shape + ", }";
        npy = string("\x93NUMPY\x01\x00", 8) + static_cast<char>(npy.size()) + '\0' + npy + "\1\2\3\4\5\6";
        mz_zip_archive zip{};
        void* bytes = nullptr;
        std::size_t size = 0;
        EXPECT_TRUE(mz_zip_writer_init_heap(&zip, 0, 0));
        EXPECT_TRUE(mz_zip_writer_add_mem(&zip, "a.npy", npy.data(), npy.size(), MZ_NO_COMPRESSION));
        EXPECT_TRUE(mz_zip_writer_finalize_heap_archive(&zip, &bytes, &size));
        touch(folder / "a.npz", string(static_cast<const char*>(bytes), size));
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
    const vector<SavedScoreChoice> choices{
        {"old_gpu_app", now - hours(48), made("gpu", "libvmaf/vulkan", "2.10 (aaaaaaaaaaaa)")},
        {"new_cpu_ffmpeg", now - hours(1), made("cpu", "ffmpeg/libvmaf", "2.6 (bbbbbbbbbbbb)")},
        {"newest_unreadable", now, nullopt},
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
                   [](const SavedScoreChoice& c) { return c.provenance.value().compute_backend == "cpu"; }),
              "new_cpu_ffmpeg");  // the Videos tab's; device and engine don't apply
    EXPECT_EQ(pick("videos", "any", "any", [](const SavedScoreChoice&) { return false; }),
              "new_cpu_ffmpeg");  // none it would use: the newest
    EXPECT_EQ(pick_saved_score({{"x", now, nullopt}}, SavedScoreRule{}), nullopt);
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
        scores[file] = SavedScore{metric, string(file) == "vmaf_outdated_gpu"};
    }
    Paths read;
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
    EXPECT_EQ(saved_score_by_rule(saved, "ssim", SavedScoreRule{}, score_of), nullopt);
}

TEST(MetricCache, ARelocatedPathTakesTheNewFolderForTheOld) {
    const auto moved = [](const char* path, const char* from, const char* to) {
        const auto found = relocated_path(path, from, to);
        return found ? platform::path_text(*found) : string("-");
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

struct Move : Cache {
    using Cache::Cache;
    fs::path from = folder / "old", to = folder / "new";

    void copy(const string& name) const {
        fs::create_directories(to);
        copy_keeping_time(from / name, to / name);
    }
    auto plan() const { return plan_relocation(list(), from, to); }
    auto preview(const vector<SavedComparison>& saved, bool relative) const {
        if (!relative) return plan_relocation(saved, from, to);
        struct RestoreDirectory {
            fs::path previous = fs::current_path();
            ~RestoreDirectory() {
                std::error_code error;
                fs::current_path(previous, error);
                EXPECT_FALSE(error) << error.message();
            }
        } restore;
        fs::current_path(folder.path());
        return plan_relocation(saved, "old", "new");
    }
};

void check_relocation(bool relative) {
    Move move(relative ? Strings{"vmaf"} : Strings{"vmaf", "cvvdp"});
    for (auto name : {"a.mp4", "b.mp4"}) move.save(string("old/") + name, "old/r.mp4", name);
    move.copy("r.mp4");
    move.copy("a.mp4");
    if (relative) move.copy("b.mp4");
    else {
        touch(move.to / "b.mp4", "another encode");
        fs::remove_all(move.from);
    }
    const auto before = move.list();
    const auto plan = move.preview(before, relative);
    ASSERT_EQ(before.size(), 2U);
    ASSERT_EQ(plan.size(), 2U);
    EXPECT_EQ((std::set<string>{plan[0].label, plan[1].label}), (std::set<string>{"a.mp4", "b.mp4"}));
    if (relative) touch(move.to / "b.mp4", "changed after preview");
    const auto done = relocate_saved(plan);
    ASSERT_EQ(done.size(), plan.size());
    const auto refused = relative ? RelocationResult::changed_since : RelocationResult::not_verified;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        SCOPED_TRACE(item.label);
        const bool valid = item.label == "a.mp4";
        EXPECT_EQ(item.verified(), relative || valid);
        EXPECT_EQ(done[i], valid ? RelocationResult::rewritten : refused);
        if (relative) {
            EXPECT_TRUE(item.test.to.is_absolute());
        } else if (!valid) {
            EXPECT_EQ(item.reference.check, RelocationCheck::same_file);
            EXPECT_EQ(item.test.check, RelocationCheck::different_file);
        }
    }
    const auto after = move.list();
    ASSERT_EQ(after.size(), before.size());
    for (const auto& row : after) {
        SCOPED_TRACE(row.label);
        const bool moved = row.label == "a.mp4";
        const auto parent = moved ? move.to : move.from;
        EXPECT_EQ(identity_path(row.distorted.parent_path()), identity_path(parent));
        if (relative) continue;
        const auto& was = before.at(before[0].folder == row.folder ? 0 : 1);
        ASSERT_EQ(was.folder, row.folder);
        using std::chrono::microseconds;
        EXPECT_EQ(std::chrono::floor<microseconds>(row.saved), std::chrono::floor<microseconds>(was.saved));
        EXPECT_EQ(row.source, parent / "r.mp4");
        EXPECT_EQ(row.distorted, parent / row.label);
        EXPECT_EQ(row.reference_found, moved);
    }
    if (!relative) {
        EXPECT_EQ(metric_count(move.load("new/a.mp4", "new/r.mp4")), move.request.metrics.size());
    }
}

TEST(MetricCache, RefuseUnverifiedMoves) { check_relocation(false); }
TEST(MetricCache, RecheckRelativePathsAfterPreview) { check_relocation(true); }

// Verify a moved file by timestamp or stream before rewriting saved paths.
TEST(MetricCache, RelocateVouchesOnlyForAFileAsScored) {
    Move move;
    const auto scored = fine_time(move.folder.write("old/a.mp4", "the test video"));
    move.save("old/a.mp4", "old/r.mp4");
    CancelToken cancel;
    cancel.cancel();
    EXPECT_EQ(move.plan().size(), 1U);
    EXPECT_TRUE(plan_relocation(move.list(), move.from, move.to, {}, cancel).empty());
    move.copy("r.mp4");
    move.copy("a.mp4");
    const auto test_check = [&] {
        const auto plan = move.plan();
        EXPECT_EQ(plan.size(), 1U);
        EXPECT_EQ(plan.at(0).reference.check, RelocationCheck::same_file);
        return plan.at(0).test.check;
    };
    fs::last_write_time(move.to / "a.mp4", on_fat(scored));  // a FAT disk's 2 s
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
    fs::last_write_time(move.to / "a.mp4", scored + 1h);
    EXPECT_EQ(test_check(), RelocationCheck::written_since);
    EXPECT_EQ(relocate_saved(move.plan()).at(0), RelocationResult::not_verified);

    // Its stream recorded, and streams read: the stream decides, another stream being another file.
    bool same_stream = true;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&same_stream](const fs::path& file, int, const CancelToken&) -> optional<string> {
        const auto name = platform::path_text(file.filename());
        return same_stream || name != "a.mp4" ? name : platform::path_text(file);  // the test video's alone
    });
    ASSERT_TRUE(record_streams(move.cache, move.from / "a.mp4"));
    same_stream = false;
    EXPECT_EQ(test_check(), RelocationCheck::different_file);
    same_stream = true;
    fs::last_write_time(move.to / "a.mp4", scored + 2h);  // read again
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
}

// A synthetic resolution test follows its reference and has no separate file identity.
TEST(MetricCache, ARelocatedResolutionTestFollowsItsReference) {
    Cache scores;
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
    // A synthetic test has no file to move on its own. Refuse before modifying either JSON file.
    const auto saved = before.at(0).folder;
    const auto before_context = test::read_json(saved / "context.json");
    const auto before_identity = test::read_json(saved / "identity.json");
    {
        cache_parts::FolderEdit edit(saved);
        EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, saved, nullopt, test_path), std::runtime_error);
    }
    EXPECT_EQ(test::read_json(saved / "context.json"), before_context);
    EXPECT_EQ(test::read_json(saved / "identity.json"), before_identity);
    EXPECT_EQ(plan[0].reference.check, RelocationCheck::same_file);
    EXPECT_TRUE(plan[0].test.moves);
    EXPECT_EQ(plan[0].test.check, RelocationCheck::follows_reference);
    EXPECT_EQ(plan[0].test.to, test_path);
    EXPECT_TRUE(plan[0].verified());
    EXPECT_EQ(relocate_saved(plan), vector<RelocationResult>{RelocationResult::rewritten});

    const auto after = list_saved_comparisons(cache);
    ASSERT_EQ(after.size(), 1u);
    EXPECT_EQ(after[0].source, new_folder / "r.mp4");
    EXPECT_EQ(after[0].distorted, test_path);
    EXPECT_TRUE(after[0].reference_found);
    const auto identity = test::read_json(after[0].folder / "identity.json");
    EXPECT_EQ(identity["distorted"]["path"], file_identity(new_folder / "r.mp4"));
    EXPECT_EQ(identity["distorted"]["path"], identity["source"]["path"]);
    const auto context = test::read_json(after[0].folder / "context.json");
    EXPECT_EQ(platform::path_from_text(context["distorted_info"]["path"].get<string>()), new_folder / "r.mp4");
    EXPECT_TRUE(scores.load("new/r.mp4", "new/r.mp4"));
}

TEST(MetricCache, AuditLinksDuplicateRangesButLeavesOtherPairsAlone) {
    Cache scores;
    scores.save("healthy.mp4", "ref.mp4", "healthy");
    scores.save("twice.mp4", "ref.mp4", "twice");
    scores.request.recipe.range_end = 30;
    scores.save("twice.mp4", "ref.mp4", "twice");
    const auto audit = audit_saved(scores.list(), AuditOptions{});
    ASSERT_EQ(audit.health.size(), 3U);
    ASSERT_EQ(audit.card.size(), 3U);
    const auto index = [&](const string& label, bool partial) {
        const auto row = std::ranges::find_if(audit.health, [&](const auto& item) {
            return item.label == label && !item.partial.empty() == partial;
        });
        return static_cast<std::size_t>(row - audit.health.begin());
    };
    const auto& healthy = audit.health.at(index("healthy", false));
    EXPECT_EQ(healthy.reference_file, AuditFile::here);
    EXPECT_EQ(healthy.test_file, AuditFile::here);
    EXPECT_TRUE(healthy.older_format.empty() && healthy.outdated.empty() && healthy.duplicates.empty());
    EXPECT_EQ(healthy.format_version, metric_cache_format_version);
    EXPECT_EQ(healthy.devices.size(), 1U);
    const auto& whole = audit.health.at(index("twice", false));
    const auto partial = index("twice", true);
    const auto& range = audit.health.at(partial);
    EXPECT_NE(whole.id, range.id);
    EXPECT_EQ(whole.duplicates, Strings{range.id});
    EXPECT_EQ(range.duplicates, Strings{whole.id});
    EXPECT_EQ(range.partial, "range 0-30 s");
    EXPECT_EQ(audit.card.at(partial).range, "0-30 s");
    EXPECT_EQ(audit_counts(audit).duplicates, 2);
}

TEST(MetricCache, AuditDistinguishesStaleAndLostInputsAndEstimatesMissingScores) {
    Cache scores;
    const auto changed = scores.save("stale.mp4", "stale_ref.mp4", "stale");
    const auto removed = scores.save("lost.mp4", "lost_ref.mp4", "lost");
    touch(scores.folder / "stale.mp4", "written again since, at another size");
    fs::remove(scores.folder / "lost.mp4");
    fs::remove(scores.folder / "lost_ref.mp4");
    json metadata{{"format_version", 1}, {"kind", "frame"}, {"key", "psnr"}, {"provenance", {}}};
    const auto metadata_only = [&] { return npz_bytes({{"metadata", npy_text(metadata.dump())}}); };
    touch(changed / "psnr_0123456789abcdef.npz", metadata_only());
    metadata["format_version"] = metric_cache_format_version;
    touch(removed / "psnr_0123456789abcdef.npz", metadata_only());
    touch(removed / "ssim_0123456789abcdef.npz", "PK cut short");

    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    pc.scoring_gpu = "GeForce RTX 3060 Ti";
    SpeedHistory speeds;
    speeds.add("vmaf", SpeedSample{Device::gpu, 1920LL * 1080, 0.01, speed_machine(pc, Device::gpu)});
    AuditOptions options;
    options.machine = pc;
    options.wanted = {"vmaf", "psnr", "ssim"};
    options.speeds = &speeds;
    options.device_of = [](const string& key) { return key == "vmaf" ? Device::gpu : Device::cpu; };
    auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    if (rows.front().label == "lost") std::swap(rows.front(), rows.back());
    const auto audit = audit_saved(rows, options);
    ASSERT_EQ(audit.health.size(), 2U);
    ASSERT_EQ(audit.card.size(), 2U);
    const auto& stale = audit.health.at(0);
    const auto& lost = audit.health.at(1);
    EXPECT_EQ(stale.label, "stale");
    EXPECT_EQ(lost.label, "lost");
    EXPECT_EQ(stale.test_file, AuditFile::stale);
    EXPECT_TRUE(stale.stale());
    EXPECT_FALSE(stale.lost());
    EXPECT_TRUE(lost.lost());
    EXPECT_EQ(stale.older_format, Strings{"psnr"});
    EXPECT_EQ(lost.older_format, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(audit.card.at(1).missing, (Strings{"psnr", "ssim"}));
    const auto counts = audit_counts(audit);
    EXPECT_EQ(counts.stale, 1);
    EXPECT_EQ(counts.lost, 1);
    EXPECT_EQ(counts.older_format, 2);
    const auto& scored = audit.card.at(0);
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
    const CardRow& filled = again.card.at(0);
    ASSERT_GT(filled.reference_frames, 0);
    ASSERT_TRUE(filled.fill.seconds);
    EXPECT_DOUBLE_EQ(*filled.fill.seconds, 0.004 * static_cast<double>(filled.reference_frames));
    EXPECT_EQ(filled.fill.unknown, Strings{"ssim"});
    EXPECT_NE(estimate_text(filled.fill).find(" + unknown (SSIM)"), string::npos);
    EXPECT_FALSE(stale.rescore.nothing());  // its older PSNR to score again, its speed unknown then
}

}  // namespace
}  // namespace vml

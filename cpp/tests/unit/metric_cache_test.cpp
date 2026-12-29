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
#include "saved.h"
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

using test::legacy_fixture;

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

// Repeated edits by an outside writer. Read once and publish each revision with a distinct timestamp,
// even on filesystems where two quick writes land in the same tick. Only use when the app is a reader.
struct JsonEdits {
    fs::path file;
    json data = test::read_json(file);
    fs::file_time_type stamp = fs::last_write_time(file);

    void publish(const json& patch) {
        data.merge_patch(patch);
        std::ofstream out(file, std::ios::binary);
        out << data.dump();
        out.close();
        if (!out) throw std::runtime_error("Cannot write " + platform::path_text(file));
        fs::last_write_time(file, stamp += 1s);
    }
};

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

// A real folder per scenario. Strings{} saves the context and identities without any score archives.
// Leave edits unannounced by default, as when another process changes a file.
struct Cache : test::SavedScores {
    using SavedScores::SavedScores;
    fs::path source = folder / "s.mp4", distorted = folder / "t.mp4";
    fs::path root() const { return cache / "v2"; }
    fs::path index_path() const { return saved_index::file(cache); }
    std::pair<fs::path, fs::path> seed() const {
        const std::pair saved{save("a.mp4"), save("b.mp4")};
        EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
        return saved;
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
    explicit LegacyPair(const char* name = "stored") : Cache(name, AllMetrics{}), stored(legacy_fixture().at(name)) {
        touch(source, "s");
        touch(distorted, "t");
    }
    const json& stored;
    fs::path copy_python_scores(const ComparisonRecipe& recipe) const {
        const auto path = recipe_directory(cache, source, distorted, recipe);
        fs::create_directories(path);
        fs::copy(fs::path(VML_REFERENCE_DIR) / "metric_cache", path);
        return path;
    }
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
        const auto check_series = [&](const auto* actual) {
            ASSERT_NE(actual, nullptr);
            const auto& made = actual->provenance;
            const auto wanted = test::provenance_from(metric.at("provenance"));
            EXPECT_EQ(made.implementation, wanted.implementation);
            EXPECT_EQ(made.implementation_version, wanted.implementation_version);
            EXPECT_EQ(made.compute_backend, wanted.compute_backend);
            EXPECT_EQ(made.implementation_compatibility_id, wanted.implementation_compatibility_id);
            EXPECT_EQ(made.parameters, wanted.parameters);
            if constexpr (requires { actual->score; }) {
                EXPECT_EQ(actual->score, test::reference_number(metric.at("score")));
                if (!metric.contains("values")) {  // Legacy CVVDP with a pooled score only.
                    EXPECT_TRUE(actual->frame.empty());
                    EXPECT_TRUE(actual->time.empty());
                    EXPECT_TRUE(actual->values.empty());
                    return;
                }
            }
            EXPECT_EQ(actual->frame, metric.at("frame").get<vector<int>>());
            EXPECT_EQ(actual->time, test::reference_numbers(metric.at("time")));
            EXPECT_EQ(actual->values, test::floats_from(metric.at("values")));
        };
        if (metric.at("kind") == "sequence") check_series(results.sequence(key));
        else check_series(results.frame(key));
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

    // Automatic lookup and Clear must agree about which archives belong to this request.
    const auto spec = scores.spec("ssimulacra2");
    const auto files = cache_parts::score_files(scores.directory("t.mp4"), spec.key);
    ASSERT_EQ(files.size(), 2U);
    for (const auto& file : files) {
        if (metadata(file).at("provenance").at("compute_backend") != "gpu") continue;
        patch_metadata(file, [](json& meta) { meta["request"]["parameters"]["unknown"] = true; });
        EXPECT_FALSE(scores.found().has(spec.key));  // the older CPU score lacks the size mark
        EXPECT_EQ(clear_metrics(scores.cache, scores.source, scores.distorted, scores.request.recipe, {spec}), 1);
        EXPECT_TRUE(fs::exists(file));
        return;
    }
    FAIL() << "No GPU archive";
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
    const auto values = pair.frame("psnr").values;
    auto different = values;
    ++different.at(0);
    const auto check = [&](const fs::path& expected) {
        SCOPED_TRACE(expected.string());
        auto row = pair.single();
        ASSERT_EQ(row.scores.size(), 4U);
        ASSERT_EQ(row.keys(), (Strings{"psnr", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}));
        EXPECT_EQ(row.scores[0].file, shared);
        EXPECT_EQ(row.scores[1].file, expected);
        EXPECT_EQ(row.scores[1].bytes, expected == shared ? 0U : fs::file_size(legacy));

        // The preferred plain score vanished. Only reuse the actual fallback for Y when its path matches.
        const auto missing = dir / "psnr_bad.npz";
        row.scores.push_back({missing, "psnr", {}});
        std::map<fs::path, int> reads;
        const auto loaded = load_saved_comparison(row, {{"psnr", missing}}, [&](const fs::path& file) {
            ++reads[file];
            return read_saved_score(file);
        });
        ASSERT_TRUE(loaded);
        EXPECT_EQ(reads[missing], 1);
        EXPECT_EQ(reads[shared], 1);
        EXPECT_EQ(reads[legacy], expected == legacy ? 1 : 0);
        EXPECT_EQ(frame_of(loaded->first.metric_results, "psnr").values, values);
        EXPECT_EQ(frame_of(loaded->first.metric_results, y.key).values, expected == legacy ? different : values);
    };
    check(shared);
    auto arrays = read_npz(shared).value();
    arrays.at("values") = npy_float32(different);
    touch(legacy, npz_bytes({arrays.begin(), arrays.end()}));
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

void expect_timeline(const auto& metric, const vector<int>& frames, const vector<float>& values, const string& mark) {
    EXPECT_EQ(metric.frame, frames);
    EXPECT_EQ(metric.values, values);
    EXPECT_EQ(metric.provenance.parameters.at("range_frames"), mark);
    vector<double> times;
    for (int frame : frames) times.push_back(frame / 2.0);
    EXPECT_EQ(metric.time, times);
}

void expect_frames(const MetricResultSet& scores, const string& key, vector<int> frames, vector<float> values,
                   const string& mark) {
    SCOPED_TRACE(key + " " + mark);
    const auto metric = frame_of(scores, key);
    expect_timeline(metric, frames, values, mark);
    if (key == "psnr") {
        vector<double> exact;
        for (int frame : frames) exact.push_back(40.0000001 + frame);
        EXPECT_EQ(metric.exact, exact);
    }
}

void expect_windows(const MetricResultSet& scores, vector<int> frames, vector<float> values, const string& mark,
                    double pooled) {
    SCOPED_TRACE(mark);
    const auto sequence = sequence_of(scores);
    expect_timeline(sequence, frames, values, mark);
    EXPECT_EQ(sequence.score, pooled);
    EXPECT_FALSE(sequence.provenance.parameters.contains("cvvdp_frames_reached"));
}

TEST(MetricCache, LegacyDurationNeedsVmafMotionLookahead) {
    const auto limited = [](int seconds, const vector<int>& frames, bool with_windows = true) {
        Timeline t;
        t.request.recipe = t.range(0, seconds);
        for (auto key : {"vmaf", "psnr"}) t.add(key, frames);
        if (with_windows) t.windows({0, 2}, {8.5f, 9});
        t.store();
        return t.found();
    };
    const auto complete = limited(1, {0, 1, 2, 3});
    for (auto key : {"vmaf", "psnr"}) expect_frames(complete, key, {0, 1}, {40, 41}, "[0,2]");
    expect_windows(complete, {0}, {8.5f}, "[0,2]", pool_cvvdp_windows({{0, 2, 8.5f}}));
    const auto short_run = limited(1, {0, 1}, false);
    EXPECT_FALSE(short_run.has("vmaf"));
    expect_frames(short_run, "psnr", {0, 1}, {40, 41}, "[0,2]");
    const auto partial = limited(2, {0, 1, 2});
    EXPECT_FALSE(partial.has("vmaf"));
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
    t.add("psnr", {0, 1, 2, 3});  // Keeps the cut readable when the final CVVDP window is refused.
    t.windows({0, 2}, {8.5f, 9});
    t.store();
    for (int end : {2, 0}) {
        SCOPED_TRACE(end);
        EXPECT_EQ(t.cut(t.range(1, end)).metric_results.keys(), Strings{"psnr"});
    }
    expect_windows(t.cut(t.range(0, 1)).metric_results, {0}, {8.5f}, "[0,2]", pool_cvvdp_windows({{0, 2, 8.5f}}));
}

TEST(MetricCache, WholeRunSlicesKeepScoresUntilTheCropChanges) {
    Timeline t;
    const auto last = t.range(1, 2);
    const auto tail = t.range(1, 0);
    for (auto key : {"vmaf", "psnr"}) t.add(key, {0, 1, 2, 3});
    t.result.scored_bit_rate = 1234;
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

TEST(MetricCache, AFailedWithdrawalWarnsAtCompletionUnlessTheScoreWasRepaired) {
    for (bool repaired : {false, true}) {
        SCOPED_TRACE(repaired);
        LegacyPair scores;
        scores.result.source = scores.source;
        scores.result.distorted = scores.distorted;
        const auto original = std::make_shared<ComparisonResult>(scores.result);
        const auto psnr = scores.spec("psnr");
        const SaveTarget target{scores.cache, scores.distorted, scores.request.recipe, "t", {psnr}};
        WriteQueue queue;
        std::vector<RunEvent> events;
        const RunEventSink sink = [&](RunEvent event) { events.push_back(std::move(event)); };
        RunSaves run(queue, sink);
        run.save(3, target, original);
        queue.wait_until_idle();
        const auto file = metric_path(scores.directory("t.mp4"), psnr);
        ASSERT_TRUE(fs::is_regular_file(file));
        touch(file, "short write");
        run.take_back(3, only_metric(scores.frame("psnr")));
        queue.wait_until_idle();
        ASSERT_EQ(events.size(), 1u);
        if (repaired) run.save(3, target, original);
        run.end();
        ASSERT_EQ(events.size(), 2u);
        if (repaired) {
            EXPECT_EQ(std::get<run_events::ScoresSaved>(events.back()).job, 3u);
            EXPECT_TRUE(scores.found().has("psnr"));
        } else {
            const auto& failed = std::get<run_events::SaveFailed>(events.back());
            EXPECT_TRUE(failed.deleting);
            EXPECT_EQ(failed.job, 3u);
            EXPECT_NE(failed.error.find("PSNR"), string::npos);
        }
    }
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
    request.metrics = {spec("vmaf"), spec("cvvdp")};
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
    request.metrics = {spec("vmaf"), spec("cvvdp")};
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
        EXPECT_EQ(metric_count(read(base, automatic)), request.metrics.size());
        EXPECT_TRUE(fs::is_directory(now.parent_path() / old));
        EXPECT_EQ(recipe_directory(base, source, distorted, automatic), now);
        EXPECT_TRUE(fs::is_directory(now));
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
        EXPECT_EQ(displays(source_only, again).value().size(), recalculate ? 0U : 1U);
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
    EXPECT_TRUE(displays(automatic).value().empty());
    EXPECT_EQ(displays(lanczos).value().size(), 1U);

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
    request.metrics = {spec("psnr"), spec("cvvdp")};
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
    fs::create_directory(broken);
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
    for (const auto& row : chosen) EXPECT_EQ(row.reference_found, row.folder == old) << row.folder;

    // Mix in an outside folder with a real context so only its location protects it.
    SavedComparison outside;
    outside.folder = scores.folder / "elsewhere";
    fs::create_directory(outside.folder);
    fs::copy_file(fresh / "context.json", outside.folder / "context.json");
    chosen.insert(chosen.begin() + 1, outside);
    EXPECT_EQ(delete_saved_comparisons(scores.cache, chosen), (vector<bool>{true, false, true, true}));
    for (const auto& dir : {old, missing, broken}) EXPECT_FALSE(fs::exists(dir));
    EXPECT_TRUE(fs::exists(outside.folder / "context.json"));
    EXPECT_TRUE(fs::exists(fresh / "context.json"));
    const auto index = scores.index();
    ASSERT_EQ(index.size(), 1U);
    EXPECT_EQ(index.front().name, platform::path_text(fresh.filename()));
    EXPECT_EQ(scores.single().folder, fresh);
}

TEST(MetricCache, OtherDisplaysRequireCoverageEvenWhenNull) {
    Cache scores({"cvvdp"});
    auto& spec = scores.request.metrics.at(0);
    spec.coverage.reset();
    const auto files = npz_files(scores.store());
    ASSERT_EQ(files.size(), 1U);
    spec.parameters = another_display().at(0).parameters;
    const auto displays = [&] {
        return lookup_with_displays(scores.cache, scores.source, scores.distorted, scores.request).value();
    };
    ASSERT_EQ(displays().size(), 1U);
    patch_metadata(files.front(), [](json& saved) {
        auto& request = saved.at("request");
        ASSERT_TRUE(request.at("coverage").is_null());
        request.erase("coverage");
        request["unknown"] = nullptr;
    });
    EXPECT_TRUE(displays().empty());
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

TEST(MetricCache, CancelledCountAndListingCanRetry) {
    const Cache scores;
    scores.save("a.mp4");
    scores.save("b.mp4");
    const auto stopped = cache_summary(scores.cache, [] { return true; });
    EXPECT_EQ(stopped.saved.size(), 0);
    EXPECT_TRUE(stopped.saved.empty());
    int asked = 0;
    const auto cancel = [&] { return ++asked > 1; };
    EXPECT_TRUE(list_saved_comparisons(scores.cache, cancel).empty());
    EXPECT_EQ(scores.list().size(), 2U);
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 2);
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
    const Cache scores;
    const auto first = scores.save("a.mp4");
    ASSERT_EQ(scores.single().folder, first);
    const auto second = scores.save("b.mp4");
    ASSERT_EQ(scores.list().size(), 2U);
    const auto copied = scores.root() / "copied";
    fs::copy(second, copied);
    fs::remove_all(first);
    std::set<fs::path> folders;
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& row : rows) {
        EXPECT_EQ(row.label, "b.mp4");
        folders.insert(row.folder);
    }
    EXPECT_EQ(folders, (std::set<fs::path>{second, copied}));
}

// #286. Change the scores between reading two folders to catch a stale overwrite.
enum class DuringScan { clear, rebuild, erase };

void change_during_reading(DuringScan action) {
    const bool erase = action == DuringScan::erase;
    const Cache scores(erase ? Strings{"vmaf"} : Strings{"vmaf", "psnr"});
    const auto& cache = scores.cache;
    const auto a = scores.save("a.mp4");
    const auto b = scores.save("b.mp4");
    const auto [earlier, later] = std::minmax(a, b);
    // A save only updates an existing index. Start cold except for the rebuild.
    if (action == DuringScan::rebuild) {
        ASSERT_EQ(scores.list().size(), 2U);
    }
    int calls = 0;
    const auto between_folders = [&] {
        if (++calls != 2) return false;
        if (erase) {
            SavedComparison first;
            first.folder = earlier;  // index scans folders in name order
            EXPECT_EQ(delete_saved_comparisons(cache, {first}), vector<bool>{true});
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
        const auto after = saved_index::comparisons(cache, between_folders);
        ASSERT_TRUE(after);
        if (erase) {
            // #287. Check this listing. A second listing would remove a ghost anyway.
            ASSERT_EQ(after->size(), 1U);
            EXPECT_EQ(after->front().name, platform::path_text(later.filename()));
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
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 0);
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
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 2);
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(saved_index::rebuild(scores.cache), 2);
    EXPECT_EQ(scores.index().size(), 2U);
}

TEST(MetricCache, RecoverDamagedIndexPage) { check_index_damage(4096); }
TEST(MetricCache, RecoverDamagedIndexHeader) { check_index_damage(0); }

#ifdef _WIN32
TEST(MetricCache, RebuildRetriesLockedFiles) {
    Cache scores;
    const auto healthy = scores.save("test.mp4", "good.mp4", "healthy");
    // The locked folders need only their real context and identity files.
    scores.request.metrics.clear();
    const auto context = scores.save("test.mp4", "a.mp4", "context");
    const auto identity = scores.save("test.mp4", "b.mp4", "identity");
    ASSERT_EQ(scores.index().size(), 3U);
    {
        const HeldFile held_context(context / "context.json");
        const HeldFile held_identity(identity / "identity.json");
        ASSERT_TRUE(held_context.open());
        ASSERT_TRUE(held_identity.open());
        EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
        // Read the surviving row without triggering another scan.
        const string name = platform::path_text(healthy.filename());
        const auto kept = saved_index::records(scores.cache, {name}, {});
        ASSERT_TRUE(kept);
        ASSERT_EQ(kept->size(), 1U);
        EXPECT_EQ(kept->front().name, name);
    }
    const auto recovered = scores.index();
    EXPECT_EQ(recovered.size(), 3U);
    const auto check = [&](const fs::path& folder, const string& label, const string& reference) {
        SCOPED_TRACE(label);
        const auto row = std::ranges::find(recovered, platform::path_text(folder.filename()), &IndexedComparison::name);
        ASSERT_NE(row, recovered.end());
        EXPECT_EQ(row->label, label);
        EXPECT_EQ(row->source_identity, file_identity(scores.folder / reference));
    };
    check(healthy, "healthy", "good.mp4");
    check(context, "context", "a.mp4");
    check(identity, "identity", "b.mp4");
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
    const Cache scores(Strings{});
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

string save_test_bitrate(const Cache& scores, const fs::path& saved, const fs::path& video, long long bytes = 1000) {
    const auto hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = video;
    bitrate.data = bitrate_data(video, {0.0}, {1 / 24.0}, {bytes}, {true});
    save_bitrate(scores.cache, hash, bitrate);
    return hash;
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
    const auto [a, b] = scores.seed();
    const auto hash_a = save_test_bitrate(scores, a, folder / "a.mp4");
    const auto hash_b = save_test_bitrate(scores, b, folder / "b.mp4");
    ASSERT_TRUE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    fs::path last;  // the last of a's files by name, after its context.json
    std::ptrdiff_t files = 0;
    for (const auto& file : fs::directory_iterator(a)) {
        last = (std::max)(last, file.path());
        ++files;
    }
    HeldFile held(last);
    ASSERT_TRUE(held.open());
    const auto cleared = clear_saved_results(cache);
    held.release();
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_EQ(cleared.failed, Paths{a});
    EXPECT_FALSE(fs::exists(b));
    EXPECT_EQ(std::distance(fs::directory_iterator(a), {}), files);
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    const auto listed = scores.single();
    EXPECT_EQ(listed.folder, a);

    SavedComparison gone;
    gone.folder = b;
    const ClearedResults again = delete_and_count(cache, {listed, gone});
    EXPECT_EQ(again.removed, 1);
    EXPECT_TRUE(again.failed.empty());
    // On a drive that went away, nothing is known to be gone.
    const auto unplugged = folder / "unplugged";
    gone.folder = unplugged / "v2" / b.filename();
    EXPECT_EQ(delete_and_count(unplugged, {gone}).failed, Paths{gone.folder});
}

// Without the surviving comparison's identity, no bitrate can safely be discarded.
TEST(MetricCache, DeleteAllKeepsBitrateWhenIdentityIsLocked) {
    const Cache scores;
    const auto saved = scores.store();
    const auto hash = save_test_bitrate(scores, saved, scores.distorted);
    {
        const HeldFile identity(saved / "identity.json");
        ASSERT_TRUE(identity.open());
        EXPECT_EQ(clear_saved_results(scores.cache).failed, Paths{saved});
    }
    EXPECT_TRUE(saved_bitrate_of_file(scores.cache, hash, scores.distorted));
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
        copy_keeping_time(folder / from, folder / to);
        if (later != 0s) change_time(folder / to, later);
    }
    auto with_stream(const string& test, const string& ref = "s.mkv") const {
        StreamReads whole{.whole = true};
        return load(test, ref, &whole);
    }
};

// Test files contain "first packets/rest|container". A bare separator means raw pictures,
// and "!" simulates an unreadable stream. Remuxes change only the bytes after the separator.
optional<string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&) {
    std::ifstream in(file, std::ios::binary);
    string stream;
    if (!std::getline(in, stream, '|') || stream == "!") return nullopt;
    return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
}

enum class Remux { hit, miss, deferred, cancelled };

struct Streams : StreamPair {
    explicit Streams(const Strings& keys = {"vmaf"}) : StreamPair(keys) {
        folder.write("s.mkv", "R/ref|mkv");
        folder.write("t.mkv", "A/a|mkv");
        enable_stream_reads();
    }

    void enable_stream_reads() {
        set_stream_fingerprinter([this](const fs::path& file, int packets, const CancelToken& cancel) {
            reads.push_back((packets ? "prefix " : "whole ") + platform::path_text(file.filename()));
            return read_fixture_stream(file, packets, cancel);
        });
    }

    // Two references can show the same sampled pictures and differ later in the stream.
    void sample_pictures() {
        set_video_fingerprinter([this](const fs::path& file, const CancelToken& cancel) {
            reads.push_back("pictures " + platform::path_text(file.filename()));
            return read_fixture_stream(file, 1, cancel);
        });
    }

    // A miss alone doesn't tell us whether we rejected a file before reading its whole stream.
    auto expect(const string& test, const string& ref, Remux answer, const Strings& work = {}) {
        SCOPED_TRACE(ref + " / " + test + " expecting " + testing::PrintToString(work));
        reads.clear();
        announced.clear();
        StreamReads access{.whole = answer != Remux::deferred};
        access.announce = [&](const auto& file) { announced.push_back(file); };
        if (answer == Remux::cancelled) access.cancel.cancel();
        auto found = load(test, ref, &access);
        EXPECT_EQ(found.has_value(), answer == Remux::hit);
        EXPECT_EQ(access.whole_wanted, answer == Remux::deferred);
        EXPECT_EQ(reads, work);
        if (answer == Remux::cancelled) {
            EXPECT_TRUE(announced.empty());
        }
        if (found) {
            EXPECT_EQ(found->first.source, folder / ref);
            EXPECT_EQ(found->first.distorted, folder / test);
            EXPECT_EQ(found->first.source_info.path, folder / ref);
            EXPECT_EQ(found->first.distorted_info.path, folder / test);
        }
        return found;
    }

    Paths announced;
    Strings reads;
    test::FingerprintersOff reset;
};

TEST(MetricCache, RemuxedReferenceRequiresMatchingPicturesStreamAndTest) {
    Streams scores;
    scores.sample_pictures();
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();
    EXPECT_EQ(scores.reads, Strings{"pictures s.mkv"});
    const auto remux = folder.write("remux.mp4", "R/ref|mp4");
    scores.expect("t.mkv", "remux.mp4", Remux::miss);
    ASSERT_TRUE(scores.record());

    // Reject a known wrong stream or a different test before decoding any pictures.
    scores.expect("t.mkv", "t.mkv", Remux::miss);
    folder.write("new.mkv", "B/b|new");
    scores.expect("new.mkv", "remux.mp4", Remux::miss);
    folder.write("other.mp4", "X/ref|mp4");
    scores.expect("t.mkv", "other.mp4", Remux::miss, {"pictures other.mp4"});
    scores.expect("t.mkv", "remux.mp4", Remux::deferred, {"pictures remux.mp4"});
    scores.expect("t.mkv", "remux.mp4", Remux::hit, {"whole remux.mp4"});
    folder.write("edited.mp4", "R/different|mp4");
    scores.expect("t.mkv", "edited.mp4", Remux::miss, {"pictures edited.mp4", "whole edited.mp4"});
    scores.confirm("t.mkv", "remux.mp4");
    EXPECT_EQ(identity_of(saved)["source"]["confirmed"], json::array({file_identity(remux)}));

    // A malformed primary path still permits recording a newly verified remux.
    const auto moved = folder.write("moved.mp4", "R/ref|other");
    scores.expect("t.mkv", "moved.mp4", Remux::hit, {"pictures moved.mp4", "whole moved.mp4"});
    test::edit_json(saved / "identity.json", [](json& data) { data["source"]["path"] = 5; });
    scores.confirm("t.mkv", "moved.mp4");
    EXPECT_EQ(identity_of(saved)["source"]["confirmed"], json::array({file_identity(remux), file_identity(moved)}));
}

TEST(MetricCache, RawRemuxDefersTheWholeReadAndLoadsBothKindsOfScoreOnce) {
    Streams scores({"vmaf", "cvvdp"});
    auto& recipe = scores.request.recipe;
    recipe.test_rate = 24000.0 / 1001.0;
    const auto saved = scores.put_pair();
    EXPECT_TRUE(scores.reads.empty());
    EXPECT_FALSE(identity_of(saved)["distorted"].contains("stream"));
    ASSERT_TRUE(scores.wanted());
    const auto stamp = fs::last_write_time(saved / "identity.json");
    ASSERT_TRUE(scores.record());
    fs::last_write_time(saved / "identity.json", stamp);  // both writes in a single clock tick
    EXPECT_FALSE(scores.wanted());
    EXPECT_FALSE(scores.record());
    EXPECT_FALSE(scores.wanted("never saved.mkv"));
    EXPECT_EQ(scores.reads, (Strings{"prefix t.mkv", "whole t.mkv", "whole s.mkv"}));
    const auto identity = identity_of(saved);
    EXPECT_EQ(identity["distorted"]["rate"], "23.98");
    EXPECT_EQ(identity["distorted"]["stream_head"], "A");
    EXPECT_EQ(identity["distorted"]["stream"], "A/a");
    EXPECT_EQ(identity["source"]["stream"], "R/ref");
    EXPECT_EQ(identity["source"]["stream_format"], stream_fingerprint_format);

    scores.folder.write("t.265", "A/a|raw");
    EXPECT_FALSE(recipe.identity().contains("test_rate"));
    recipe.test_raw = true;
    EXPECT_DOUBLE_EQ(recipe.identity()["test_rate"].get<double>(), 23.976);
    scores.expect("t.265", "s.mkv", Remux::cancelled);
    scores.expect("t.265", "s.mkv", Remux::deferred, {"prefix t.265"});
    EXPECT_NE(scores.directory("t.265", "s.mkv"), saved);
    EXPECT_EQ(scores.reads, Strings{"prefix t.265"});
    {
        SCOPED_TRACE("cancelled with prefix in cache");
        scores.expect("t.265", "s.mkv", Remux::cancelled);
    }
    const auto found = scores.expect("t.265", "s.mkv", Remux::hit, {"whole t.265"});
    ASSERT_TRUE(found);
    const auto& metrics = found->first.metric_results;
    EXPECT_EQ(frame_of(metrics, "vmaf").values, scores.frame("vmaf").values);
    EXPECT_EQ(sequence_of(metrics).score, sequence_of(scores.result.metric_results).score);
    EXPECT_EQ(scores.directory("t.265", "s.mkv"), saved);
    EXPECT_EQ(scores.reads, Strings{"whole t.265"});
    EXPECT_EQ(scores.announced, Paths{scores.folder / "t.265"});
}

TEST(MetricCache, RejectWrongRateBeforePacketsAndWrongPrefixOrReferenceBeforeFullStream) {
    Streams scores;
    auto& recipe = scores.request.recipe;
    recipe.test_rate = 24;
    scores.put_pair();
    ASSERT_TRUE(scores.record());
    scores.folder.write("t.265", "A/a|raw");
    recipe.test_raw = true;
    recipe.test_rate = 25;
    scores.expect("t.265", "s.mkv", Remux::miss);
    recipe.test_rate = 24.003;  // Matches 24.00 at the saved precision.
    scores.expect("t.265", "s.mkv", Remux::hit, {"prefix t.265", "whole t.265"});

    recipe.test_raw = false;
    recipe.test_rate = 24;
    scores.folder.write("other.mkv", "B/b|mkv");
    scores.folder.write("other ref.mkv", "X/x|mkv");
    scores.folder.write("t.mp4", "A/a|mp4");
    scores.folder.write("zoned.mkv", "A/b|mkv");
    scores.expect("other.mkv", "s.mkv", Remux::miss, {"prefix other.mkv"});
    scores.expect("t.mp4", "other ref.mkv", Remux::miss, {"prefix t.mp4"});
    scores.expect("zoned.mkv", "s.mkv", Remux::miss, {"prefix zoned.mkv", "whole zoned.mkv"});
    scores.expect("t.mp4", "s.mkv", Remux::hit, {"whole t.mp4"});
}

TEST(MetricCache, MissingOrObsoleteStreamIdentityRequiresRecordingBeforeRemuxLookup) {
    Streams scores;
    scores.request.recipe.test_rate = 24;
    scores.folder.write("t.mp4", "A/a|mp4");
    const auto saved = scores.put_pair();
    ASSERT_TRUE(fs::remove(saved / "identity.json"));
    ASSERT_TRUE(scores.with_stream("t.mkv"));
    EXPECT_FALSE(fs::exists(saved / "identity.json"));
    EXPECT_FALSE(scores.wanted());
    scores.confirm("t.mkv");
    set_stream_fingerprinter(nullptr);
    ASSERT_TRUE(scores.wanted());
    EXPECT_FALSE(scores.record());
    ASSERT_TRUE(scores.wanted());
    scores.enable_stream_reads();
    EXPECT_TRUE(scores.wanted());
    scores.expect("t.mp4", "s.mkv", Remux::miss);
    ASSERT_TRUE(scores.record());
    EXPECT_EQ(identity_of(saved)["distorted"]["stream_format"], stream_fingerprint_format);
    scores.expect("t.mp4", "s.mkv", Remux::hit, {"prefix t.mp4", "whole t.mp4"});

    test::edit_json(saved / "identity.json", [](json& identity) { identity["distorted"].erase("stream_format"); });
    change_time(saved, 2s);
    SCOPED_TRACE("obsolete stream format");
    scores.expect("t.mp4", "s.mkv", Remux::miss);
    EXPECT_TRUE(scores.wanted());
    ASSERT_TRUE(scores.record());
    scores.expect("t.mp4", "s.mkv", Remux::hit);
    set_stream_fingerprinter(nullptr);
    EXPECT_FALSE(scores.with_stream("t.mp4"));
}

TEST(MetricCache, ChangedTimeRequiresWholeStreamAndOnlyVerifiedCopiesAreRemembered) {
    Streams scores;
    const auto saved = scores.put_pair();
    scores.copy("t.mkv", "test copy.mkv", 1h);
    scores.copy("s.mkv", "ref copy.mkv", 1h);
    EXPECT_FALSE(scores.load("test copy.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t.mkv", "ref copy.mkv"));
    ASSERT_TRUE(scores.record());
    scores.expect("test copy.mkv", "s.mkv", Remux::deferred, {"prefix test copy.mkv"});
    scores.expect("test copy.mkv", "s.mkv", Remux::hit, {"whole test copy.mkv"});
    scores.expect("t.mkv", "ref copy.mkv", Remux::hit, {"whole ref copy.mkv"});

    // Simulate an edit outside the sampled bytes: same sampled hash, different full stream.
    for (const char* name : {"edited.mkv", "prefix.mkv"}) scores.copy("t.mkv", name, 1h);
    set_stream_fingerprinter([](const auto& file, int packets, const CancelToken&) -> optional<string> {
        if (file.filename() == "prefix.mkv") {
            EXPECT_GT(packets, 0);  // a mismatched prefix already rules out the copy
            return "B";
        }
        return packets ? "A" : "A/edited";
    });
    EXPECT_FALSE(scores.with_stream("prefix.mkv"));
    EXPECT_FALSE(scores.with_stream("edited.mkv"));
    scores.confirm("test copy.mkv");
    EXPECT_EQ(identity_of(saved)["distorted"]["confirmed"],
              json::array({file_identity(scores.folder / "test copy.mkv")}));
    set_stream_fingerprinter(nullptr);
    EXPECT_TRUE(scores.load("test copy.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("edited.mkv", "s.mkv"));
}

// FAT rounding can make two distinct saved times indistinguishable on either side.
TEST(MetricCache, AcceptRoundedTimeOnlyWhenUnambiguous) {
    StreamPair scores;
    const auto test = fine_time(scores.folder.write("t.mkv", "the test video"));
    const auto reference = fine_time(scores.folder.write("s.mkv", "the reference"));
    scores.put_pair();
    const auto copy_at = [&](const string& from, const string& to, fs::file_time_type stamp) {
        fs::copy_file(scores.folder / from, scores.folder / to);
        fs::last_write_time(scores.folder / to, stamp);
    };
    copy_at("t.mkv", "fat.mkv", on_fat(test));
    copy_at("t.mkv", "later.mkv", test + 1s);
    copy_at("t.mkv", "next.mkv", on_fat(test) + 2s);
    EXPECT_TRUE(scores.with_stream("fat.mkv"));
    EXPECT_FALSE(scores.with_stream("later.mkv"));
    EXPECT_FALSE(scores.with_stream("next.mkv"));
    scores.save("later.mkv", "s.mkv");
    EXPECT_FALSE(scores.with_stream("fat.mkv"));

    copy_at("s.mkv", "ref later.mkv", reference + 1s);
    copy_at("s.mkv", "ref fat.mkv", on_fat(reference));
    EXPECT_TRUE(scores.load("t.mkv", "ref fat.mkv"));
    scores.save("t.mkv", "ref later.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "ref fat.mkv"));

    copy_at("t.mkv", "exact.mkv", test);
    EXPECT_TRUE(scores.with_stream("exact.mkv"));
    int failed = 0;
    const test::FingerprintersOff reset;
    set_stream_fingerprinter(read_fixture_stream);
    ASSERT_TRUE(scores.record());
    // If reading the copy fails, matching size, samples and precise timestamp still suffice.
    copy_at("t.mkv", "dropped.mkv", test);
    set_stream_fingerprinter([&](const auto&, int, const CancelToken&) -> optional<string> {
        ++failed;
        return nullopt;
    });
    EXPECT_TRUE(scores.with_stream("dropped.mkv"));
    EXPECT_EQ(failed, 1);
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

TEST(MetricCache, LookupDuringWriteReadsCommittedIndexAndScanReadsDisk) {
    StreamPair scores(Strings{});
    const auto saved = scores.put_pair();
    scores.copy("t.mkv", "copy.mkv");
    ASSERT_EQ(scores.index().size(), 1U);
    test::edit_json(saved / "identity.json", [](json& data) { data["distorted"]["sampled"] = "changed"; });
    fs::copy(saved, scores.root() / "0000 made by another program");
    {
        const Database writer(scores.cache);
        ASSERT_EQ(sqlite3_exec(writer.handle, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
        EXPECT_EQ(scores.directory("copy.mkv", "s.mkv"), saved);
        EXPECT_EQ(sqlite3_exec(writer.handle, "ROLLBACK", nullptr, nullptr, nullptr), SQLITE_OK);
    }
    const auto scan = scores.folder / "scan";
    fs::rename(scores.cache, scan);
    test::remove_index(scan);
    scores.cache = scan;
    EXPECT_FALSE(fs::exists(scores.directory("copy.mkv", "s.mkv")));
}

// The warm index, the index at a new location and a cold scan must agree.
struct LookupCase {
    string reference, test;
    fs::path expected;  // empty for a miss
};

void check_lookups(const StreamPair& scores, const vector<LookupCase>& cases) {
    const auto check = [&](const fs::path& base) {
        SCOPED_TRACE(platform::path_text(base));
        for (const auto& [ref, test, expected] : cases) {
            SCOPED_TRACE(ref + " / " + test);
            StreamReads whole{.whole = true};
            const auto path = recipe_directory(base, scores.folder / ref, scores.folder / test,
                                               scores.request.recipe, &whole);
            if (expected.empty()) {
                EXPECT_FALSE(fs::exists(path)) << path;
            } else {
                EXPECT_EQ(path, base / "v2" / expected.filename());
                EXPECT_TRUE(fs::exists(path / "context.json"));
            }
        }
    };
    check(scores.cache);
    const auto indexed = scores.folder / "indexed";
    fs::rename(scores.cache, indexed);
    ASSERT_TRUE(fs::exists(saved_index::file(indexed)));
    check(indexed);
    const auto files = scores.folder / "files";
    fs::rename(indexed, files);
    test::remove_index(files);
    check(files);
    EXPECT_FALSE(fs::exists(saved_index::file(files)));
}

TEST(MetricCache, IndexedAndScannedLookupsDistinguishRemuxesAndRenamedPairs) {
    Streams scores({"psnr"});
    scores.sample_pictures();
    scores.result.source_info.path = scores.folder / "s.mkv";
    scores.result.distorted_info.path = scores.folder / "t.mkv";
    scores.folder.write("s2.mkv", "S/ref|mkv");
    const auto first = scores.put_pair();
    scores.result.source_info.path = scores.folder / "s2.mkv";
    const auto second = scores.save("t.mkv", "s2.mkv");
    ASSERT_NE(first, second);
    ASSERT_TRUE(scores.record());
    ASSERT_EQ(scores.index().size(), 2U);
    fs::create_directories(scores.folder / "moved");
    for (auto name : {"s.mkv", "t.mkv"}) scores.copy(name, string("moved/") + name);
    scores.copy("t.mkv", "renamed.mkv");
    scores.copy("s2.mkv", "copy.mkv");
    scores.expect("renamed.mkv", "copy.mkv", Remux::hit,
                  {"whole copy.mkv", "prefix renamed.mkv", "whole renamed.mkv"});
    scores.folder.write("remux.mp4", "R/ref|mp4");
    scores.folder.write("other.mp4", "X/ref|mp4");
    check_lookups(scores, {{"s.mkv", "renamed.mkv", first},
                           {"moved/s.mkv", "moved/t.mkv", first},
                           {"remux.mp4", "t.mkv", first},
                           {"copy.mkv", "renamed.mkv", second},
                           {"other.mp4", "t.mkv", {}}});
}

TEST(MetricCache, IndexedAndScannedLookupsIgnoreDeletedFoldersButFindLegacyPairs) {
    StreamPair scores(Strings{});
    const auto gone = scores.save("gone.mkv", "ref.mkv");
    const auto legacy = scores.put_pair();
    ASSERT_TRUE(fs::remove(legacy / "identity.json"));
    ASSERT_EQ(scores.index().size(), 2U);
    fs::remove_all(gone);
    fs::create_directories(scores.folder / "moved");
    for (auto name : {"s.mkv", "t.mkv"}) fs::rename(scores.folder / name, scores.folder / "moved" / name);
    scores.copy("gone.mkv", "renamed.mkv");
    scores.folder.write("other.mkv", "larger test");
    check_lookups(scores, {{"ref.mkv", "renamed.mkv", {}},
                           {"moved/s.mkv", "moved/t.mkv", legacy},
                           {"moved/s.mkv", "other.mkv", {}}});
}

#ifdef _WIN32
TEST(MetricCache, LockedPendingIdentityCannotUseOldIndexRow) {
    StreamPair scores(Strings{});
    const auto original = scores.put_pair();
    auto& folder = scores.folder;
    scores.copy("t.mkv", "t renamed.mkv");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto copy = folder / "copy";
    fs::copy(scores.cache, copy, fs::copy_options::recursive);
    const auto copied = copy / "v2" / original.filename();
    const auto name = platform::path_text(original.filename());
    const auto indexed = saved_index::records(copy, {name}, {});
    ASSERT_TRUE(indexed);
    ASSERT_EQ(indexed->size(), 1U);
    ASSERT_EQ(indexed->front().name, name);
    ASSERT_EQ(json::parse(indexed->front().identity), identity_of(original));
    StreamReads whole{.whole = true};
    const auto lookup = [&](const fs::path& base) {
        return recipe_directory(base, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe, &whole);
    };
    // Warm only the original. The copied index must answer independently.
    ASSERT_EQ(lookup(scores.cache), original);
    for (const auto& directory : {original, copied}) {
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
    const StreamPair scores(Strings{});
    const auto& cache = scores.cache;
    const auto indexed = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto unindexed = cache / "v2" / "0000 made by another program";
    fs::copy(indexed, unindexed);
    // Inspect the marks directly. A listing here would retry the locked folders.
    const auto check_marks = [&](const StringSet& expected) {
        const Database db(cache);
        sqlite3_stmt* statement = nullptr;
        const int status = sqlite3_prepare_v2(db.handle, "SELECT name, open FROM folder_state", -1, &statement, nullptr);
        std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> rows(statement, sqlite3_finalize);
        ASSERT_EQ(status, SQLITE_OK);
        StringSet marked;
        int step;
        while ((step = sqlite3_step(rows.get())) == SQLITE_ROW) {
            const auto* name = sqlite3_column_text(rows.get(), 0);
            ASSERT_NE(name, nullptr);
            marked.emplace(reinterpret_cast<const char*>(name));
            EXPECT_GT(sqlite3_column_int(rows.get(), 1), 0);
        }
        ASSERT_EQ(step, SQLITE_DONE);
        EXPECT_EQ(marked, expected);
    };
    {
        const HeldFile first(indexed / "context.json");
        ASSERT_TRUE(first.open());
        const HeldFile second(unindexed / "context.json");
        ASSERT_TRUE(second.open());
        saved_index::changed(Paths{indexed, unindexed});
    }
    check_marks({platform::path_text(indexed.filename()), platform::path_text(unindexed.filename())});
    fs::remove_all(indexed);
    fs::remove_all(unindexed);

    const auto listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed);
    EXPECT_TRUE(listed->empty());
    check_marks({});
}
#endif

TEST(MetricCache, RepairMalformedReferenceIdentityWithoutReusingAnUnverifiedCopy) {
    StreamPair scores;
    const auto saved = scores.put_pair();
    ASSERT_EQ(scores.index().size(), 1U);
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"] = nullptr; });
    saved_index::changed(saved);
    EXPECT_FALSE(fs::exists(scores.cache / "saved_results.stale"));
    const auto rows = scores.index();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_TRUE(rows.front().source_identity.empty());
    scores.copy("s.mkv", "copy.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "copy.mkv"));
    ASSERT_EQ(scores.put_pair(), saved);
    EXPECT_EQ(identity_of(saved)["source"]["path"], file_identity(scores.folder / "s.mkv"));
    EXPECT_TRUE(scores.load("t.mkv", "copy.mkv"));
}

// #205. Reuse both forms of a recorded reference fingerprint until the file changes.
TEST(MetricCache, ReuseRecordedPicturesAndStreamAcrossSavesAndComparisons) {
    // Only context and identity participate in fingerprint reuse. Keep every save
    // on the real store_result path without writing an unrelated score archive.
    Streams scores(Strings{});
    const auto first = scores.put_pair();
    test::edit_json(first / "identity.json", [](json& identity) {
        identity["source"].update({{"video", "recorded pictures"}, {"stream", "recorded stream"},
                                   {"stream_format", stream_fingerprint_format}});
    });
    const auto moved = scores.folder.write("moved.mp4", "R/ref|other");
    scores.sample_pictures();
    ASSERT_EQ(scores.put_pair(), first);
    const auto preserved = identity_of(first).at("source");
    EXPECT_EQ(preserved.at("video"), "recorded pictures");
    EXPECT_EQ(preserved.at("stream"), "recorded stream");
    const auto second = scores.save("next.mkv", "s.mkv");
    ASSERT_TRUE(scores.record("next.mkv"));
    fingerprint_ahead(scores.folder / "s.mkv", scores.cache, CancelToken());
    const auto source = identity_of(second).at("source");
    EXPECT_EQ(source.at("stream"), "recorded stream");
    EXPECT_EQ(source.at("video"), "recorded pictures");
    EXPECT_EQ(scores.reads, (Strings{"prefix next.mkv", "whole next.mkv"}));

    // A reference confirmed by another process may also supply its whole stream.
    test::edit_json(first / "identity.json", [&](json& data) {
        data["source"]["confirmed"] = json::array({file_identity(moved)});
    });
    cache_parts::recorded_changed(first);
    const auto other = scores.save("u.mkv", "moved.mp4");
    EXPECT_EQ(identity_of(other)["source"]["stream"], "recorded stream");
    EXPECT_EQ(scores.reads, (Strings{"prefix next.mkv", "whole next.mkv", "pictures moved.mp4"}));
    scores.reads.clear();
    touch(scores.folder / "s.mkv", "X/new reference|mkv");
    const auto changed = scores.put_pair();
    EXPECT_EQ(scores.reads, Strings{"pictures s.mkv"});
    const auto replaced = identity_of(changed).at("source");
    EXPECT_EQ(replaced.at("video"), "X");
    EXPECT_FALSE(replaced.contains("stream"));
}

// Both browsing and lookup must reject malformed fields with no valid fallback.
TEST(MetricCache, ADamagedSavedFieldReadsAsSavedOrNotAtAll) {
    Cache scores;
    scores.request.recipe.leads.source = 36;
    scores.request.recipe.scale_direction = ScaleDirection::distorted_to_source;
    scores.result.leads.source = 36;
    scores.result.scale_direction = ScaleDirection::distorted_to_source;
    const auto saved = scores.store();
    JsonEdits context{saved / "context.json"};
    const auto original = context.data;
    ASSERT_TRUE(original.at("recipe").contains("lead_frames"));
    const auto check = [&](const json& patch, bool expected) {
        SCOPED_TRACE(patch.dump());
        if (!patch.empty()) {
            context.data = original;
            context.publish(patch);
        }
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

TEST(MetricCache, ConcurrentReadersShareOneRetryAfterCancelledFingerprint) {
    StreamPair scores(Strings{});
    const auto source = scores.folder.write("s.mkv", "reference");
    CancelToken stop;
    int decodes = 0;
    std::mutex mutex;
    const test::FingerprintersOff reset;
    set_video_fingerprinter([&](const auto&, const CancelToken&) -> optional<string> {
        const std::lock_guard lock(mutex);
        if (++decodes == 1) {
            stop.cancel();
            return "discard even if decoding finished";
        }
        return "retry " + std::to_string(decodes - 1);
    });
    fingerprint_ahead(source, scores.cache, stop);
    ASSERT_TRUE(stop.cancelled());
    ASSERT_EQ(decodes, 1);

    // Release both readers together. Whether the second joins a pending read or sees
    // its cached answer, they and the next save must share the one successful decode.
    std::condition_variable start;
    int ready = 0;
    const auto retry = [&] {
        std::unique_lock lock(mutex);
        ++ready;
        start.notify_all();
        start.wait(lock, [&] { return ready == 2; });
        lock.unlock();
        return cache_parts::video_of(source);
    };
    optional<string> background;
    std::thread worker([&] { background = retry(); });
    const auto foreground = retry();
    worker.join();
    EXPECT_EQ(background, "retry 1");
    EXPECT_EQ(foreground, background);
    EXPECT_EQ(identity_of(scores.put_pair())["source"]["video"], "retry 1");
    EXPECT_EQ(decodes, 2);
}

// External changes require a modified directory time. Our own saves invalidate the listing immediately.
TEST(MetricCache, ListingRecognizesLocalSavesAndExternalChanges) {
    StreamPair scores(Strings{});
    const auto& folder = scores.folder;
    for (const string name : {"t", "u", "w"}) {
        folder.write(name, name);
        scores.copy(name, name + " copy");
    }
    const auto local = scores.save("t");
    const auto base = std::exchange(scores.cache, folder / "external");
    const auto elsewhere = scores.save("u");
    scores.cache = base;
    const auto root = scores.root();
    ASSERT_EQ(scores.directory("t copy"), local);
    const auto stamp = fs::last_write_time(root);
    const auto external = root / elsewhere.filename();
    fs::rename(elsewhere, external);
    fs::last_write_time(root, stamp);
    EXPECT_NE(scores.directory("u copy"), external);
    fs::last_write_time(root, stamp + 1s);
    EXPECT_EQ(scores.directory("u copy"), external);

    const auto recent = scores.save("w");
    fs::last_write_time(root, stamp + 1s);
    EXPECT_EQ(scores.directory("w copy"), recent);
    fs::remove_all(local);
    fs::last_write_time(root, stamp + 1s);
    EXPECT_NE(scores.directory("t copy"), local);

    // A warm entry should not re-parse the unchanged folder.
    const auto identity = recent / "identity.json";
    ASSERT_EQ(scores.directory("w copy"), recent);
    {
        std::fstream file(identity, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(file << string(fs::file_size(identity), ' '));
    }
    EXPECT_EQ(scores.directory("w copy"), recent);
}

TEST(MetricCache, RawPicturesRecordAnEmptyStreamButFailuresAndMissingReferencesStayAbsent) {
    Streams scores(Strings{});
    scores.folder.write("raw.y4m", "|reference");
    scores.folder.write("test.y4m", "|test");
    scores.folder.write("broken.mkv", "!|unreadable");
    const auto raw = scores.save("test.y4m", "raw.y4m");
    const auto broken = scores.save("t.mkv", "broken.mkv");
    const auto missing = scores.save("u.mkv", "gone.mkv");
    const auto gone = file_identity(scores.folder / "gone.mkv");
    ASSERT_TRUE(fs::remove(scores.folder / "gone.mkv"));

    const auto check = [&](const string& test, const fs::path& saved, const string& reference,
                           optional<string> source_stream, const string& test_stream) {
        SCOPED_TRACE(test);
        EXPECT_TRUE(scores.record(test));
        EXPECT_FALSE(scores.wanted(test));
        EXPECT_FALSE(scores.record(test));
        const auto identity = identity_of(saved);
        const auto& source = identity.at("source");
        EXPECT_EQ(source.at("path"), reference);
        if (source_stream) {
            EXPECT_EQ(source.at("stream"), *source_stream);
        } else {
            EXPECT_FALSE(source.contains("stream"));
        }
        EXPECT_EQ(identity.at("distorted").at("stream"), test_stream);
    };
    check("test.y4m", raw, file_identity(scores.folder / "raw.y4m"), "", "");
    check("t.mkv", broken, file_identity(scores.folder / "broken.mkv"), nullopt, "A/a");
    check("u.mkv", missing, gone, nullopt, "u.mkv");
    EXPECT_EQ(scores.reads, (Strings{"prefix test.y4m", "whole test.y4m", "whole raw.y4m",
                                     "prefix t.mkv", "whole t.mkv", "whole broken.mkv",
                                     "prefix u.mkv", "whole u.mkv"}));
}

TEST(MetricCache, CancelledStreamRecordingCanRetryButCannotPublishAnEditedTest) {
    Streams scores(Strings{});
    const auto saved = scores.put_pair();
    const auto before = identity_of(saved);
    CancelToken stop;
    const auto test = scores.folder / "t.mkv";
    EXPECT_FALSE(record_streams(scores.cache, test, stop, [&](const auto&) { stop.cancel(); }));
    EXPECT_TRUE(stop.cancelled());
    EXPECT_EQ(scores.reads, Strings{"prefix t.mkv"});
    EXPECT_EQ(identity_of(saved), before);
    ASSERT_TRUE(scores.wanted());
    EXPECT_FALSE(record_streams(scores.cache, test, {}, [&](const auto& path) {
        if (path == test) touch(test, "A/different|mkv");
    }));
    EXPECT_EQ(scores.reads, (Strings{"prefix t.mkv", "whole t.mkv", "whole s.mkv"}));
    EXPECT_EQ(identity_of(saved), before);
}

TEST(MetricCache, ANewStreamDropsConfirmationsFromBothRecordingAndResaving) {
    Streams scores(Strings{});
    const auto saved = scores.put_pair();
    const auto add_confirmation = [&](const string& stream) {
        test::edit_json(saved / "identity.json", [&](json& identity) {
            auto& test = identity["distorted"];
            test["confirmed"] = json::array({file_identity(scores.folder / "s.mkv")});
            if (!stream.empty()) {
                test["stream"] = stream;
                test["stream_head"] = stream;
                test["stream_format"] = stream_fingerprint_format;
            }
        });
        cache_parts::recorded_changed(saved);
    };
    const auto check_stream = [&](const char* action) {
        SCOPED_TRACE(action);
        const auto identity = identity_of(saved);
        const auto& test = identity.at("distorted");
        EXPECT_EQ(test.at("stream"), "A/a");
        EXPECT_FALSE(test.contains("confirmed"));
    };
    add_confirmation("");
    ASSERT_TRUE(scores.record());
    check_stream("record");
    add_confirmation("older");
    ASSERT_EQ(scores.put_pair(), saved);
    check_stream("resave");
}

// Prior to v3.2 a cover image could be recorded as the video stream.
TEST(MetricCache, PossibleCoverArtCannotConfirmAnAlternatePath) {
    Streams saved(Strings{});
    const fs::path folder = saved.save("a.mp4", "s.mkv");
    const fs::path other = saved.folder / "b.mp4";
    touch(other, string(3000, 'b'));
    JsonEdits context{folder / "context.json"}, identity{folder / "identity.json"};
    const auto confirmed = json::array({file_identity(other)});
    const auto finds_other = [&](const string& codec, const string& stream) {
        if (context.data.at("distorted_info").at("codec_name") != codec)
            context.publish({{"distorted_info", {{"codec_name", codec}}}});
        if (identity.data.at("distorted").value("stream", "") != stream)
            identity.publish({{"distorted", {{"stream", stream}, {"stream_head", stream},
                                              {"stream_format", stream_fingerprint_format}, {"confirmed", confirmed}}}});
        cache_parts::recorded_changed(folder);
        return recipe_directory(saved.cache, saved.folder / "s.mkv", other, saved.request.recipe) == folder;
    };
    VideoInfo info = video_info_from_dict(context.data.at("distorted_info"));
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
    Streams saved(Strings{});
    const fs::path folder = saved.save("a.mp4", "s.mkv");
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
    const StreamPair scores(Strings{});
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();
    test::edit_json(saved / "context.json", [](json& data) { data["later"] = {1, nullptr}; });
    test::edit_json(saved / "identity.json", [](json& data) {
        data["later"] = {1, nullptr};
        data["source"]["later"] = "kept";
    });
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
    const auto changed = [&](VideoInfo video, auto field, auto value) {
        video.*field = value;
        return fingerprint(video);
    };
    const auto colour = fingerprint(bt709);
    EXPECT_NE(fingerprint(tagged("smpte170m")), colour);
    EXPECT_NE(fingerprint(untagged), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_space, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_primaries, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_transfer, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::chroma_location, "center"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_range, "pc"), colour);
    EXPECT_EQ(changed(bt709, &VideoInfo::color_range, "tv"), colour);

    auto full = untagged;
    full.width = 1920;
    full.height = 1080;
    const auto shape = fingerprint(full);
    EXPECT_NE(changed(full, &VideoInfo::width, 1904), shape);
    EXPECT_NE(changed(full, &VideoInfo::height, 1072), shape);
    EXPECT_NE(changed(full, &VideoInfo::sar, "4:3"), shape);
    EXPECT_EQ(changed(full, &VideoInfo::sar, "0:1"), shape);
}

TEST(MetricCache, BitrateByContentDistinguishesUnknownUnreadAndLegacyFrameTypes) {
    const test::Folder folder;
    const auto cache = folder / "cache";
    SavedBitrate bitrate;
    auto& info = bitrate.info;
    info.path = folder / "a.mkv";
    info.codec_name = "h264";
    info.width = 1920;
    info.height = 1080;
    info.fps = 24;
    info.duration = 0.125;
    constexpr double step = 1.0 / 24;
    bitrate.data = bitrate_data(info.path, {0.0, step, 2 * step}, {step, step, step},
                                {90000, 1200, 3400000000LL}, {true, false, false});
    const auto read = [&](const string& hash) { return saved_bitrate_of_file(cache, hash, folder / "moved.mkv"); };
    using Types = vector<std::uint8_t>;
    for (const auto& [key, types] : vector<std::pair<string, optional<Types>>>{
             {"read", Types{1, 2, 3}}, {"unread", nullopt}, {"unknown", Types{}}}) {
        SCOPED_TRACE(key);
        bitrate.frame_types = types;
        save_bitrate(cache, key, bitrate);
        const auto moved = read(key);
        ASSERT_TRUE(moved);
        EXPECT_EQ(moved->info.path, folder / "moved.mkv");
        EXPECT_EQ(moved->info.codec_name, info.codec_name);
        EXPECT_EQ(moved->data.times, bitrate.data.times);
        EXPECT_EQ(moved->data.sizes, bitrate.data.sizes);
        EXPECT_EQ(moved->data.keyframes, bitrate.data.keyframes);
        EXPECT_EQ(moved->frame_types, types);
    }
    EXPECT_FALSE(read("other"));
    EXPECT_FALSE(read(""));
    // Before #205 the file had neither a complete set of frame types nor a file identity.
    const auto dir = bitrate_store_folder(cache);
    patch_metadata(dir / "unknown.npz", [](json& fields) {
        fields.erase("frame_types_whole");
        fields.erase("identity");
    }, dir / "legacy.npz");
    const auto legacy = read("legacy");
    ASSERT_TRUE(legacy);
    EXPECT_FALSE(legacy->frame_types);
    EXPECT_EQ(legacy->data.sizes, bitrate.data.sizes);

    info.path = folder.write("b.mkv", "b");
    save_bitrate(cache, "b", bitrate);
    copy_keeping_time(info.path, folder / "moved.mkv");
    EXPECT_FALSE(read("legacy"));
    EXPECT_TRUE(read("b"));
    change_time(folder / "moved.mkv", 1h);
    EXPECT_FALSE(read("b"));
    EXPECT_GT(cache_summary(cache).bytes, 0U);
    clear_saved_results(cache);
    EXPECT_FALSE(fs::exists(dir));
    EXPECT_EQ(cache_summary(cache).bytes, 0U);
}

// The Bitrate tab reads the current file. A comparison export needs the file as scored.
TEST(MetricCache, AComparisonsSavedBitrateIsOfItsOwnFile) {
    const Cache scores;
    const auto saved = scores.store();
    const auto& video = scores.distorted;
    const auto hash = save_test_bitrate(scores, saved, video);
    const auto stats = [&](SavedBitrateStats* memo = nullptr) {
        return saved_bitrate_stats(scores.cache, saved, false, memo);
    };
    // After a replacement, saved show still reports the original. The Bitrate tab needs a new reading.
    change_time(video, 1h);
    EXPECT_FALSE(saved_bitrate_of_file(scores.cache, hash, video));
    const auto report = scores.folder / "show.json";
    const auto request = cli::parse_arguments({"saved", "show", saved.filename().string(), "--no-settings",
                                               "--cache-dir", platform::path_text(scores.cache),
                                               "--json", platform::path_text(report), "--quiet"});
    ASSERT_EQ(cli::saved(request.saved, Settings{}), cli::exit_ok);
    const auto videos = test::read_json(report).at("videos");
    ASSERT_EQ(videos.size(), 1U);
    EXPECT_EQ(videos.at(0).at("bitrate").at("bytes"), 1000);
    EXPECT_EQ(stats().value().bytes, 1000);
    SavedBitrateStats known, fresh;
    EXPECT_EQ(stats(&known).value().bytes, 1000);
    ASSERT_EQ(known.size(), 1U);
    save_test_bitrate(scores, saved, video, 2000);
    EXPECT_FALSE(stats());
    EXPECT_EQ(stats(&known).value().bytes, 1000);  // already memoized for the original identity
    EXPECT_FALSE(stats(&fresh));
    EXPECT_TRUE(fresh.empty());  // a failed lookup must remain retryable

    // Same sampled hash, different file confirmation. Reuse must now find the new reading.
    test::edit_json(saved / "identity.json", [&video](json& identity) {
        identity["distorted"]["confirmed"] = json::array({file_identity(video)});
    });
    EXPECT_TRUE(saved_file_at(saved, false, video));
    EXPECT_EQ(stats().value().bytes, 2000);
    EXPECT_EQ(stats(&known).value().bytes, 2000);
    EXPECT_EQ(stats(&fresh).value().bytes, 2000);
    EXPECT_EQ(known.size(), 2U);
    fs::remove(saved / "identity.json");
    EXPECT_FALSE(stats(&known));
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

// Reinterpret the metadata as an older app would have written it, without changing its scores.
TEST(MetricCache, DecoderChangesInvalidateOnlyIncompatibleLegacyScores) {
    Cache scores({"vmaf", "cvvdp"});
    auto& video = scores.result.distorted_info;
    video.codec_name = "h264";
    video.profile = "High";
    const string lossless = "High 4:4:4 Predictive";
    const auto saved = scores.store();
    JsonEdits context{saved / "context.json"};
    const auto edit = [&](const char* field, const json& value) {
        context.publish({{"distorted_info", {{field, value}}}});
    };
    auto& current = scores.request.recipe.distorted_profile;
    EXPECT_EQ(metric_count(scores.lookup()), 2U);
    edit("profile", lossless);
    EXPECT_FALSE(scores.lookup());
    current = "High 10";
    EXPECT_FALSE(scores.lookup()) << "a known saved profile takes precedence";
    edit("profile", nullptr);
    EXPECT_EQ(metric_count(scores.lookup()), 2U);
    current = lossless;
    EXPECT_FALSE(scores.lookup());
    current.clear();
    EXPECT_FALSE(scores.lookup());
    for (const string codec : {"hevc", "mpeg2video", "mpeg4"}) {
        edit("codec_name", codec);
        EXPECT_EQ(metric_count(scores.lookup()), codec == "hevc" ? 2U : 0U) << codec;
    }

    // New scores need both decoding fixes. Only the file missing a mark becomes outdated.
    scores.result.source_info.codec_name = "h264";
    scores.result.source_info.profile = lossless;
    video.codec_name = "mpeg2video";
    video.profile.clear();
    ASSERT_EQ(scores.store(), saved);
    EXPECT_EQ(metric_count(scores.lookup()), 2U);
    const auto vmaf = metric_path(saved, scores.spec("vmaf"));
    EXPECT_FALSE(read_saved_score(vmaf).value().outdated);
    patch_metadata(vmaf, [](json& fields) { fields.erase("exact_lossless_h264"); });
    EXPECT_TRUE(read_saved_score(vmaf).value().outdated);
    EXPECT_EQ(scores.found().keys(), Strings{"cvvdp"});
}

TEST(MetricCache, BlackBarRuleChangesKeepScoresUntilTheActualCropChanges) {
    Cache scores({"vmaf", "cvvdp"});
    scores.request.recipe.crop_mode = CropMode::automatic;
    const auto [width, height] = scores.result.source_info.frame_size();
    scores.result.source_crop = CropBox{width, height - 40, 0, 20};
    scores.result.source = scores.source;
    scores.result.distorted = scores.distorted;
    JsonEdits context{scores.store() / "context.json"};
    for (const int rule : {1, 2}) {
        SCOPED_TRACE(rule);
        context.publish({{"black_bars_rule", rule == 1 ? json(nullptr) : json(rule)}});
        EXPECT_EQ(metric_count(scores.lookup()), 2U);
        EXPECT_EQ(scores.displays(scores.request.recipe).value().size(), 1U);
    }
    scores.write({scores.spec("vmaf")});
    EXPECT_EQ(metric_count(scores.lookup()), 2U);
    scores.result.source_crop.reset();
    scores.write({scores.spec("vmaf")});
    const auto found = scores.found();
    EXPECT_EQ(found.keys(), Strings{"vmaf"});
}

// Outside Windows only marked AV1 grain scores are reusable.
class Av1GrainMark : public ::testing::Test, protected Cache {
protected:
    Av1GrainMark() : Cache({"vmaf", "cvvdp"}) {
        result.source = folder.write("s.mp4", "s.mp4");
        result.distorted = folder.write("t.mp4", "t.mp4");
    }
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
    fs::path store(const ComparisonResult& scored) const {
        return store_result(cache, source, distorted, request.recipe, scored, "t.mp4", request.metrics);
    }
    static constexpr unsigned av1 = film_grain_av1;
#ifdef _WIN32
    static constexpr std::size_t unmarked_count = 2;
#else
    static constexpr std::size_t unmarked_count = 0;
#endif

    void expect_saved(const fs::path& directory, const ComparisonResult& expected, bool marked,
                      std::size_t reusable_count) const {
        const auto files = npz_files(directory);
        ASSERT_EQ(files.size(), 2U);
        MetricResultSet read;
        for (const auto& file : files) {
            const auto saved = read_saved_score(file);
            ASSERT_TRUE(saved) << file;
            read.add(saved->metric);
            EXPECT_EQ(metadata(file).contains("av1_grain_dav1d"), marked);
        }
        // Browsing reads the bytes even if a new run must reject an unmarked result.
        EXPECT_EQ(frame_of(read, "vmaf").values, frame_of(expected.metric_results, "vmaf").values);
        EXPECT_EQ(sequence_of(read).score, sequence_of(expected.metric_results).score);
        EXPECT_EQ(frame_of(read, "vmaf").av1_grain_dav1d, optional(marked));
        EXPECT_EQ(sequence_of(read).av1_grain_dav1d, optional(marked));
        const auto loaded = lookup();
        ASSERT_EQ(metric_count(loaded), reusable_count);
        if (!reusable_count) return;
        const auto& metrics = loaded->first.metric_results;
        EXPECT_EQ(frame_of(metrics, "vmaf").av1_grain_dav1d, optional(marked));
        EXPECT_EQ(sequence_of(metrics).av1_grain_dav1d, optional(marked));
    }
    void save_and_check(const string& name, const ComparisonResult& scored, bool marked, std::size_t count) {
        SCOPED_TRACE(name);
        cache = folder / name;
        expect_saved(store(scored), scored, marked, count);
    }
};

TEST_F(Av1GrainMark, FreshScoresReflectGrainInThePair) {
    save_and_check("synthesized", marked_result("av1", av1, false, nullopt), true, 2);
    save_and_check("excluded", marked_result("av1", av1, true, nullopt), false, 2);
    save_and_check("scan failed", marked_result("av1", nullopt, false, nullopt), true, 2);

    const auto unrelated = [&](const string& codec, optional<unsigned> grain) {
        SCOPED_TRACE(codec);
        auto input = result.distorted_info;
        input.codec_name = codec;
        input.film_grain = grain;
        cache_parts::DecodingMarks marks;
        cache_parts::add_grain_marks(marks, result.source_info, input);
        EXPECT_FALSE(marks.av1_grain || marks.av1_grain_unknown);
        cache_parts::add_grain_marks(marks, input, result.source_info);
        EXPECT_FALSE(marks.av1_grain || marks.av1_grain_unknown);
    };
    unrelated("av1", 0u);
    unrelated("hevc", nullopt);
    unrelated("av2", unsigned(film_grain_av2));
}

TEST_F(Av1GrainMark, ImportedScoresKeepTheirMark) {
    save_and_check("imported unmarked", marked_result("av1", av1, false, false), false, unmarked_count);
    save_and_check("imported marked", marked_result("av1", nullopt, false, true), true, 2);
}

TEST_F(Av1GrainMark, UnmarkedImportsReplaceOnlyObsoleteFiles) {
    const auto original = marked_result("av1", av1, false, nullopt);
    const auto saved = store(original);
    auto imported = marked_result("av1", av1, false, false);
    auto vmaf = frame_of(imported.metric_results, "vmaf");
    auto cvvdp = sequence_of(imported.metric_results);
    vmaf.values.at(0) += 1.0f;
    cvvdp.score += 1.0;
    imported.metric_results = only_metric(vmaf);
    imported.metric_results.add(cvvdp);

    ASSERT_EQ(store(imported), saved);
    expect_saved(saved, original, true, 2);
    for (const auto& file : npz_files(saved)) {
        patch_metadata(file, [](json& fields) { fields["format_version"] = -1; });
    }
    ASSERT_EQ(store(imported), saved);
    expect_saved(saved, imported, false, unmarked_count);
}

TEST_F(Av1GrainMark, LegacyContextAndRunReuseRespectPlatformGrainRules) {
    const auto directory = store(marked_result("hevc", nullopt, false, nullopt));
    JsonEdits context{directory / "context.json"};
    const auto check = [&](const json& patch, std::size_t expected) {
        context.publish({{"distorted_info", patch}});
        EXPECT_EQ(metric_count(lookup()), expected);
    };
    check({{"codec_name", "av1"}}, unmarked_count);
    check({{"film_grain", "av1"}}, unmarked_count);
    check({{"codec_name", nullptr}}, 0);

    const auto kept = [&](const ComparisonResult& scored) {
        return reusable_keys(scored, request.metrics, request.metric_backends,
                             [](const string&) { return true; }, {}).size();
    };
    const auto keepable = kept(marked_result("hevc", nullopt, false, false));
    ASSERT_GT(keepable, 0U);
    const auto unmarked = unmarked_count ? keepable : 0U;
    EXPECT_EQ(kept(marked_result("av1", av1, false, false)), unmarked);
    EXPECT_EQ(kept(marked_result("av1", nullopt, false, false)), unmarked);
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

// Reuse a pre-fix colour conversion only when today's conversion would read the same pixels.
TEST(MetricCache, ColourFixesInvalidateOnlyAffectedPairsAndImplementations) {
    const auto request_for = [](auto device) {
        VmafOptions options;
        options.devices.set_all(device);
        return analysis_request(options, {"ssimulacra2", "cvvdp"}, {}, {}, {}, {});
    };
    const auto stock = request_for(MetricDevice::vship);
    const auto fast = request_for(device_of_build(VshipBuild::fast));
    const auto& spec = required(stock.metric("ssimulacra2"), "ssimulacra2");
    const auto& fast_spec = required(fast.metric("ssimulacra2"), "ssimulacra2");
    for (auto build : {VshipBuild::cuda, VshipBuild::hip}) {
        const auto request = request_for(device_of_build(build));
        for (const auto& key : {"ssimulacra2", "cvvdp"}) {
            const auto id = required(stock.metric(key), key).implementation_compatibility_id;
            EXPECT_EQ(required(request.metric(key), key).implementation_compatibility_id, id);
            EXPECT_NE(required(fast.metric(key), key).implementation_compatibility_id, id);
        }
    }

    const ColourTags hd{"yuv420p", "", "", "", "", 720};
    const ColourTags sd{"yuv420p", "", "", "", "", 540};
    const ColourTags tagged_hd{"yuv420p", "", "", "bt709", "", 720};
    const ColourTags tagged_sd{"yuv420p", "", "", "bt470bg", "", 540};
    const ColourTags unknown_siting{"yuv420p", "bt709", "", "bt709", "", 1080};
    const ColourTags limited{"yuv420p", "bt709", "", "bt709", "tv", 720};
    const vector<ColourTags> guessed_apart{hd, sd}, one_tagged{tagged_hd, sd}, tagged{tagged_hd, tagged_sd};
    const vector<ColourTags> guessed_alike{{"yuv420p", "", "", "", "", 1080}, hd};
    const vector<ColourTags> full_gray{limited, {"gray", "bt709", "", "bt709", "pc", 720}};
    const MetricProvenance gpu{"Vship/ssimulacra2", "Vship 5.1.2", "gpu", "ssimulacra2-vship-gpu-v1",
                               {{"coverage_step", "1"}, {"color_tags", json(score_identity::vship_colour_tags).dump()}}};
    // Each row names the first compatible colour mapping. The original tag had no /1 suffix.
    const auto reusable_since = [&](const char* name, const vector<ColourTags>& pair, int first) {
        SCOPED_TRACE(name);
        auto saved = gpu;
        for (int version : {1, 2, 3, 4}) {
            const string tag = version == 1 ? "ffvship-5.1.1" : "ffvship-5.1.1/" + std::to_string(version);
            saved.parameters["color_tags"] = json(tag).dump();
            EXPECT_EQ(answers(spec, saved, pair, false), version >= first) << tag;
        }
    };
    reusable_since("both matrices tagged", tagged, 1);
    reusable_since("same matrix guessed", guessed_alike, 1);
    reusable_since("different matrices guessed", guessed_apart, 3);
    reusable_since("one matrix tagged", one_tagged, 3);
    reusable_since("left chroma", {{"yuv420p", "bt709", "left", "bt709", "", 1080}, unknown_siting}, 1);
    reusable_since("centred chroma", {{"yuv420p", "bt709", "center", "bt709", "", 1080}, unknown_siting}, 2);
    reusable_since("limited grey", {limited, {"gray", "bt709", "", "bt709", "tv", 720}}, 1);
    reusable_since("full-range grey", full_gray, 4);
    const ColourTags untagged_transfer{"yuv420p10le", "", "", "bt2020nc", "tv", 2160};
    auto hlg_only = untagged_transfer;
    hlg_only.color_transfer = "arib-std-b67";
    reusable_since("only one transfer tagged", {hlg_only, untagged_transfer}, 4);

    for (const string key : {"ssimulacra2", "cvvdp"}) {
        SCOPED_TRACE(key);
        MetricProvenance made = gpu;
        made.implementation = "Vship/" + key;
        if (key == "cvvdp") made.parameters.clear();
        const auto& standard = required(stock.metric(key), key);
        const auto& optimized = required(fast.metric(key), key);
        made.implementation_compatibility_id = score_identity::vship51_gpu(key);
        EXPECT_TRUE(answers(standard, made, tagged, false));
        EXPECT_FALSE(answers(optimized, made, tagged, false));
        made.implementation_version = "Vship-fast 5.1.2";
        made.implementation_compatibility_id = score_identity::vship_gpu(key);
        EXPECT_FALSE(answers(standard, made, tagged, false));
        EXPECT_TRUE(answers(optimized, made, key == "cvvdp" ? tagged : full_gray, false));
    }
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

TEST(MetricCache, LegacyScoresAnswerRunAndWindowRequests) {
    const auto& saved = legacy_fixture().at("saved");
    const LegacyPair pair;
    // Both read-only request sets use the same comparison.
    pair.copy_python_scores(test::request_from(saved.at("loads").at(0)).recipe);
    for (const auto& item : saved.at("loads")) {
        SCOPED_TRACE("run: " + item.at("name").get<string>());
        const auto request = test::request_from(item);
        expect_loaded(load_result(pair.cache, pair.source, pair.distorted, request.recipe, request.metrics,
                                  request.metric_backends), item.at("loaded"), saved.at("label"));
    }
    const auto check_window = [&](const json& item) {
        SCOPED_TRACE("window: " + item.at("name").get<string>());
        const auto request = test::request_from(item);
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
        const auto others = lookup_with_displays(pair.cache, pair.source, pair.distorted, request, shown, {}, nullptr,
                                                [&](CachedComparison&& result) { loaded = std::move(result); });
        expect_loaded(loaded, item.at("loaded"), saved.at("label"));
        const json& expected = item.at("other_cvvdp");
        ASSERT_EQ(others.has_value(), !expected.is_null());
        if (others) {
            EXPECT_EQ(json(cvvdp.parameters()), expected.at("parameters"));
            const auto& scores = expected.at("scores");
            ASSERT_EQ(others->size(), scores.size());
            for (std::size_t i = 0; i < others->size(); ++i) {
                const auto& [display, score] = (*others)[i];
                EXPECT_EQ(json(display.parameters()), scores[i].at("parameters"));
                EXPECT_EQ(score, test::reference_number(scores[i].at("score")));
            }
        }
    };
    for (const auto& item : saved.at("window_loads")) check_window(item);
}

TEST(MetricCache, ClearsAsThePythonApp) {
    for (const auto& item : legacy_fixture().at("saved").at("clears")) {
        SCOPED_TRACE(item.at("name").get<string>());
        const LegacyPair pair;
        const auto request = test::request_from(item);
        const auto directory = pair.copy_python_scores(request.recipe);
        EXPECT_EQ(clear_metrics(pair.cache, pair.source, pair.distorted, request.recipe, request.metrics),
                  item.at("removed").get<int>());
        Strings left;
        std::error_code error;
        for (fs::directory_iterator entry(directory, error);
             !error && entry != fs::directory_iterator(); entry.increment(error)) {
            left.push_back(platform::path_text(entry->path().filename()));
        }
        std::sort(left.begin(), left.end());
        EXPECT_EQ(json(left), item.at("left"));
    }
}

TEST(MetricCache, ReplacingAnEqualSizeCustomModelAtTheSameTimestampMisses) {
    Cache pair;
    const auto file = pair.folder / "model.json";
    touch(file, R"({"weight":1})");
    const auto stamp = fs::last_write_time(file);
    VmafOptions options;
    options.model_choice = string(custom_model_choice);
    options.custom_model_path = platform::path_text(file);
    const auto request = [&] { return analysis_request(options, {"vmaf"}, {}, {}, {}, {}); };
    pair.request = request();
    pair.result.metric_results = only_metric(pair.frame("vmaf"));
    pair.result.model_choice = options.model_choice;
    // Saving the old stamped-path identity exercises the equivalent-model lookup too.
    pair.request.metrics.front().parameters.erase("custom_model_sha256");
    pair.store();
    pair.request = request();
    EXPECT_FALSE(pair.lookup());
    pair.store();
    pair.request = request();
    ASSERT_TRUE(pair.lookup());
    touch(file, R"({"weight":2})");
    fs::last_write_time(file, stamp);
    pair.request = request();
    EXPECT_FALSE(pair.lookup());
    touch(file, R"({"weight":1})");
    fs::last_write_time(file, stamp);
    pair.request = request();
    EXPECT_TRUE(pair.lookup());
}

// Each VMAF score retains its model even after a different save rewrites context.json.
TEST(MetricCache, VmafLookupAndRunReuseRequireTheSavedModel) {
    Cache pair;
    const auto vmaf = pair.frame("vmaf");
    const auto cvvdp = sequence_of(pair.result.metric_results);
    const string standard = "version=vmaf_v0.6.1", four_k = "version=vmaf_4k_v0.6.1";
    const auto request = [](const string& model, const string& key = "vmaf") {
        VmafOptions options;
        options.model_choice = model;
        return analysis_request(options, {key}, {}, {}, {}, {});
    };
    const std::map<string, AnalysisRequest> requests{{standard, request(standard)}, {four_k, request(four_k)}};
    const auto save = [&](const string& model, float first) {
        pair.request = requests.at(model);
        auto score = vmaf;
        score.values.at(0) = first;
        score.provenance.parameters["model"] = json(model).dump();
        pair.result.model = model;
        pair.result.model_choice = model;
        pair.result.metric_results = only_metric(score);
        pair.store();
    };
    const auto check = [&](const string& model, float first) {
        SCOPED_TRACE(model);
        pair.request = requests.at(model);
        const auto found = pair.lookup();
        ASSERT_TRUE(found);
        EXPECT_EQ(found->first.model, model);
        EXPECT_EQ(found->first.model_choice, model);
        EXPECT_EQ(frame_of(found->first.metric_results, "vmaf").values.at(0), first);
    };
    save(four_k, 84);
    pair.request = request(four_k, "cvvdp");
    pair.result.metric_results = MetricResultSet();
    pair.result.metric_results.add(cvvdp);
    pair.result.model.clear();
    pair.result.model_choice.reset();
    pair.store();
    check(four_k, 84);
    save(standard, 92);
    check(four_k, 84);
    check(standard, 92);

    for (const auto& [asked, wanted] : requests) {
        const auto& spec = wanted.metrics.at(0);
        MetricProvenance made;
        made.compute_backend = "gpu";
        made.implementation_compatibility_id = spec.implementation_compatibility_id;
        for (const auto& [saved, stored] : requests) {
            SCOPED_TRACE("asked " + asked + ", saved " + saved);
            const auto file = metric_path("comparison", stored.metrics.at(0));
            EXPECT_EQ(run_takes("comparison", spec, file, made, nullopt, [](const string&) { return true; }, {}, false),
                      asked == saved);
        }
    }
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

TEST(MetricCache, OlderGpuRgb48HdrScoresNeedTheNewConversion) {
    for (const auto* key : {"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}) {
        SCOPED_TRACE(key);
        const auto spec = metric_spec(VmafOptions{}, metric_definition(key), {});
        MetricProvenance saved{key, "structural-v1", "gpu", spec.implementation_compatibility_id,
                               {{"intermediate", json("rgb48le").dump()}}};
        EXPECT_FALSE(answers(spec, saved, {}, false));
        saved.compute_backend = "cpu";
        EXPECT_TRUE(answers(spec, saved, {}, false));
        saved.compute_backend = "gpu";
        saved.parameters["intermediate"] = json("YUV420").dump();
        EXPECT_TRUE(answers(spec, saved, {}, false));
        saved.parameters["intermediate"] = json("rgb48le").dump();
        saved.implementation_version = "structural-v2";
        EXPECT_TRUE(answers(spec, saved, {}, false));
    }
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

// The Videos rule overrides device and engine preferences, then falls back to the newest readable score.
TEST(MetricCache, SavedScoreRulesPutTheChosenFileFirst) {
    constexpr std::chrono::system_clock::time_point now{72h};
    SavedComparison saved;
    std::map<fs::path, SavedScore> scores;
    const auto add = [&](const char* file, std::chrono::hours age, const char* device, const char* engine,
                         const char* build, bool outdated = false) {
        saved.scores.push_back({file, "vmaf", now - age});
        FrameMetricResult metric;
        metric.provenance = {engine, {}, device, {}, {}, build};
        scores.emplace(file, SavedScore{metric, outdated});
    };
    // Deliberately out of order. The newest file is unreadable and the newer GPU score is outdated.
    add("outdated", 2h, "gpu", "libvmaf/vulkan", "2.11", true);
    saved.scores.push_back({"only", "psnr", now});
    add("gpu", 48h, "gpu", "libvmaf/vulkan", "2.10 (aaaaaaaaaaaa)");
    add("cpu", 24h, "cpu", "libvmaf", "2.9 (cccccccccccc)");
    saved.scores.push_back({"unreadable", "vmaf", now});
    add("ffmpeg", 1h, "cpu", "ffmpeg/libvmaf", "2.6 (bbbbbbbbbbbb)");

    const auto read = [&](const fs::path& file) -> const SavedScore* {
        EXPECT_NE(file, "only");
        const auto it = scores.find(file);
        return it == scores.end() ? nullptr : &it->second;
    };
    const auto pick = [&](const char* rule, const char* device, const char* engine,
                          std::function<bool(const SavedScoreChoice&)> videos = {}) {
        return saved_score_by_rule(saved, "vmaf", {rule, device_rule_named(device), engine}, read, videos);
    };
    EXPECT_EQ(pick("newest", "any", "any"), "ffmpeg");
    EXPECT_EQ(pick("newest", "gpu", "any"), "gpu");
    EXPECT_EQ(pick("newest", "any", "app"), "cpu");
    EXPECT_EQ(pick("newest_app", "any", "any"), "gpu");  // 2.10 beats 2.9
    EXPECT_EQ(pick("newest_app", "cpu", "any"), "cpu");
    const auto cpu = [](const SavedScoreChoice& c) { return c.provenance.value().compute_backend == "cpu"; };
    EXPECT_EQ(pick("videos", "gpu", "any", cpu), "ffmpeg");
    EXPECT_EQ(pick("videos", "any", "any", [](const auto&) { return false; }), "ffmpeg");
    EXPECT_EQ(saved_score_by_rule(saved, "vmaf", {}, read), "ffmpeg");
    const auto no_read = [](const fs::path& file) -> const SavedScore* {
        ADD_FAILURE() << "No competing scores, unexpectedly read " << file;
        return nullptr;
    };
    EXPECT_EQ(saved_score_by_rule(saved, "psnr", {}, no_read), "only");
    EXPECT_EQ(saved_score_by_rule(saved, "ssim", {}, no_read), nullopt);
    EXPECT_EQ(pick_saved_score({{"x", now, nullopt}}, {}), nullopt);

    const auto order = [&](const std::map<string, fs::path>& choice) {
        Paths paths;
        for (const auto* file : score_files_in_load_order(saved, "vmaf", choice)) paths.push_back(file->file);
        return paths;
    };
    const Paths original{"outdated", "gpu", "cpu", "unreadable", "ffmpeg"};
    EXPECT_EQ(order({}), original);
    EXPECT_EQ(order({{"vmaf", "missing"}, {"psnr", "ffmpeg"}}), original);
    // Videos prefers a specific CPU score here, even over the newer CPU score and the requested GPU.
    const auto chosen = pick("videos", "gpu", "ffmpeg", [](const auto& c) { return c.file == "cpu"; });
    ASSERT_EQ(chosen, "cpu");
    EXPECT_EQ(order({{"vmaf", *chosen}}), (Paths{"cpu", "outdated", "gpu", "unreadable", "ffmpeg"}));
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
    auto relative_plan(const vector<SavedComparison>& rows) const {
        struct RestoreDirectory {
            fs::path previous = fs::current_path();
            ~RestoreDirectory() {
                std::error_code error;
                fs::current_path(previous, error);
                EXPECT_FALSE(error) << error.message();
            }
        } restore;
        fs::current_path(folder.path());
        return plan_relocation(rows, "old", "new");
    }
};

// Relative paths must be fixed at preview, even if the working directory changes before applying.
TEST(MetricCache, RelocationChecksEachPairBeforeAndAfterPreview) {
    Move move({"vmaf", "cvvdp"});
    const auto good = move.save("old/valid.mp4", "old/r.mp4");
    // Only the verified pair needs score archives. The others exercise file identity checks.
    const auto both = std::exchange(move.request.metrics, Specs{});
    const auto bad = move.save("old/wrong.mp4", "old/r.mp4");
    const auto changed = move.save("old/changed.mp4", "old/r.mp4");
    move.request.metrics = both;
    move.copy("valid.mp4");
    move.copy("changed.mp4");
    fs::rename(move.from / "r.mp4", move.to / "r.mp4");
    touch(move.to / "wrong.mp4", "another encode");
    const auto rows = move.list();
    const auto plan = move.relative_plan(rows);
    ASSERT_EQ(rows.size(), 3U);
    ASSERT_EQ(plan.size(), rows.size());
    const auto context = test::read_json(changed / "context.json");
    const auto identity = identity_of(changed);
    touch(move.to / "changed.mp4", "changed after preview");
    const auto done = relocate_saved(plan);
    ASSERT_EQ(done.size(), plan.size());
    const std::map<fs::path, RelocationResult> expected{{good, RelocationResult::rewritten},
                                                       {bad, RelocationResult::not_verified},
                                                       {changed, RelocationResult::changed_since}};
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        SCOPED_TRACE(item.label);
        EXPECT_TRUE(item.test.to.is_absolute());
        EXPECT_EQ(item.reference.check, RelocationCheck::same_file);
        EXPECT_EQ(item.test.check, item.folder == bad ? RelocationCheck::different_file : RelocationCheck::same_file);
        EXPECT_EQ(item.verified(), item.folder != bad);
        EXPECT_EQ(done[i], expected.at(item.folder));
    }
    EXPECT_EQ(test::read_json(changed / "context.json"), context);
    EXPECT_EQ(identity_of(changed), identity);
    const auto after = move.list();
    ASSERT_EQ(after.size(), rows.size());
    for (const auto& row : after) {
        const auto was = std::ranges::find(rows, row.folder, &SavedComparison::folder);
        ASSERT_NE(was, rows.end());
        EXPECT_EQ(row.label, was->label);
        using std::chrono::microseconds;
        EXPECT_EQ(std::chrono::floor<microseconds>(row.saved), std::chrono::floor<microseconds>(was->saved));
        const auto& parent = row.folder == good ? move.to : move.from;
        EXPECT_EQ(identity_path(row.source), identity_path(parent / "r.mp4"));
        EXPECT_EQ(identity_path(row.distorted), identity_path(parent / was->distorted.filename()));
        EXPECT_EQ(row.reference_found, row.folder == good);
    }
    const auto loaded = move.load("new/valid.mp4", "new/r.mp4");
    ASSERT_TRUE(loaded);
    EXPECT_EQ(frame_of(loaded->first.metric_results, "vmaf").values, move.frame("vmaf").values);
    EXPECT_EQ(sequence_of(loaded->first.metric_results).score, sequence_of(move.result.metric_results).score);
}

TEST(MetricCache, RelocationRequiresAnUnchangedFileOrMatchingStream) {
    Move move;
    const auto time = fine_time(move.folder.write("old/a.mp4", "the test video"));
    move.save("old/a.mp4", "old/r.mp4");
    const auto rows = move.list();
    const auto preview = [&] { return plan_relocation(rows, move.from, move.to); };
    const auto absent = preview();
    ASSERT_EQ(absent.size(), 1U);
    EXPECT_EQ(absent.front().test.check, RelocationCheck::not_found);
    CancelToken stop;
    EXPECT_TRUE(plan_relocation(rows, move.from, move.to, [&](int, int) { stop.cancel(); }, stop).empty());
    EXPECT_TRUE(stop.cancelled());
    EXPECT_TRUE(plan_relocation(rows, move.from, move.to, {}, stop).empty());
    move.copy("r.mp4");
    move.copy("a.mp4");
    const auto check = [&](fs::file_time_type stamp, RelocationCheck expected) {
        SCOPED_TRACE(testing::PrintToString(expected));
        fs::last_write_time(move.to / "a.mp4", stamp);
        const auto plan = preview();
        ASSERT_EQ(plan.size(), 1U);
        EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
        EXPECT_EQ(plan.front().test.check, expected);
        EXPECT_EQ(plan.front().verified(), expected == RelocationCheck::same_file);
        if (expected == RelocationCheck::written_since) {
            EXPECT_EQ(relocate_saved(plan), vector<RelocationResult>{RelocationResult::not_verified});
        }
    };
    check(on_fat(time), RelocationCheck::same_file);
    check(time + 1h, RelocationCheck::written_since);

    bool edited = false;
    const test::FingerprintersOff reset;
    set_stream_fingerprinter([&](const fs::path& file, int packets, const CancelToken& cancel) -> optional<string> {
        if (edited && file.filename() == "a.mp4" && !packets) return "changed outside samples";
        return read_fixture_stream(file, packets, cancel);
    });
    ASSERT_TRUE(record_streams(move.cache, move.from / "a.mp4"));
    edited = true;
    check(time + 1h, RelocationCheck::different_file);
    edited = false;
    check(time + 2h, RelocationCheck::same_file);
}

TEST(MetricCache, SyntheticRelocationFollowsReferenceAndRefusesAnIndependentMove) {
    Move move;
    ResampleTarget target{1280, "720p"};
    target.scaler = "lanczos";
    move.request.recipe.resample_test = target;
    auto& result = move.result;
    result.source = move.folder.write("old/r.mp4", "the reference");
    result.distorted = synthetic_resample_distorted_path(result.source, target);
    result.distorted_info.path = result.source;
    result.resample_target = target;
    result.scale_algorithm = target.scaler;
    const auto saved = store_result(move.cache, result.source, result.source, move.request.recipe, result,
                                    "r [720p]", move.request.metrics);
    move.copy("r.mp4");
    fs::remove_all(move.from);
    const auto path = move.to / "r.mp4";
    const auto synthetic = synthetic_resample_distorted_path(path, target);
    const auto plan = move.plan();
    ASSERT_EQ(plan.size(), 1U);
    EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
    EXPECT_TRUE(plan.front().test.moves);
    EXPECT_EQ(plan.front().test.check, RelocationCheck::follows_reference);
    EXPECT_EQ(plan.front().test.to, synthetic);
    ASSERT_TRUE(plan.front().verified());

    const auto context = test::read_json(saved / "context.json");
    const auto identity = identity_of(saved);
    {
        cache_parts::FolderEdit edit(saved);
        EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, saved, nullopt, synthetic), std::runtime_error);
    }
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
    EXPECT_EQ(identity_of(saved), identity);

    EXPECT_EQ(relocate_saved(plan), vector<RelocationResult>{RelocationResult::rewritten});
    const auto after = move.single();
    EXPECT_EQ(after.source, path);
    EXPECT_EQ(after.distorted, synthetic);
    EXPECT_TRUE(after.reference_found);
    const auto moved = identity_of(after.folder);
    EXPECT_EQ(moved["distorted"]["path"], file_identity(path));
    EXPECT_EQ(moved["distorted"]["path"], moved["source"]["path"]);
    const auto info = test::read_json(after.folder / "context.json").at("distorted_info");
    EXPECT_EQ(platform::path_from_text(info.at("path").get<string>()), path);
    EXPECT_TRUE(move.load("new/r.mp4", "new/r.mp4"));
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

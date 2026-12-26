// The saved scores, held to reference/metric_cache.json and to the comparison folder reference/metric_cache, which a
// version before v2.1 saved: the names requests and recipes are filed under, the files a stored result writes, which
// scores answer a request, what requests load from that folder's files, and the VMAF model a loaded result has.
#include "../device_groups.h"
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
#include "vml/film_grain_detect.h"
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

// The fixture's "gpu" or "cpu", or nothing (null).
std::optional<Device> device_or_none(const nlohmann::json& data) {
    if (data.is_null()) {
        return std::nullopt;
    }
    return data.get<Device>();
}

void touch(const std::filesystem::path& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; }

// A file copied as Explorer and Finder copy it, its time kept, as a move
// keeps it (copy_file keeps it on Windows, not on macOS): the saved scores
// take a file found by its sampled hash only with the size and time saved.
void copy_keeping_time(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::filesystem::copy_file(from, to);
    std::filesystem::last_write_time(to, std::filesystem::last_write_time(from));
}

// The bitrate saved for the file at `path` now, as the Bitrate tab asks for it.
std::optional<SavedBitrate> saved_bitrate_of_file(const std::filesystem::path& base, const std::string& hash,
                                                  const std::filesystem::path& path) {
    return load_saved_bitrate(base, hash, path, {file_identity(path)});
}

// Gives `file` a time to the 100 ns, as an NTFS or APFS write stamps it (not
// a whole hundredth of a second), and returns it.
std::filesystem::file_time_type fine_time(const std::filesystem::path& file) {
    using Duration = std::filesystem::file_time_type::duration;
    const auto whole = std::chrono::time_point_cast<Duration>(
        std::chrono::floor<std::chrono::seconds>(std::filesystem::last_write_time(file)));
    const std::filesystem::file_time_type time =
        whole + std::chrono::duration_cast<Duration>(std::chrono::nanoseconds(123'456'700));
    std::filesystem::last_write_time(file, time);
    return time;
}

// `time` as a FAT disk keeps it: up to the next whole 2 s.
std::filesystem::file_time_type on_fat(std::filesystem::file_time_type time) {
    using Duration = std::filesystem::file_time_type::duration;
    return std::chrono::time_point_cast<Duration>(std::chrono::floor<std::chrono::seconds>(time)) +
           std::chrono::seconds(2);
}

// The comparison folder reference/metric_cache, laid where this app files the comparison of `folder`'s s.mp4 and t.mp4
// under `base`.
void lay_saved_scores(const test::Folder& folder, const std::filesystem::path& base,
                      const ComparisonRecipe& recipe) {
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const std::filesystem::path directory = recipe_directory(base, folder / "s.mp4", folder / "t.mp4", recipe);
    std::filesystem::create_directories(directory);
    const std::filesystem::path from = std::filesystem::path(VML_REFERENCE_DIR) / "metric_cache";
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(from)) {
        std::filesystem::copy_file(entry.path(), directory / entry.path().filename());
    }
}

// A loaded result holds the scores `expected` lists (as metric_cache.json lists them), with their frames and
// provenance, and the label saved; and, where asked, a YUV metric's Y as the plain metric's score it is filed as
// (saved_as), which the folder's files hold apart.
void expect_loaded(const std::optional<std::pair<ComparisonResult, std::string>>& loaded,
                   const nlohmann::json& expected, const std::string& label) {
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
    for (const nlohmann::json& metric : expected) {
        const std::string key = metric.at("key");
        SCOPED_TRACE(key);
        const MetricProvenance wanted = test::provenance_from(metric.at("provenance"));
        const MetricProvenance* provenance = nullptr;
        if (metric.at("kind") == "sequence") {
            const SequenceMetricResult* sequence = results.sequence(key);
            ASSERT_NE(sequence, nullptr);
            EXPECT_EQ(sequence->score, *test::reference_number(metric.at("score")));
            EXPECT_EQ(sequence->values, metric.contains("values") ? test::floats_from(metric.at("values")) : std::vector<float>{});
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

// Every request's identity and hash, and the recipe's, stay the same to the byte: a saved score is found by them.
TEST(MetricCache, FilesRequestsAndRecipesAsThePythonApp) {
    const nlohmann::json reference = test::load_reference("metric_cache.json");
    for (const nlohmann::json& item : reference.at("requests")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const AnalysisRequest request = test::request_from(item);
        const nlohmann::json identity = request.recipe.identity();
        EXPECT_EQ(python_json_compact(identity), item.at("recipe").get<std::string>());
        Sha256 hash;
        const std::string named = python_json_compact({{"source", "S"}, {"distorted", "D"}, {"recipe", identity}});
        hash.update(named.data(), named.size());
        EXPECT_EQ(hash.hexdigest(), item.at("recipe_hash").get<std::string>());
        EXPECT_EQ(nlohmann::json(request.metric_backends), item.at("perceptual_backends"));
        ASSERT_EQ(request.metrics.size(), item.at("specs").size());
        for (std::size_t i = 0; i < request.metrics.size(); ++i) {
            EXPECT_EQ(python_json_compact(request.metrics[i].identity()), item.at("specs")[i].at("identity").get<std::string>());
            EXPECT_EQ(metric_identity_hash(request.metrics[i]), item.at("specs")[i].at("hash").get<std::string>());
        }
    }
}

// What each choice and each fact of the videos adds to the identity its comparison's folder is named by: one byte
// changed, and every score saved that way is found no more. The requests above are older than most of these; the
// ranges' are FrameRange.EachUnitKeepsItsSavedIdentity's. A new field adds a row, and changes no other.
TEST(MetricCache, ExecutionOptionsNeverChangeTheRecipeOrSampleIdentity) {
    const auto identity = [](const VmafOptions& options) {
        const auto request = analysis_request(options, {"psnr", "xpsnr", "3ssim", "hdr_ssim", "cvvdp"},
                                              {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        std::map<std::string, std::string> result;
        result["recipe"] = request.recipe.identity().dump();
        for (const auto& spec : request.metrics) result[spec.key] = spec.identity().dump();
        return result;
    };
    const auto base = identity({});
    VmafOptions options;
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
    struct Row {
        const char* what;
        std::function<void(VmafOptions&, VideoInfo& source, VideoInfo& test)> choose;
        const char* changes;  // of the identity of a comparison with nothing chosen
    };
    const std::vector<Row> rows{
        {"no black bars cut", [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.crop_mode = CropMode::none; },
         R"({"crop_mode": "none"})"},
        {"black bars cut in the source only",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.crop_mode = CropMode::source_only; },
         R"({"crop_mode": "source"})"},
        {"crops entered by hand",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) {
             o.crop_mode = CropMode::manual;
             o.manual_source_crop = {1, 2, 3, 4};
             o.manual_test_crop = {5, 6, 7, 8};
         },
         R"({"crop_mode": "manual", "manual_source_crop": {"top": 1, "bottom": 2, "left": 3, "right": 4},
             "manual_distorted_crop": {"top": 5, "bottom": 6, "left": 7, "right": 8}})"},
        {"crops entered by hand, then Automatic",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.manual_source_crop = {1, 2, 3, 4}; }, "{}"},
        {"another scaling algorithm", [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.scale_algorithm = "lanczos"; },
         R"({"scale_algorithm": "lanczos"})"},
        {"a resolution test, which has a scaling algorithm of its own",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) {
             o.scale_algorithm = "lanczos";
             o.resample_test = ResampleTarget{1280, "720p"};
         },
         R"({"resample_test": {"width": 1280, "label": "720p"}})"},
        {"a resolution test with another algorithm",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.resample_test = ResampleTarget{1280, "720p", "lanczos"}; },
         R"({"resample_test": {"width": 1280, "label": "720p", "scaler": "lanczos"}})"},
        {"a lead: the frames both videos have after it",
         [](VmafOptions& o, VideoInfo&, VideoInfo&) { o.leads.test = 36; },
         R"({"duration_limit": 204.0, "range_unit": "frames", "lead_frames": {"source": 0, "distorted": 36}})"},
        {"film grain added",
         [](VmafOptions&, VideoInfo&, VideoInfo& test) {
             test.codec_name = "vvc";
             test.film_grain = film_grain_h274;
         },
         R"({"film_grain": {"source": null, "distorted": "h274-vvdec-v2"}})"},
        {"film grain left out",
         [](VmafOptions&, VideoInfo& source, VideoInfo&) {
             source.codec_name = "av1";
             source.film_grain = film_grain_av1;
             source.with_film_grain = false;
         },
         R"({"film_grain": {"source": "without", "distorted": null}})"},
        {"a video coded at another size",
         [](VmafOptions&, VideoInfo& source, VideoInfo&) { source.coded_at_another_size = true; },
         R"({"coded_at_another_size": true})"},
        {"monochrome H.264", [](VmafOptions&, VideoInfo&, VideoInfo& test) { test.monochrome_h264 = true; },
         R"({"monochrome_h264": true})"},
        {"a raw stream's rate",
         [](VmafOptions&, VideoInfo&, VideoInfo& test) {
             test.format_name = "hevc";
             test.fps = 24000.0 / 1001.0;
         },
         R"({"test_rate": 23.976})"},
    };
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
    EXPECT_EQ(specs(execution), specs({}));
    execution.n_subsample = 7;
    EXPECT_NE(specs(execution).first, specs({}).first);
    EXPECT_EQ(specs(execution).second, specs({}).second);

    const nlohmann::json unchosen = identity_of({}, video, video);  // the requests above hold it to the byte
    for (const Row& row : rows) {
        VmafOptions options;
        VideoInfo source = video;
        VideoInfo test = video;
        row.choose(options, source, test);
        nlohmann::json saved = unchosen;
        saved.update(nlohmann::json::parse(row.changes));
        // As text, as it is hashed: 204 and 204.0 are one number, but two names.
        EXPECT_EQ(python_json_compact(identity_of(options, source, test)), python_json_compact(saved)) << row.what;
    }
}

// A comparison's folder is named by the hash of each file's full path, size and time and of its recipe; a file that
// cannot be read has -1 for both. A custom VMAF model is named the same way in its request, but by its path alone where
// it cannot be read: both forms are in saved scores.
TEST(MetricCache, AFolderIsNamedByEachFilesPathSizeAndTime) {
    const test::Folder folder;
    touch(folder / "there.mkv", "12345");
    const std::string here = platform::path_text(std::filesystem::canonical(folder.path()) / "");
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
    const std::string named = python_json_compact(
        {{"source", there}, {"distorted", gone + ":-1:-1"}, {"recipe", recipe.identity()}});
    Sha256 hash;
    hash.update(named.data(), named.size());
    EXPECT_EQ(recipe_hash(folder / "there.mkv", folder / "gone.mkv", recipe), hash.hexdigest());
}

// A resolution test's scaling algorithm makes its test video: another one is
// another test, with an identity, a path and a saved target of its own,
// while the default one keeps those of the tests saved before (their
// identities are FilesRequestsAndRecipesAsThePythonApp's).
TEST(MetricCache, AResolutionTestsScalingAlgorithmMakesAnotherTest) {
    ComparisonRecipe bicubic;
    bicubic.resample_test = ResampleTarget{1920, "1080p"};
    ComparisonRecipe lanczos = bicubic;
    lanczos.resample_test->scaler = "lanczos";
    EXPECT_NE(lanczos.identity(), bicubic.identity());
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", *bicubic.resample_test),
              std::filesystem::path("film [downscale-1080p-upscale].mkv"));
    EXPECT_EQ(synthetic_resample_distorted_path("film.mkv", *lanczos.resample_test),
              std::filesystem::path("film [downscale-1080p-lanczos-upscale].mkv"));
    EXPECT_EQ(resample_target_to_dict(bicubic.resample_test).dump(), R"({"width":1920,"label":"1080p"})");
    for (const ComparisonRecipe& recipe : {bicubic, lanczos}) {
        EXPECT_EQ(resample_target_from_dict(resample_target_to_dict(recipe.resample_test)), *recipe.resample_test);
    }
    nlohmann::json unknown = resample_target_to_dict(lanczos.resample_test);
    unknown["scaler"] = "../x";  // it goes into a path and FFmpeg's filters
    EXPECT_THROW(resample_target_from_dict(unknown), std::invalid_argument);
}

// A resolution test's CPU SSIMULACRA2 and Butteraugli saved by the app's
// engines before their process scaled the test picture (no
// score_identity::cpu_resample_via: the source against itself) are outdated
// and calculated again, from its folder and from a run's result. Those made
// since, libjxl's tools' (made scaled, in the app's own process), the test's
// other scores, its GPU scores and an ordinary comparison's CPU scores are
// kept.
TEST(MetricCache, AResolutionTestsCpuScoresSavedUnscaledAreCalculatedAgain) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const ResampleTarget target{160, "160w"};
    VmafOptions options;
    options.resample_test = target;
    const std::vector<std::string> keys{"psnr", "ssimulacra2", "butteraugli"};
    const MetricBackends cpu{{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
    const auto request_of = [&](const VmafOptions& asked, const MetricBackends& backends) {
        return analysis_request(asked, keys, backends, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
    };
    const AnalysisRequest test_request = request_of(options, cpu);
    const ComparisonResult stored_result = test::result_from(stored.at("result"));
    const auto cpu_made = [](const std::string& key, const std::string& version, bool marked) {
        MetricProvenance made{key, version, "cpu", score_identity::libjxl_cpu(key),
                              {{"coverage_step", "1"},
                               {"color_tags", nlohmann::json(score_identity::cpu_colour_tags).dump()}}};
        if (marked) {
            made.parameters[std::string(score_identity::cpu_resample_via)] = "[160,90]";
        }
        return made;
    };
    const std::string engines(in_app_scoring_version);
    const MetricProvenance gpu_made{"Vship/ssimulacra2", "Vship-fast 5.1.2", "gpu",
                                    score_identity::vship_gpu("ssimulacra2"),
                                    {{"coverage_step", "1"},
                                     {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()}}};
    // The result of a run that made SSIMULACRA2 and Butteraugli so.
    const auto made = [&](const MetricProvenance& ssimulacra2_made, const MetricProvenance& butteraugli_made,
                          bool resolution_test) {
        ComparisonResult result = stored_result;
        result.resample_target = resolution_test ? std::optional(target) : std::nullopt;
        FrameMetricResult ssimulacra2 = *result.metric_results.frame("ssimulacra2");
        FrameMetricResult butteraugli = ssimulacra2;
        butteraugli.key = "butteraugli";
        ssimulacra2.provenance = ssimulacra2_made;
        butteraugli.provenance = butteraugli_made;
        MetricResultSet metrics;
        metrics.add(*result.metric_results.frame("psnr"));
        metrics.add(ssimulacra2);
        metrics.add(butteraugli);
        result.metric_results = metrics;
        return result;
    };
    // Saved in its folder, then loaded by a run asking for `request`.
    const auto loaded = [&](const std::string& cache, const ComparisonResult& result, const AnalysisRequest& request) {
        store_result(folder / cache, folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", request.metrics);
        const auto read = load_result(folder / cache, folder / "s.mp4", folder / "t.mp4", request.recipe,
                                      request.metrics, request.metric_backends);
        return read ? read->first.metric_results : MetricResultSet();
    };
    const auto kept = [&](const ComparisonResult& result) {
        const AnalysisRequest request = request_of(result.resample_target ? options : VmafOptions{}, cpu);
        return reusable_keys(result, request.metrics, request.metric_backends,
                             [](const std::string&) { return false; },
                             colour_tags(result.source_info, result.distorted_info));
    };

    const ComparisonResult before =
        made(cpu_made("ssimulacra2", engines, false), cpu_made("butteraugli", engines, false), true);
    const MetricResultSet from_before = loaded("test", before, test_request);
    EXPECT_TRUE(from_before.has("psnr"));
    EXPECT_FALSE(from_before.has("ssimulacra2"));
    EXPECT_FALSE(from_before.has("butteraugli"));
    const std::filesystem::path directory =
        recipe_directory(folder / "test", folder / "s.mp4", folder / "t.mp4", test_request.recipe);
    // As Saved Results and the command line's saved scores read it.
    const auto saved_butteraugli = [&directory] {
        std::optional<SavedScore> found;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            std::optional<SavedScore> score =
                entry.path().extension() == ".npz" ? read_saved_score(entry.path()) : std::nullopt;
            if (score && std::holds_alternative<FrameMetricResult>(score->metric) &&
                std::get<FrameMetricResult>(score->metric).key == "butteraugli") {
                found = std::move(score);
            }
        }
        return found;
    };
    const std::optional<SavedScore> unscaled = saved_butteraugli();
    ASSERT_TRUE(unscaled.has_value());
    EXPECT_TRUE(unscaled->outdated);
    EXPECT_EQ(kept(before), std::vector<std::string>{"psnr"});

    // Butteraugli made since, beside a GPU SSIMULACRA2 of the test.
    const ComparisonResult since = made(gpu_made, cpu_made("butteraugli", engines, true), true);
    const MetricResultSet from_since =
        loaded("test", since, request_of(options, {{"ssimulacra2", Device::gpu}, {"butteraugli", Device::cpu}}));
    EXPECT_TRUE(from_since.has("ssimulacra2"));
    EXPECT_TRUE(from_since.has("butteraugli"));
    const std::optional<SavedScore> scaled = saved_butteraugli();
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
    const MetricResultSet from_plain = loaded("plain", plain, request_of(VmafOptions{}, cpu));
    EXPECT_TRUE(from_plain.has("ssimulacra2"));
    EXPECT_TRUE(from_plain.has("butteraugli"));
    EXPECT_EQ(kept(plain), keys);
}

// A row scoring CVVDP on a further display is known by a made-up path its
// saved run leads back from to the row it belongs to, the film grain twin's
// included; characters a file name cannot hold become '-'.
TEST(MetricCache, ADisplayCompanionsPathLeadsBackToItsRow) {
    const std::filesystem::path film("encodes/film.mkv");
    const std::filesystem::path on_hdr = synthetic_cvvdp_display_variant_path(film, "HDR TV: 1000 nits / P3?");
    EXPECT_EQ(on_hdr, std::filesystem::path("encodes/film [CVVDP on HDR TV- 1000 nits - P3-].mkv"));
    EXPECT_EQ(cvvdp_display_variant_parent(on_hdr), film);
    const std::filesystem::path twin = synthetic_film_grain_variant_path(film, false);
    EXPECT_EQ(cvvdp_display_variant_parent(synthetic_cvvdp_display_variant_path(twin, "sdr")), twin);
    EXPECT_EQ(cvvdp_display_variant_parent(film), std::nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent(twin), std::nullopt);
    EXPECT_EQ(cvvdp_display_variant_parent("encodes/film [CVVDP on sdr] cut.mkv"), std::nullopt);
}

// A YUV metric's Y is filed as its plain metric (PSNR YUV's Y in PSNR's
// file): saved once, with its scores as calculated, and loaded under either
// key; Recalculate's clear of the Y takes the file.
TEST(MetricCache, AYuvMetricsYIsSavedOnceAsItsPlainMetricWithItsExactScores) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const AnalysisRequest request = test::request_from(stored);
    ComparisonResult result = test::result_from(stored.at("result"));
    FrameMetricResult psnr = *result.metric_results.frame("psnr");
    psnr.exact.assign(psnr.values.begin(), psnr.values.end());
    psnr.exact.front() += 1e-7;  // as calculated, before its rounding to 6 decimals
    FrameMetricResult y = psnr;
    y.key = "psnr_yuv_y";
    result.metric_results = MetricResultSet();
    result.metric_results.add(y);  // as a run of PSNR YUV alone gives it
    const MetricRequestSpec psnr_spec = *request.metric("psnr");
    MetricRequestSpec y_spec = psnr_spec;
    y_spec.key = "psnr_yuv_y";
    const std::filesystem::path base = folder / "cache";
    store_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", {y_spec});
    const std::filesystem::path directory = recipe_directory(base, folder / "s.mp4", folder / "t.mp4", request.recipe);
    EXPECT_EQ(metric_path(directory, y_spec), metric_path(directory, psnr_spec));
    const auto score_files = [&directory] {
        std::size_t count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            count += entry.path().extension() == ".npz" ? 1 : 0;
        }
        return count;
    };
    EXPECT_EQ(score_files(), 1u);
    for (const MetricRequestSpec& spec : {psnr_spec, y_spec}) {
        SCOPED_TRACE(spec.key);
        const auto loaded = load_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, {spec},
                                        request.metric_backends);
        ASSERT_TRUE(loaded.has_value());
        const FrameMetricResult* metric = loaded->first.metric_results.frame(spec.key);
        ASSERT_NE(metric, nullptr);
        EXPECT_EQ(metric->values, psnr.values);
        EXPECT_EQ(metric->exact, psnr.exact);
    }
    // A Y without them (another route's, MS-SSIM's on the GPU) leaves the saved score as it is.
    FrameMetricResult other = y;
    other.exact.clear();
    for (float& value : other.values) {
        value += 1;
    }
    result.metric_results = MetricResultSet();
    result.metric_results.add(other);
    store_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", {y_spec});
    const auto kept = load_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, {psnr_spec},
                                  request.metric_backends);
    ASSERT_TRUE(kept.has_value());
    EXPECT_EQ(kept->first.metric_results.frame("psnr")->values, psnr.values);
    clear_metrics(base, folder / "s.mp4", folder / "t.mp4", request.recipe, {y_spec});
    EXPECT_FALSE(std::filesystem::exists(metric_path(directory, psnr_spec)));
}

// A frame pairing's verdict is saved with the scores, a refused count with
// it (not counted again at every run); one saved before verdicts were kept
// (#40) is made on load from the saved lengths and scores, as the run makes
// it, rather than reading as "only part of the videos was compared".
TEST(MetricCache, AFramePairingVerdictIsSavedOrMadeOnLoad) {
    test::SavedScores scores({"psnr"});
    ASSERT_TRUE(scores.request.recipe.compared_range().whole());
    ComparisonResult& result = scores.result;
    const FrameMetricResult psnr = *result.metric_results.frame("psnr");
    result.metric_results = MetricResultSet();
    result.metric_results.add(psnr);
    const long long pairs = scored_frame_pairs(result);
    for (VideoInfo* video : {&result.source_info, &result.distorted_info}) {
        video->fps = 24.0;
        video->duration = static_cast<double>(pairs + 10) / 24.0;  // 10 frames more than were scored
    }
    result.frames_short = frames_short_of_lengths(result, true, 1);
    ASSERT_TRUE(result.frames_short);
    result.frames_short->counts_refused = true;
    const std::filesystem::path directory = scores.save("t.mp4");
    std::optional<std::pair<ComparisonResult, std::string>> loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(loaded->first.frames_short, result.frames_short);

    test::edit_json(directory / "context.json", [](nlohmann::json& context) { context.erase("frames_short"); });
    loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded.has_value());
    ASSERT_TRUE(loaded->first.frames_short);
    EXPECT_EQ(loaded->first.frames_short->scored_pairs, pairs);
    EXPECT_FALSE(loaded->first.frames_short->counted());
    EXPECT_EQ(frame_pairing_json(loaded->first).at("status"), "may_be_out_of_sync");
}

// Counts saved by an earlier counting rule (an older "counts_rule", or none):
// v3.0 took an AVI's stated count, which holds the empty frames of its gaps,
// so two AVIs with the same gaps (200 pairs, 240/240) would now read as
// damaged, and test builds miscounted AVI, Matroska VFW-mode tracks and bare
// streams (a count of 0 refused). Such counts and refusals are dropped on
// load, to be counted again, unless both videos are MP4s, whose counting is
// unchanged: a damaged MP4 stays out of sync.
TEST(MetricCache, FrameCountsOfAnEarlierRuleStandOnlyForMp4sOnLoad) {
    test::SavedScores scores;
    const FramesShort undecoded{200, 240, 240, 240, 240, 240};
    // The verdict loaded from a pair saved with `verdict` under `rule` (none: no marker).
    int pair = 0;
    const auto reloaded = [&](const std::string& extension, const FramesShort& verdict, std::optional<int> rule) {
        const std::string name = std::to_string(++pair) + extension;
        scores.result.frames_short = verdict;
        const std::filesystem::path directory = scores.save("t" + name, "s" + name);
        test::edit_json(directory / "context.json", [rule](nlohmann::json& context) {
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

// A duration limit's scores, saved before ranges under the name of the range
// from 0, answer that range when they reach its end (VMAF with the frame
// after it, which its last frame's motion looked at), cut to it, CVVDP's
// seconds in range pooled again; a ranged run's own (range_frames) answer as
// they are. At 2 fps, the range [0, 1 s) is frames 0 and 1.
TEST(MetricCache, ADurationLimitsScoresAnswerTheRangeFromZeroWhenTheyReachItsEnd) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const AnalysisRequest request = test::request_from(stored);
    ComparisonResult four = test::result_from(stored.at("result"));  // frames 0 to 3
    for (VideoInfo* info : {&four.source_info, &four.distorted_info}) {
        info->fps = 2.0;
        info->nb_frames = 4;
    }
    SequenceMetricResult cvvdp = *four.metric_results.sequence("cvvdp");
    cvvdp.frame = {0, 2};  // its two seconds at 2 fps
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
    const auto load = [&](const std::string& cache, long long end, const ComparisonResult& saved) {
        ComparisonRecipe recipe = request.recipe;
        recipe.range_end = end;
        store_result(folder / cache, folder / "s.mp4", folder / "t.mp4", recipe, saved, "t", request.metrics);
        const auto loaded = load_result(folder / cache, folder / "s.mp4", folder / "t.mp4", recipe, request.metrics,
                                        request.metric_backends);
        return loaded ? loaded->first.metric_results : MetricResultSet();
    };

    const MetricResultSet whole = load("four", 1, first_frames(4));
    ASSERT_NE(whole.frame("vmaf"), nullptr);
    EXPECT_EQ(whole.frame("vmaf")->frame, (std::vector<int>{0, 1}));
    EXPECT_EQ(whole.frame("psnr")->frame, (std::vector<int>{0, 1}));
    ASSERT_NE(whole.sequence("cvvdp"), nullptr);
    EXPECT_EQ(whole.sequence("cvvdp")->frame, (std::vector<int>{0}));
    EXPECT_FLOAT_EQ(static_cast<float>(whole.sequence("cvvdp")->score), cvvdp.values.front());  // one second's JOD

    const MetricResultSet two = load("two", 1, first_frames(2));
    EXPECT_FALSE(two.has("vmaf"));  // its last frame's motion had no next frame
    EXPECT_TRUE(two.has("psnr"));

    const MetricResultSet three = load("three", 2, first_frames(3));  // the range [0, 2 s) is all four frames
    EXPECT_FALSE(three.has("psnr"));
    EXPECT_TRUE(three.has("cvvdp"));  // its run decoded the four frames within the limit

    ComparisonResult own = first_frames(2);
    FrameMetricResult vmaf = *own.metric_results.frame("vmaf");
    vmaf.provenance.parameters["range_frames"] = "[0,2]";
    own.metric_results = MetricResultSet();
    own.metric_results.add(vmaf);
    EXPECT_EQ(load("own", 1, own).frame("vmaf")->frame, (std::vector<int>{0, 1}));
    // ... and never answer for the whole videos, wherever they were saved.
    EXPECT_FALSE(load("own whole", 0, own).has("vmaf"));

    // A range from a later second: only a ranged run's scores are of it (none
    // was saved before ranges), so one without its mark is not taken.
    ComparisonRecipe later = request.recipe;
    later.range_start = 1;
    later.range_end = 2;
    own.metric_results.add(*first_frames(2).metric_results.frame("psnr"));  // no mark
    store_result(folder / "later", folder / "s.mp4", folder / "t.mp4", later, own, "t", request.metrics);
    const auto loaded_later = load_result(folder / "later", folder / "s.mp4", folder / "t.mp4", later, request.metrics,
                                          request.metric_backends);
    ASSERT_TRUE(loaded_later);
    EXPECT_TRUE(loaded_later->first.metric_results.has("vmaf"));
    EXPECT_FALSE(loaded_later->first.metric_results.has("psnr"));
}

// `scores`, a run over 8 frames at 2 fps whose reference has a lead of 3, with its frame metrics' scores of the frames
// `step` apart from there on (each its frame's number), marked as `marks` says, and its CVVDP, if it has any, not marked.
void make_run_with_lead(test::SavedScores& scores, const std::map<std::string, std::string>& marks, int step) {
    scores.request.recipe.leads.source = 3;
    for (VideoInfo* info : {&scores.result.source_info, &scores.result.distorted_info}) {
        info->fps = 2.0;
        info->nb_frames = 8;
    }
    const MetricResultSet stored = std::exchange(scores.result.metric_results, {});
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
        SequenceMetricResult cvvdp = *saved;
        cvvdp.frame = {3, 4, 6};
        cvvdp.time = {1.5, 2.0, 3.0};
        cvvdp.values = {7.0F, 8.0F, 9.0F};
        cvvdp.provenance.parameters["cvvdp_frames_reached"] = "8";
        scores.result.metric_results.add(cvvdp);
    }
}

// A run's save of `scores` for `specs`, and the files it wrote.
WrittenScores files_of_a_run(const test::SavedScores& scores, const std::vector<MetricRequestSpec>& specs) {
    WrittenScores written;
    store_result(scores.cache, scores.folder / "s.mp4", scores.folder / "t.mp4", scores.request.recipe, scores.result,
                 "t", specs, &written);
    return written;
}

// Scores a run takes back leave the saved ones; the rest stay, as does one saved since with other values (another
// window's run), and a file that cannot be read, which is told.
TEST(MetricCache, WithdrawnScoresAreDeletedAlone) {
    test::SavedScores scores({"psnr", "ssimulacra2"});
    scores.save("t.mp4");
    const std::vector<std::string> both{"psnr", "ssimulacra2"};
    const auto kept = [&scores] { return scores.load("t.mp4")->first.metric_results.keys(); };
    const FrameMetricResult own = *scores.result.metric_results.frame("ssimulacra2");
    MetricResultSet withdrawn;
    withdrawn.add(own);
    EXPECT_TRUE(withdraw_scores(withdrawn, {}).empty());  // another run's files
    EXPECT_EQ(kept(), both);

    const WrittenScores written = files_of_a_run(scores, scores.request.metrics);
    ASSERT_EQ(written.size(), 2u);
    FrameMetricResult others = own;
    others.values.front() -= 1.0f;
    MetricResultSet not_saved;
    not_saved.add(others);
    EXPECT_TRUE(withdraw_scores(not_saved, written).empty());
    EXPECT_EQ(kept(), both);
    EXPECT_TRUE(withdraw_scores(withdrawn, written).empty());
    EXPECT_EQ(kept(), std::vector<std::string>{"psnr"});

    const std::filesystem::path unreadable =
        std::find_if(written.begin(), written.end(), [](const auto& file) { return file.second == "psnr"; })->first;
    std::ofstream(unreadable, std::ios::binary) << "not a score file";
    MetricResultSet psnr;
    psnr.add(*scores.result.metric_results.frame("psnr"));
    EXPECT_EQ(withdraw_scores(psnr, written), (WrittenScores{{unreadable, "psnr"}}));
    EXPECT_TRUE(std::filesystem::exists(unreadable));
}

// A run adds VMAF YUV (or MS-SSIM YUV) to a VMAF saved before, whose Y is a copy of it, in the same file: withdrawn
// with its U and V, the copy does not take the saved score along, whether the run saved that again or not.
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
        scores.result.metric_results = MetricResultSet();
        scores.result.metric_results.add(own);
        scores.request.metrics = {plain_spec};
        scores.save("t.mp4");  // the run before
        const std::filesystem::path file = files_of_a_run(scores, {plain_spec}).begin()->first;
        scores.result.metric_results.add(copy);
        MetricResultSet withdrawn;
        withdrawn.add(copy);
        for (const std::vector<MetricRequestSpec>& asked : {std::vector{luma_spec}, {plain_spec, luma_spec}}) {
            const WrittenScores written = files_of_a_run(scores, asked);
            EXPECT_EQ(written.size(), asked.size() - 1);
            EXPECT_TRUE(withdraw_scores(withdrawn, written).empty());
            EXPECT_TRUE(std::filesystem::exists(file));
        }
    }
}

// RB80: a whole run with a lead on the reference marks its frame scores from the lead to the end. They are the whole
// comparison's all the same: found again, beside its CVVDP, which has no mark, and cut to a range. Another start or an
// end is a part's mark, and refused.
TEST(MetricCache, AWholeRunWithALeadOnTheReferenceIsFoundAndCut) {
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
        EXPECT_EQ(found.frame("psnr")->values.size(), frames.size());
        EXPECT_EQ(found.frame("psnr")->values.front(), static_cast<float>(frames.front()));
        EXPECT_EQ(found.frame("psnr")->provenance.parameters.at("range_frames"), mark);
    };
    expect_found(0, 0, {3, 4, 5, 6, 7}, "[3,null]");
    expect_found(6, 8, {6, 7}, "[6,8]");
    expect_found(2, 6, {3, 4, 5}, "[3,6]");  // from before the lead
}

// The same where every other frame is scored, the first of them after the lead, and the test video has a lead too.
TEST(MetricCache, ASampledWholeRunWithLeadsIsFound) {
    test::SavedScores scores({"psnr", "ssimulacra2"});
    make_run_with_lead(scores, {{"psnr", "[4,null]"}, {"ssimulacra2", "[3,null]"}}, 2);
    scores.request.recipe.leads.test = 2;
    for (MetricRequestSpec& spec : scores.request.metrics) {
        spec.coverage = FrameCoverage{"sampled", 2};
    }
    scores.save("t.mp4");
    const auto loaded = scores.load("t.mp4");
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->first.metric_results.keys(), (std::vector<std::string>{"psnr"}));
}

// A range takes the whole videos' saved scores, cut to it, where it has none
// A range takes the whole videos' saved scores, cut to it, where it has none
// of its own: the frames in it, CVVDP's seconds in it pooled again (the last
// second of the whole run only where its run saved how far it reached),
// marked as the range's own, and the range's frame count. Not for the metrics
// a Recalculate forgot, not from a whole run with other black bars, not a
// subsampled score. At 2 fps, the range [1 s, 2 s) is frames 2 and 3.
TEST(MetricCache, ARangeTakesTheWholeVideosScoresCutToIt) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const AnalysisRequest request = test::request_from(stored);
    ComparisonResult whole = test::result_from(stored.at("result"));  // frames 0 to 3
    for (VideoInfo* info : {&whole.source_info, &whole.distorted_info}) {
        info->fps = 2.0;
        info->nb_frames = 4;
    }
    SequenceMetricResult cvvdp = *whole.metric_results.sequence("cvvdp");
    cvvdp.frame = {0, 2};  // its two seconds
    whole.metric_results.add(cvvdp);
    ComparisonResult reaching = whole;
    cvvdp.provenance.parameters["cvvdp_frames_reached"] = "4";
    reaching.metric_results.add(cvvdp);
    const auto ranged = [&request](long long start, long long end) {
        ComparisonRecipe recipe = request.recipe;
        recipe.range_start = start;
        recipe.range_end = end;
        return recipe;
    };
    const auto load = [&](const std::string& cache, const ComparisonRecipe& recipe,
                          const std::set<std::string>& again = {}) {
        return load_result(folder / cache, folder / "s.mp4", folder / "t.mp4", recipe, request.metrics,
                           request.metric_backends, {}, again);
    };
    store_result(folder / "old", folder / "s.mp4", folder / "t.mp4", request.recipe, whole, "t", request.metrics);
    store_result(folder / "new", folder / "s.mp4", folder / "t.mp4", request.recipe, reaching, "t", request.metrics);

    const auto later = load("new", ranged(1, 2));
    ASSERT_TRUE(later);
    const MetricResultSet& cut = later->first.metric_results;
    ASSERT_NE(cut.frame("vmaf"), nullptr);
    EXPECT_EQ(cut.frame("vmaf")->frame, (std::vector<int>{2, 3}));
    EXPECT_EQ(cut.frame("vmaf")->values,
              (std::vector<float>(whole.metric_results.frame("vmaf")->values.begin() + 2,
                                  whole.metric_results.frame("vmaf")->values.end())));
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
    SequenceMetricResult tail_cvvdp = cvvdp;
    tail_cvvdp.frame = {3, 4, 6};
    tail_cvvdp.time = {1.5, 2.0, 3.0};
    tail_cvvdp.values = {7.0F, 8.0F, 9.0F};
    tail_cvvdp.provenance.parameters["cvvdp_frames_reached"] = "8";
    tail.metric_results.add(tail_cvvdp);
    const auto of_tail = [&](long long start, long long end) {
        ComparisonRecipe recipe = ranged(start, end);
        recipe.range_unit = end > 0 ? RangeUnit::frames : RangeUnit::seconds;
        recipe.leads.source = 3;
        return recipe;
    };
    store_result(folder / "tail", folder / "s.mp4", folder / "t.mp4", of_tail(0, 0), tail, "t", request.metrics);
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

    // The metrics found (none when nothing is).
    const auto keys = [&](const std::string& cache, const ComparisonRecipe& recipe,
                          const std::set<std::string>& again = {}) {
        const auto loaded = load(cache, recipe, again);
        return loaded ? loaded->first.metric_results.keys() : std::vector<std::string>();
    };
    const auto has = [](const std::vector<std::string>& found, const std::string& key) {
        return std::find(found.begin(), found.end(), key) != found.end();
    };
    // Saved before the reach was: the last second's length is not known.
    EXPECT_TRUE(has(keys("old", ranged(1, 2)), "vmaf"));
    EXPECT_FALSE(has(keys("old", ranged(1, 2)), "cvvdp"));
    EXPECT_FALSE(has(keys("old", ranged(1, 0)), "cvvdp"));  // to the end
    const auto to_the_end = load("new", ranged(1, 0));
    ASSERT_TRUE(to_the_end && to_the_end->first.metric_results.frame("psnr"));
    EXPECT_EQ(to_the_end->first.metric_results.frame("psnr")->frame, (std::vector<int>{2, 3}));
    // The first second ends where the second begins.
    const auto first = load("old", ranged(0, 1));
    ASSERT_TRUE(first && first->first.metric_results.frame("vmaf") && first->first.metric_results.sequence("cvvdp"));
    EXPECT_EQ(first->first.metric_results.frame("vmaf")->frame, (std::vector<int>{0, 1}));
    EXPECT_EQ(first->first.metric_results.sequence("cvvdp")->score, pool_cvvdp_windows({{0, 2, cvvdp.values[0]}}));

    // A Recalculate's metrics are not taken from the whole videos.
    EXPECT_FALSE(has(keys("new", ranged(1, 2), {"vmaf"}), "vmaf"));
    EXPECT_TRUE(has(keys("new", ranged(1, 2), {"vmaf"}), "psnr"));

    // The range's own comparison cut other black bars: the whole run's
    // scores are of another comparison; its own score is found.
    ComparisonResult own = whole;
    own.source_crop = CropBox{100, 100, 2, 2};
    own.metric_results = MetricResultSet();
    FrameMetricResult own_psnr = *cut.frame("psnr");  // the range's frames, marked as its own
    own.metric_results.add(own_psnr);
    store_result(folder / "new", folder / "s.mp4", folder / "t.mp4", ranged(1, 2), own, "t", request.metrics);
    EXPECT_EQ(keys("new", ranged(1, 2)), (std::vector<std::string>{"psnr"}));

    // A subsampled whole run (every other frame) is not cut.
    std::vector<MetricRequestSpec> every_other = request.metrics;
    for (MetricRequestSpec& spec : every_other) {
        if (spec.coverage) {
            spec.coverage = FrameCoverage{"sampled", 2};
        }
    }
    ComparisonResult sampled = whole;
    FrameMetricResult psnr = *whole.metric_results.frame("psnr");
    psnr.frame = {0, 2};
    psnr.time = {0.0, 1.0};
    psnr.values.resize(2);
    sampled.metric_results = MetricResultSet();
    sampled.metric_results.add(psnr);
    store_result(folder / "sampled", folder / "s.mp4", folder / "t.mp4", request.recipe, sampled, "t", every_other);
    ASSERT_TRUE(load_result(folder / "sampled", folder / "s.mp4", folder / "t.mp4", request.recipe, every_other,
                            request.metric_backends));  // saved, and found for the whole videos
    EXPECT_FALSE(load_result(folder / "sampled", folder / "s.mp4", folder / "t.mp4", ranged(1, 2), every_other,
                             request.metric_backends));
}

// Black bars Source only takes Auto's saved scores where Auto compared the
// test video at its whole frame (an encode cropped when it was made), as a
// Source-only run gives them. The comparison saved in metric_cache.json,
// under both recipes.
class SourceOnlyReuse : public ::testing::Test {
protected:
    SourceOnlyReuse() {
        touch(folder / "s.mp4", "s");
        touch(folder / "t.mp4", "t");
        source_only.crop_mode = CropMode::source_only;
        const auto [width, height] = made.distorted_info.frame_size();
        whole_test.distorted_crop = CropBox{width, height, 0, 0};
    }

    std::filesystem::path save(const std::string& cache, const ComparisonRecipe& recipe,
                               const ComparisonResult& result) const {
        return store_result(folder / cache, folder / "s.mp4", folder / "t.mp4", recipe, result, "t", request.metrics);
    }
    std::optional<std::pair<ComparisonResult, std::string>> load(const std::string& cache, const ComparisonRecipe& recipe,
                                                                 const std::set<std::string>& again = {}) const {
        return load_result(folder / cache, folder / "s.mp4", folder / "t.mp4", recipe, request.metrics,
                           request.metric_backends, {}, again);
    }
    static std::size_t found(const std::optional<std::pair<ComparisonResult, std::string>>& loaded) {
        return loaded ? loaded->first.metric_results.keys().size() : 0U;
    }
    // `made` with only `score`.
    ComparisonResult only(const FrameMetricResult& score) const {
        ComparisonResult result = made;
        result.metric_results = MetricResultSet();
        result.metric_results.add(score);
        return result;
    }

    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    const AnalysisRequest request = test::request_from(stored);
    const ComparisonRecipe automatic = request.recipe;  // Auto: the reference's
    ComparisonRecipe source_only = request.recipe;
    const ComparisonResult made = test::result_from(stored.at("result"));  // the source cropped
    ComparisonResult whole_test = made;                                      // with the test video's whole frame
};

// Where Auto kept the test video's whole frame, and with its source box,
// with no test crop; not for the metrics asked for again, not when its own
// comparison cut another source box; not where Auto cropped the test video;
// never the other way round. A resolution test's Auto answers with its crops
// as saved.
TEST_F(SourceOnlyReuse, AutosScoresAnswerWhereAutoKeptTheTestVideosWholeFrame) {
    ASSERT_EQ(automatic.crop_mode, CropMode::automatic);
    save("whole", automatic, whole_test);
    const auto loaded = load("whole", source_only);
    ASSERT_EQ(found(loaded), request.metrics.size());
    EXPECT_FALSE(loaded->first.distorted_crop.has_value());
    EXPECT_EQ(loaded->first.source_crop, made.source_crop);
    const auto again = load("whole", source_only, {"vmaf"});
    EXPECT_EQ(found(again), request.metrics.size() - 1);
    EXPECT_FALSE(again->first.metric_results.has("vmaf"));
    // Its own comparison, of PSNR alone (its own value): Auto's answer the
    // rest only with the same source box, and its own PSNR comes first.
    FrameMetricResult own_psnr = *made.metric_results.frame("psnr");
    own_psnr.values.front() = 1.0F;
    ComparisonResult own = only(own_psnr);
    own.source_crop = CropBox{1920, 804, 0, 138};
    save("whole", source_only, own);
    EXPECT_EQ(found(load("whole", source_only)), 1U);
    own.source_crop = made.source_crop;
    save("whole", source_only, own);
    const auto both = load("whole", source_only);
    ASSERT_EQ(found(both), request.metrics.size());
    EXPECT_EQ(both->first.metric_results.frame("psnr")->values.front(), 1.0F);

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
    ASSERT_EQ(found(tested), request.metrics.size());
    EXPECT_EQ(tested->first.distorted_crop, made.source_crop);
}

// Where nothing was scaled (the two videos the same size), the scores saved
// with another scaling algorithm or direction answer, as made with the one
// asked for; not for the metrics asked for again, not where its own
// comparison cut other black bars (its own scores come first), and never
// where a video was scaled.
TEST_F(SourceOnlyReuse, AnotherScalersScoresAnswerWhereNothingWasScaled) {
    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    save("same", automatic, same_size);
    ComparisonRecipe lanczos = automatic;
    lanczos.scale_algorithm = "lanczos";
    const auto loaded = load("same", lanczos);
    ASSERT_EQ(found(loaded), request.metrics.size());
    EXPECT_EQ(loaded->first.scale_algorithm, "lanczos");
    EXPECT_FALSE(loaded->first.source_crop.has_value());
    ComparisonRecipe upscaled = automatic;
    upscaled.scale_direction = ScaleDirection::distorted_to_source;
    const auto up = load("same", upscaled);
    ASSERT_EQ(found(up), request.metrics.size());
    EXPECT_EQ(up->first.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(found(load("same", lanczos, {"vmaf"})), request.metrics.size() - 1);

    FrameMetricResult own_psnr = *made.metric_results.frame("psnr");
    own_psnr.values.front() = 1.0F;
    ComparisonResult own = only(own_psnr);
    own.source_crop = made.source_crop;
    own.distorted_crop = made.source_crop;  // the same size, other bars
    save("same", lanczos, own);
    EXPECT_EQ(found(load("same", lanczos)), 1U);
    own.source_crop.reset();
    own.distorted_crop.reset();
    save("same", lanczos, own);
    const auto both = load("same", lanczos);
    ASSERT_EQ(found(both), request.metrics.size());
    EXPECT_EQ(both->first.metric_results.frame("psnr")->values.front(), 1.0F);

    save("scaled", automatic, made);  // the source cropped to 1920x800, the test video 1920x1080
    EXPECT_FALSE(load("scaled", lanczos));
}

// Where a video was scaled, another scaling algorithm made other scores: none
// saved with one answers for another, and neither a lookup nor a clear for
// another touches its folder.
TEST_F(SourceOnlyReuse, AnotherScalersScoresAreNeverTakenWhereAVideoWasScaled) {
    const auto with = [this](const char* algorithm) {
        ComparisonRecipe recipe = automatic;
        recipe.scale_algorithm = algorithm;
        return recipe;
    };
    const std::filesystem::path lanczos = save("scaled", with("lanczos"), made);  // the source cropped to 1920x800
    for (const char* other : {"bicubic", "bilinear"}) {  // the default, and another that names its folder
        SCOPED_TRACE(other);
        EXPECT_FALSE(load("scaled", with(other)));
        EXPECT_EQ(clear_metrics(folder / "scaled", folder / "s.mp4", folder / "t.mp4", with(other), request.metrics), 0);
    }
    EXPECT_EQ(recipe_directory(folder / "scaled", folder / "s.mp4", folder / "t.mp4", with("lanczos")), lanczos);
    EXPECT_EQ(found(load("scaled", with("lanczos"))), request.metrics.size());
}

// The folder of a comparison saved before 2026-10-03, whose name held the
// scaling algorithm, bicubic too: bicubic's, and another algorithm's only
// where nothing was scaled.
TEST_F(SourceOnlyReuse, AnOlderFolderNamedByItsScalerAnswersForItsOwn) {
    ComparisonRecipe lanczos = automatic;
    lanczos.scale_algorithm = "lanczos";
    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    const auto save_older = [this](const std::string& cache, const ComparisonResult& result) {
        const std::filesystem::path now = save(cache, automatic, result);
        nlohmann::json identity = automatic.identity();
        identity["scale_algorithm"] = "bicubic";
        Sha256 hash;
        const std::string named = python_json_compact({{"source", file_identity(folder / "s.mp4")},
                                                       {"distorted", file_identity(folder / "t.mp4")},
                                                       {"recipe", identity}});
        hash.update(named.data(), named.size());
        std::filesystem::rename(now, now.parent_path() / hash.hexdigest());
    };
    save_older("scaled", made);
    EXPECT_FALSE(load("scaled", lanczos));
    EXPECT_EQ(found(load("scaled", automatic)), request.metrics.size());
    save_older("same", same_size);
    EXPECT_EQ(found(load("same", lanczos)), request.metrics.size());
    EXPECT_EQ(found(load("same", automatic)), request.metrics.size());
}

// v2.4 to v3.1.1 renamed another scaling algorithm's folder to the one asked
// for: its context.json's recipe still names its own. Its scores answer for
// that one alone, and go back to a folder of its own at the next save or
// clear for the other.
class ScoresUnderAnotherScaler : public SourceOnlyReuse {
protected:
    ScoresUnderAnotherScaler() {
        lanczos.scale_algorithm = "lanczos";
        bilinear.scale_algorithm = "bilinear";
    }

    std::filesystem::path named(const std::string& cache, const ComparisonRecipe& recipe) const {
        return folder / cache / "v2" / recipe_hash(folder / "s.mp4", folder / "t.mp4", recipe);
    }
    // Lays `result`, saved as `recipe`'s, under the name of `under`'s comparison in `cache`, as those versions
    // left it: saved elsewhere first, as a save of this version puts such folders right.
    void lay(const std::string& cache, const ComparisonRecipe& recipe, const ComparisonResult& result,
             const ComparisonRecipe& under) const {
        const std::filesystem::path saved = save("elsewhere", recipe, result);
        std::filesystem::create_directories(folder / cache / "v2");
        std::filesystem::rename(saved, named(cache, under));
    }
    // `whole_test` with only PSNR, its first value `first`.
    ComparisonResult psnr_of(float first) const {
        FrameMetricResult psnr = *made.metric_results.frame("psnr");
        psnr.values.front() = first;
        ComparisonResult result = only(psnr);
        result.distorted_crop = whole_test.distorted_crop;
        return result;
    }
    static float first_psnr(const std::optional<std::pair<ComparisonResult, std::string>>& loaded) {
        return loaded ? loaded->first.metric_results.frame("psnr")->values.front() : 0.0F;
    }

    // Every score file under `cache`, those set aside too.
    std::size_t scores_on_disk(const std::string& cache) const {
        std::size_t scores = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(folder / cache)) {
            scores += entry.path().extension() == ".npz" ? 1U : 0U;
        }
        return scores;
    }

    // A clear for bicubic gives back lanczos's one score; the folder of all of `made`'s scores that had its name is
    // no comparison any more, and none of them is deleted.
    void expect_a_clear_gives_back_one_score() const {
        EXPECT_EQ(clear_metrics(folder / "cache", folder / "s.mp4", folder / "t.mp4", automatic, request.metrics), 0);
        EXPECT_FALSE(std::filesystem::exists(named("cache", automatic)));
        EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);
        EXPECT_EQ(found(load("cache", lanczos)), 1U);
        EXPECT_EQ(scores_on_disk("cache"), 1U + request.metrics.size());
        EXPECT_EQ(list_saved_comparisons(folder / "cache").size(), 1U);
    }

    ComparisonRecipe lanczos = automatic;
    ComparisonRecipe bilinear = automatic;
};

TEST_F(ScoresUnderAnotherScaler, AnswerForTheirOwnAloneAndGoBackAtASave) {
    lay("cache", lanczos, whole_test, automatic);
    ComparisonRecipe range = automatic;
    range.range_end = 2;
    for (const ComparisonRecipe& asked : {automatic, range, source_only}) {
        EXPECT_FALSE(load("cache", asked));
    }
    CvvdpSettings other_display = test::cvvdp_from(stored);
    other_display.resize_to_display = !other_display.resize_to_display;
    const AnalysisRequest other_request =
        analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {}, other_display, VideoInfo{},
                         VideoInfo{});
    const auto displays = [&](const ComparisonRecipe& asked) {
        return other_cvvdp_scores(folder / "cache", folder / "s.mp4", folder / "t.mp4", asked, other_request.metrics)
            ->scores.size();
    };
    EXPECT_EQ(displays(automatic), 0U);
    EXPECT_EQ(displays(lanczos), 1U);
    EXPECT_EQ(found(load("cache", lanczos)), request.metrics.size());

    // lanczos scored again, before any save with bicubic: under its own name.
    EXPECT_EQ(save("cache", lanczos, psnr_of(1.0F)), named("cache", lanczos));
    EXPECT_FALSE(std::filesystem::exists(named("cache", automatic)));
    EXPECT_FALSE(load("cache", automatic));
    EXPECT_EQ(save("cache", automatic, psnr_of(2.0F)), named("cache", automatic));
    EXPECT_EQ(first_psnr(load("cache", automatic)), 2.0F);
    EXPECT_EQ(found(load("cache", automatic)), 1U);
    EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);
    EXPECT_EQ(found(load("cache", lanczos)), request.metrics.size());
}

// A clear for the algorithm asked for leaves the other's scores, put back.
// A folder that has their name already is set aside whole, whatever it holds:
// scores over other black bars here, a damaged context.json below.
TEST_F(ScoresUnderAnotherScaler, AreKeptByAClearAndSetAsideScoresOverOtherBars) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, made, lanczos);
    expect_a_clear_gives_back_one_score();
}

TEST_F(ScoresUnderAnotherScaler, AreKeptByAClearAndSetAsideADamagedFolder) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, made, lanczos);
    touch(named("cache", lanczos) / "context.json", "{");
    expect_a_clear_gives_back_one_score();
}

// Three algorithms with v3.1.1: PSNR with lanczos, a look at bicubic (which
// takes lanczos's folder), PSNR with bilinear, back to lanczos (which takes
// bilinear's). Each finds its own scores again, before and after a save.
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

// And another metric calculated with lanczos there: its folder then holds
// bilinear's PSNR as lanczos's. Lanczos's own answer, and that folder is set
// aside.
TEST_F(ScoresUnderAnotherScaler, ComeBeforeAFolderWithTwoAlgorithmsScores) {
    ComparisonResult two = made;
    two.distorted_crop = whole_test.distorted_crop;
    two.metric_results = MetricResultSet();
    two.metric_results.add(*psnr_of(3.0F).metric_results.frame("psnr"));
    two.metric_results.add(*made.metric_results.frame("ssimulacra2"));
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, two, lanczos);
    const auto expect_lanczos = [this] {
        EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);
        EXPECT_EQ(found(load("cache", lanczos)), 1U);
    };
    expect_lanczos();
    save("cache", automatic, psnr_of(2.0F));
    expect_lanczos();
    EXPECT_EQ(scores_on_disk("cache"), 4U);
    EXPECT_EQ(list_saved_comparisons(folder / "cache").size(), 2U);
}

// Where that folder cannot be set aside (v2's .replaced a file here), lanczos
// saves to the one its lookups read, and bicubic saves nothing.
TEST_F(ScoresUnderAnotherScaler, AreUsedWhereTheyAreWhenAFolderInTheirWayStays) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    lay("cache", lanczos, psnr_of(3.0F), lanczos);
    touch(folder / "cache" / "v2" / ".replaced", "");
    ComparisonResult another = only(*made.metric_results.frame("ssimulacra2"));
    another.distorted_crop = whole_test.distorted_crop;
    EXPECT_EQ(save("cache", lanczos, another), named("cache", automatic));
    EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);
    EXPECT_EQ(found(load("cache", lanczos)), 2U);
    EXPECT_THROW(save("cache", automatic, psnr_of(2.0F)), std::runtime_error);
    EXPECT_EQ(scores_on_disk("cache"), 3U);
}

// Whose scores a folder holds is not known while its context.json cannot be
// read (a folder in its place here; one another program holds is waited for
// first): nothing is saved or cleared there, nor for lanczos, whose scores it
// may hold. Bicubic's are never in lanczos's folder, which stops none of it.
TEST_F(ScoresUnderAnotherScaler, AreLeftAloneWhileTheirContextCannotBeRead) {
    lay("cache", lanczos, psnr_of(1.0F), automatic);
    const std::filesystem::path context = named("cache", automatic) / "context.json";
    std::filesystem::rename(context, folder / "kept.json");
    std::filesystem::create_directory(context);
    for (const ComparisonRecipe& asked : {automatic, lanczos}) {
        EXPECT_THROW(save("cache", asked, psnr_of(2.0F)), std::runtime_error);
        EXPECT_THROW(clear_metrics(folder / "cache", folder / "s.mp4", folder / "t.mp4", asked, request.metrics),
                     std::runtime_error);
    }
    std::filesystem::remove(context);
    std::filesystem::rename(folder / "kept.json", context);
    EXPECT_EQ(scores_on_disk("cache"), 1U);
    EXPECT_FALSE(load("cache", automatic));
    EXPECT_EQ(first_psnr(load("cache", lanczos)), 1.0F);

    std::filesystem::create_directories(named("other", lanczos) / "context.json");
    EXPECT_EQ(save("other", automatic, psnr_of(2.0F)), named("other", automatic));
}

// A save leaves them too; and where nothing was scaled they answer for both.
TEST_F(ScoresUnderAnotherScaler, AreKeptByASaveAndAnswerForBothWhereNothingWasScaled) {
    lay("cache", lanczos, whole_test, automatic);
    save("cache", automatic, psnr_of(2.0F));
    EXPECT_EQ(found(load("cache", automatic)), 1U);
    EXPECT_EQ(found(load("cache", lanczos)), request.metrics.size());

    ComparisonResult same_size = made;
    same_size.source_crop.reset();  // both 1920x1080
    lay("same", lanczos, same_size, automatic);
    EXPECT_EQ(found(load("same", automatic)), request.metrics.size());
}

// Vship's SSIMULACRA2 in Auto's folder comes before the CPU's in its own (as
// within one folder), the CPU's once asked for again; Auto's CVVDP for
// another display is listed, not once CVVDP is asked for again; and a folder
// of its own whose context this app cannot read has its scores left unread.
TEST_F(SourceOnlyReuse, AutosScoresRankAndListAsOneFolders) {
    save("whole", automatic, whole_test);
    FrameMetricResult cpu_score = *made.metric_results.frame("ssimulacra2");
    cpu_score.provenance = MetricProvenance{"ssimulacra2", "libjxl 0.11", "cpu",
                                            score_identity::libjxl_cpu("ssimulacra2"), cpu_score.provenance.parameters};
    cpu_score.provenance.parameters["color_tags"] = nlohmann::json(score_identity::cpu_colour_tags).dump();
    save("whole", source_only, only(cpu_score));
    const auto ranked = [&](const std::set<std::string>& asked_again) {
        const auto loaded = load("whole", source_only, asked_again);
        const FrameMetricResult* score = loaded ? loaded->first.metric_results.frame("ssimulacra2") : nullptr;
        return score ? score->provenance.compute_backend : std::string();
    };
    EXPECT_EQ(ranked({}), "gpu");
    EXPECT_EQ(ranked({"ssimulacra2"}), "cpu");

    CvvdpSettings other_display = test::cvvdp_from(stored);
    other_display.resize_to_display = !other_display.resize_to_display;
    const AnalysisRequest other_request = analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {},
                                                           other_display, VideoInfo{}, VideoInfo{});
    const auto others = [&](const std::set<std::string>& asked_again) {
        const auto listed = other_cvvdp_scores(folder / "whole", folder / "s.mp4", folder / "t.mp4", source_only,
                                               other_request.metrics, {}, asked_again);
        return listed ? listed->scores.size() : 0U;
    };
    EXPECT_EQ(others({}), 1U);
    EXPECT_EQ(others({"cvvdp"}), 0U);

    save("unreadable", automatic, whole_test);
    FrameMetricResult changed = *made.metric_results.frame("psnr");
    changed.values.front() = 1.0F;
    touch(save("unreadable", source_only, only(changed)) / "context.json", "[]");
    const auto from_auto = load("unreadable", source_only);
    ASSERT_EQ(found(from_auto), request.metrics.size());
    EXPECT_NE(from_auto->first.metric_results.frame("psnr")->values.front(), 1.0F);
}

// Storing a result writes the context.json and score files of metric_cache.json: the same names, the same metadata to
// the byte but for each score's version, which is kept (metric_cache.json has it blank but for VMAF's) and comes back
// with the score. A resolution test's keeps its target, and comes back with it.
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
    for (const char* name : {"stored", "stored_resolution_test"}) {
        SCOPED_TRACE(name);
        const nlohmann::json stored = test::load_reference("metric_cache.json").at(name);
        const test::Folder folder;
        touch(folder / "s.mp4", "s");
        touch(folder / "t.mp4", "t");
        const AnalysisRequest request = test::request_from(stored);
        const ComparisonResult result = test::result_from(stored.at("result"));
        const std::filesystem::path directory = store_result(folder / "cache", folder / "s.mp4", folder / "t.mp4",
                                                             request.recipe, result, stored.at("label"), request.metrics);
        // As in metric_cache.json but for the build that saved it and the black-bar rule, which it does not say
        nlohmann::json context = test::read_json(directory / "context.json");
        EXPECT_EQ(context.value("saved_by", ""), build_stamp());
        EXPECT_EQ(context.value("black_bars_rule", 0), black_bars_rule_version);
        context.erase("saved_by");
        context.erase("black_bars_rule");
        EXPECT_EQ(python_json_compact(context), stored.at("context").get<std::string>());
        std::map<std::string, std::string> files;
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(directory)) {
            if (entry.path().extension() == ".npz") {
                const auto arrays = read_npz(entry.path());
                ASSERT_TRUE(arrays.has_value()) << entry.path();
                files[platform::path_text(entry.path().filename())] =
                    npy_text_value(arrays->at("metadata")).value_or("");
            }
        }
        EXPECT_EQ(nlohmann::json(files), stored.at("files"));
        const auto loaded = load_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe,
                                        request.metrics, request.metric_backends);
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(loaded->first.resample_target, result.resample_target);
        for (const std::string& key : result.metric_results.keys()) {
            EXPECT_EQ(version_of(loaded->first.metric_results, key), version_of(result.metric_results, key)) << key;
        }
    }
}

// A comparison whose reference is no longer where its scores were saved from
// (gone, or another file there now) has the only scores there are: listed as
// such. One touched since (the same bytes, another time) is still there,
// known by its sampled hash as the lookup knows it.
TEST(MetricCache, AComparisonsReferenceIsFoundWhereItWasSavedFrom) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    std::map<std::string, std::filesystem::path> saved;
    const auto move_time = [](const std::filesystem::path& file, int hours) {
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::hours(hours));
    };
    for (const std::string name : {"here", "gone", "touched", "replaced"}) {
        saved[name] = scores.save("t.mp4", name + ".mp4", name);
        if (name == "here") {
            move_time(folder / "t.mp4", 1);  // written again since
        }
    }
    std::filesystem::remove(folder / "gone.mp4");
    touch(folder / "replaced.mp4", "another file, of another size");
    move_time(folder / "touched.mp4", -1);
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
    const std::filesystem::path stray = cache / "v2" / "no comparison";
    std::filesystem::create_directories(stray);
    touch(stray / "psnr_1.npz", "scores of no comparison");
    touch(cache / "v2" / ".deleted", "no folder to move them to, until it is gone");
    const ClearedResults cleared = clear_saved_results(cache);
    EXPECT_EQ(cleared.removed, 4);
    EXPECT_TRUE(cleared.failed.empty());
    EXPECT_FALSE(std::filesystem::exists(stray));
    EXPECT_TRUE(list_saved_comparisons(cache).empty());
}

// Settings > Saved Results' date range: the comparisons last saved in it are
// deleted, those whose reference is gone too, and one whose context.json
// this app can't read, as Settings counted it (#246's review: counted, then
// left); newer ones left.
TEST(MetricCache, ComparisonsSavedInARangeAreDeletedThoseWithoutTheirReferenceToo) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    std::map<std::string, std::filesystem::path> saved;
    for (const std::string name : {"old", "old_gone", "old_unreadable", "new"}) {
        saved[name] = scores.save("t.mp4", name + ".mp4", name);
    }
    std::filesystem::remove(folder / "old_gone.mp4");
    touch(saved["old_unreadable"] / "context.json", "{");
    for (const char* name : {"old", "old_gone", "old_unreadable"}) {  // saved 40 days ago
        for (const auto& entry : std::filesystem::directory_iterator(saved[name])) {
            std::filesystem::last_write_time(entry.path(),
                                             std::filesystem::last_write_time(entry.path()) - std::chrono::days(40));
        }
    }
    // The count Settings shows has each comparison's time and size.
    const CacheSummary summary = cache_summary(cache);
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
    EXPECT_FALSE(std::filesystem::exists(saved["old"]));
    EXPECT_FALSE(std::filesystem::exists(saved["old_gone"]));
    EXPECT_FALSE(std::filesystem::exists(saved["old_unreadable"]));
    EXPECT_TRUE(std::filesystem::exists(saved["new"] / "context.json"));
}

// identity.json, which a lookup writes into a comparison saved long ago, is
// no save: the comparison keeps its time (its place in the list, and in
// Settings' date range).
TEST(MetricCache, AComparisonsIdentityRecordDoesNotDateIt) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path newer = scores.save("t.mp4");
    const std::filesystem::path older = scores.save("u.mp4");
    for (const auto& entry : std::filesystem::directory_iterator(newer)) {
        std::filesystem::last_write_time(entry.path(), std::filesystem::last_write_time(entry.path()) +
                                                           std::chrono::minutes(1));
    }
    ASSERT_TRUE(std::filesystem::exists(older / "identity.json"));
    std::filesystem::last_write_time(older / "identity.json",
                                     std::filesystem::last_write_time(older / "identity.json") + std::chrono::hours(1));
    saved_index::changed(older);

    const std::vector<SavedComparison> list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 2U);
    EXPECT_EQ(list[0].folder, newer);
    EXPECT_LT(list[1].saved, list[0].saved);
    const CacheSummary summary = cache_summary(cache);
    ASSERT_EQ(summary.saved.size(), 2U);
    EXPECT_EQ(summary.saved.front().folder, newer);
}

// The saved results browsed (saved_results.h): every comparison listed,
// newest first, with its label, files and score files by metric; read back
// without a request (a metric's newest file, or the one chosen; an
// unreadable one passed over for the next); and deleted, only a folder of
// its own under the cache's v2 folder.
TEST(MetricCache, SavedComparisonsAreListedReadAndDeleted) {
    const test::SavedScores scores({"vmaf", "cvvdp"});  // one scored by frame, one by second
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const ComparisonResult& result = scores.result;
    const std::filesystem::path first = scores.save("t.mp4", "s.mp4", "t");
    const std::filesystem::path second = scores.save("u.mp4", "s.mp4", "u");
    // The first comparison newest: its files a minute later.
    for (const auto& entry : std::filesystem::directory_iterator(first)) {
        std::filesystem::last_write_time(entry.path(), std::filesystem::last_write_time(entry.path()) +
                                                           std::chrono::minutes(1));
    }

    std::vector<SavedComparison> list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 2U);
    EXPECT_EQ(list[0].folder, first);
    EXPECT_EQ(list[0].label, "t");
    EXPECT_EQ(list[1].label, "u");
    EXPECT_EQ(list[0].distorted, folder / "t.mp4");
    EXPECT_EQ(list[0].source, folder / "s.mp4");
    EXPECT_GT(list[0].bytes, 0U);
    EXPECT_EQ(list[0].keys(), (std::vector<std::string>{"vmaf", "cvvdp"}));  // in the app's order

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
    const std::filesystem::path broken = first / "vmaf_ffff.npz";
    touch(broken, "not a score");
    std::filesystem::last_write_time(broken, std::filesystem::last_write_time(broken) + std::chrono::minutes(5));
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
    EXPECT_TRUE(std::filesystem::exists(folder / "s.mp4"));
    // v2's .deleted a link someone made (a symlink, or on Windows a junction):
    // refused, and the folder it points to left alone (clearing the old
    // leftovers in it emptied that folder). Where links can be made: Windows
    // makes symlinks only with Developer Mode or as admin.
    {
        const std::filesystem::path aside = cache / "v2" / ".deleted";
        const std::filesystem::path pointed = folder / "pointed";
        std::filesystem::create_directories(pointed);
        touch(pointed / "keep.txt", "keep");
        std::filesystem::remove_all(aside);
        std::error_code no_link;
        std::filesystem::create_directory_symlink(pointed, aside, no_link);
        if (!no_link) {
            EXPECT_FALSE(delete_saved_comparisons(cache, {list[1]}).front());
            EXPECT_TRUE(std::filesystem::exists(pointed / "keep.txt"));
            EXPECT_TRUE(std::filesystem::exists(second / "context.json"));
            std::filesystem::remove(aside);  // the link, not what it points to
        }
    }
#ifdef _WIN32
    // A comparison one of whose files is open, without leave to delete it
    // (the tab's details reader, a lookup, an antivirus): nothing of it is
    // deleted, and it is still listed, to be deleted again. Deleted file by
    // file, its context.json went first, and the half left was listed by
    // nothing and deletable by nothing.
    {
        const std::filesystem::path held = list[1].scores.front().file;
        std::FILE* open = _wfsopen(held.c_str(), L"rb", _SH_DENYNO);
        ASSERT_NE(open, nullptr);
        EXPECT_FALSE(delete_saved_comparisons(cache, {list[1]}).front());
        EXPECT_TRUE(std::filesystem::exists(second / "context.json"));
        EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
        std::fclose(open);
    }
    // A leftover of the same comparison in .deleted, one of its files still
    // open, does not block deleting it (#221's review: its name was taken).
    const std::filesystem::path leftover = cache / "v2" / ".deleted" / second.filename();
    std::filesystem::create_directories(leftover);
    touch(leftover / "vmaf_0.npz", "held");
    std::FILE* still_open = _wfsopen((leftover / "vmaf_0.npz").c_str(), L"rb", _SH_DENYNO);
    ASSERT_NE(still_open, nullptr);
#endif
    EXPECT_TRUE(delete_saved_comparisons(cache, {list[1]}).front());
    EXPECT_FALSE(std::filesystem::exists(second));
#ifdef _WIN32
    std::fclose(still_open);
#endif
    list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 1U);
    EXPECT_EQ(list[0].label, "t");
}

// A metric's saved files are loaded in one order (load_saved_comparison and
// the audit's cards): the one chosen first, then the others as listed (the
// newest first). A chosen file that is not listed is not tried.
TEST(MetricCache, AMetricsSavedFilesAreLoadedTheChosenOneFirst) {
    SavedComparison comparison;
    comparison.scores = {{"v2/c/vmaf_3.npz", "vmaf", {}, 0},
                         {"v2/c/psnr_1.npz", "psnr", {}, 0},
                         {"v2/c/vmaf_2.npz", "vmaf", {}, 0},
                         {"v2/c/vmaf_1.npz", "vmaf", {}, 0}};
    const auto order = [&comparison](const std::map<std::string, std::filesystem::path>& chosen) {
        std::vector<std::filesystem::path> files;
        for (const SavedScoreFile* file : score_files_in_load_order(comparison, "vmaf", chosen)) {
            files.push_back(file->file);
        }
        return files;
    };
    using Files = std::vector<std::filesystem::path>;
    EXPECT_EQ(order({}), (Files{"v2/c/vmaf_3.npz", "v2/c/vmaf_2.npz", "v2/c/vmaf_1.npz"}));
    EXPECT_EQ(order({{"vmaf", "v2/c/vmaf_2.npz"}}), (Files{"v2/c/vmaf_2.npz", "v2/c/vmaf_3.npz", "v2/c/vmaf_1.npz"}));
    EXPECT_EQ(order({{"vmaf", "v2/c/vmaf_9.npz"}}), (Files{"v2/c/vmaf_3.npz", "v2/c/vmaf_2.npz", "v2/c/vmaf_1.npz"}));
    EXPECT_EQ(order({{"psnr", "v2/c/vmaf_1.npz"}}), (Files{"v2/c/vmaf_3.npz", "v2/c/vmaf_2.npz", "v2/c/vmaf_1.npz"}));
}

// #205: the Saved Results tab lists the saved comparisons each time it is
// shown; a listing nobody waited for any more (a newer one, or the window
// closing, which waited for it) still read every folder, minutes on a slow
// share. With the index (saved_index.h) only its first reading reads every
// folder: asked to stop, it ends at the next folder, and the next listing
// goes on from there.
TEST(MetricCache, AFirstReadingOfTheSavedComparisonsStopsWhenAsked) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    scores.save("c.mp4");
    ASSERT_FALSE(std::filesystem::exists(saved_index::file(cache)));  // none made by saving
    int asked = 0;
    EXPECT_TRUE(list_saved_comparisons(cache, [&asked] { return ++asked > 1; }).empty());
    EXPECT_EQ(list_saved_comparisons(cache).size(), 3U);
    asked = 0;
    EXPECT_EQ(list_saved_comparisons(cache, [&asked] { return ++asked > 1; }, ReferenceCheck::later).size(), 3U);
    EXPECT_EQ(asked, 0);  // nothing to read: nothing asked
}

// The Saved Results tab's listing: shown before its references are looked
// for (on a share, a cold start took seconds), then each reference looked
// for once, the comparisons of one gone marked; asked to stop, nothing.
TEST(MetricCache, SavedComparisonsReferencesAreLookedForAfterTheListing) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    scores.save("c.mp4", "r.mp4");
    std::filesystem::remove(folder / "s.mp4");
    const std::vector<SavedComparison> later = list_saved_comparisons(cache, {}, ReferenceCheck::later);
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
    const std::vector<SavedComparison> now = list_saved_comparisons(cache);
    ASSERT_EQ(now.size(), 3U);
    for (std::size_t i = 0; i < now.size(); ++i) {
        EXPECT_TRUE(now[i].reference_checked);
        EXPECT_EQ(now[i].reference_found, now[i].source.filename() == "r.mp4");
    }
    EXPECT_EQ(references_found(now), std::vector<bool>({now[0].reference_found, now[1].reference_found,
                                                        now[2].reference_found}));  // kept, not looked for again
}

// The index (saved_index.h) holds what the folders hold: a comparison
// another program saves or deletes (an older version, a folder copied or
// deleted by hand) is found or dropped at the next listing.
TEST(MetricCache, TheSavedResultsIndexFollowsTheFolders) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::vector<std::filesystem::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    const auto labels = [&cache] {
        std::set<std::string> found;
        for (const SavedComparison& comparison : list_saved_comparisons(cache)) {
            found.insert(comparison.label + ":" + std::to_string(comparison.scores.size()));
        }
        return found;
    };
    EXPECT_EQ(labels(), (std::set<std::string>{"a.mp4:1", "b.mp4:1"}));
    ASSERT_TRUE(std::filesystem::exists(saved_index::file(cache)));

    // Saved by this app after the index was made: in it at once.
    scores.save("c.mp4");
    EXPECT_EQ(labels().size(), 3U);

    // Copied in and deleted by hand.
    const std::filesystem::path copy = cache / "v2" / "copied";
    std::filesystem::copy(saved[0], copy);
    std::filesystem::remove_all(saved[1]);
    EXPECT_EQ(labels(), (std::set<std::string>{"a.mp4:1", "c.mp4:1"}));
    EXPECT_EQ(list_saved_comparisons(cache).size(), 3U);  // a.mp4 twice: its copy
}

// The index lists a YUV metric's planes as the folders do: its Y from its
// plain metric's file (PSNR YUV's Y is PSNR's, with the scores as
// calculated that let PSNR YUV skip the luma), counted once; a Y file of its
// own, saved before, while it is there; and, once a save files the Y as
// PSNR and removes that old file, the index follows without a Rebuild.
TEST(MetricCache, TheSavedResultsIndexListsAYuvMetricsPlanes) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const AnalysisRequest request = test::request_from(stored);
    ComparisonResult result = test::result_from(stored.at("result"));
    const FrameMetricResult psnr = *result.metric_results.frame("psnr");
    const MetricRequestSpec psnr_spec = *request.metric("psnr");
    result.metric_results = MetricResultSet();
    std::vector<MetricRequestSpec> specs;
    for (const char* key : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}) {
        FrameMetricResult plane = psnr;
        plane.key = key;
        if (plane.key == "psnr_yuv_y") {
            plane.exact.assign(plane.values.begin(), plane.values.end());
        }
        result.metric_results.add(plane);
        MetricRequestSpec spec = psnr_spec;
        spec.key = key;
        specs.push_back(spec);
    }
    const std::filesystem::path cache = folder / "cache";
    const std::filesystem::path directory =
        store_result(cache, folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", specs);
    const std::filesystem::path psnr_file = metric_path(directory, psnr_spec);
    const std::filesystem::path own_y_file =
        directory / ("psnr_yuv_y_" + metric_identity_hash(specs.front()) + ".npz");
    // key -> the file it is read from, and its bytes as counted
    const auto listed = [&cache] {
        const std::vector<SavedComparison> list = list_saved_comparisons(cache);
        std::map<std::string, std::pair<std::filesystem::path, std::uintmax_t>> keys;
        for (const SavedScoreFile& score : list.at(0).scores) {
            EXPECT_TRUE(keys.emplace(score.key, std::pair(score.file, score.bytes)).second) << score.key;
        }
        return keys;
    };

    auto keys = listed();
    ASSERT_TRUE(std::filesystem::exists(saved_index::file(cache)));
    EXPECT_EQ(keys.size(), 4U);  // psnr, and the three planes
    EXPECT_EQ(keys.at("psnr").first, psnr_file);
    EXPECT_EQ(keys.at("psnr_yuv_y").first, psnr_file);
    EXPECT_EQ(keys.at("psnr_yuv_y").second, 0U);  // its bytes are PSNR's
    EXPECT_TRUE(keys.contains("psnr_yuv_u") && keys.contains("psnr_yuv_v"));

    // A Y saved in a file of its own, by a version before: read in by a Rebuild, listed from that file.
    std::filesystem::copy_file(psnr_file, own_y_file);
    ASSERT_TRUE(saved_index::rebuild(cache).has_value());
    keys = listed();
    EXPECT_EQ(keys.at("psnr_yuv_y").first, own_y_file);

    // Saved again: the Y filed as PSNR, its old file removed, and the index told.
    store_result(cache, folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", {specs.front()});
    EXPECT_FALSE(std::filesystem::exists(own_y_file));
    keys = listed();
    EXPECT_EQ(keys.size(), 4U);
    EXPECT_EQ(keys.at("psnr_yuv_y").first, psnr_file);
}

// #286, after its merge (the maintainer's repro): a change saved while a
// listing or a Rebuild reads the folders was lost from the index for good.
// The listing wrote its older reading of the folder after the change had
// written its own. The change is made from `stopped`, which the reading asks
// between folders: after the first folder is read, before the second.
void change_during_reading(bool first_listing) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    const MetricRequestSpec psnr = *scores.request.metric("psnr");
    int calls = 0;
    const auto stopped = [&] {
        if (++calls == 2) {
            for (const char* name : {"a.mp4", "b.mp4"}) {
                clear_metrics(cache, folder / "s.mp4", folder / name, scores.request.recipe, {psnr});
            }
        }
        return false;
    };
    if (first_listing) {
        test::remove_index(cache);
        ASSERT_TRUE(saved_index::comparisons(cache, stopped).has_value());
    } else {
        ASSERT_TRUE(saved_index::rebuild(cache, stopped).has_value());
    }
    for (const SavedComparison& comparison : list_saved_comparisons(cache)) {
        const std::vector<std::string> keys = comparison.keys();
        EXPECT_EQ(std::count(keys.begin(), keys.end(), "psnr"), 0) << comparison.label << " still lists PSNR";
    }
}

TEST(MetricCache, AChangeDuringARebuildIsKept) { change_during_reading(false); }
TEST(MetricCache, AChangeDuringAFirstListingIsKept) { change_during_reading(true); }

// #287's review: every comparison keeps a row of its changes, so a listing
// loads only the folders with a change going on and takes each other
// folder's stamp as it reads it; a Delete forgets the row. A comparison read
// by a first listing and then deleted (the Delete told) came back from that
// listing's older reading: no row before, none after, the stamps the same.
// The listing does not write a folder gone by then.
TEST(MetricCache, ADeleteDuringAFirstListingLeavesNoGhost) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    std::vector<SavedComparison> listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 2U);
    // The first read (folders are read in name order).
    std::sort(listed.begin(), listed.end(), [](const auto& a, const auto& b) { return a.folder < b.folder; });
    test::remove_index(cache);
    int calls = 0;
    const auto stopped = [&] {
        if (++calls == 2) {  // the first folder read, the second not yet
            EXPECT_EQ(delete_saved_comparisons(cache, {listed.front()}), std::vector<bool>{true});
        }
        return false;
    };
    // That listing's own answer: the next one drops a ghost anyway.
    const std::optional<std::vector<IndexedComparison>> after = saved_index::comparisons(cache, stopped);
    ASSERT_TRUE(after.has_value());
    ASSERT_EQ(after->size(), 1U);
    EXPECT_EQ(after->front().name, platform::path_text(listed.back().folder.filename()));
}

// The same crash variant: a listing that read a folder while it was being
// saved cleared its mark, so a save that went on and then ended before
// telling the index (a crash) left the half-saved row for good. The mark
// stays until the save tells the index.
TEST(MetricCache, AListingDuringASaveKeepsItsMark) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("a.mp4");
    const std::vector<SavedComparison> before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 1U);
    const std::size_t score_files = before.front().scores.size();
    const std::filesystem::path a_score = before.front().scores.front().file;

    saved_index::changing(saved);  // a save begins
    std::filesystem::copy_file(a_score, saved / "vmaf_0001.npz");
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files + 1);  // read half-saved
    std::filesystem::copy_file(a_score, saved / "vmaf_0002.npz");  // goes on, then the process ends
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files + 2);
}

// #286's bug check: a cache reached both through its local path and over
// the network lost changes, each open switching the index's journal
// between a write-ahead log (local) and a rollback journal (network):
// "database is locked" and I/O errors. It is a rollback journal wherever it
// is used from, and one an earlier build made with a write-ahead log is
// changed to one where it is opened locally (over the network, the folders
// are read instead). The file's header says which (bytes 18 and 19: 1, a
// rollback journal; 2, a write-ahead log).
TEST(MetricCache, TheSavedResultsIndexKeepsOneJournal) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const auto journal = [&cache] {
        std::ifstream file(saved_index::file(cache), std::ios::binary);
        char header[20] = {};
        file.read(header, sizeof header);
        return std::pair<int, int>(header[18], header[19]);
    };
    EXPECT_EQ(journal(), std::pair(1, 1));
    EXPECT_FALSE(std::filesystem::exists(saved_index::file(cache).string() + "-wal"));

    {  // As an earlier build left it.
        std::fstream file(saved_index::file(cache), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(18);
        file.write("\x02\x02", 2);
    }
    EXPECT_EQ(list_saved_comparisons(cache).size(), 1U);
    EXPECT_EQ(journal(), std::pair(1, 1));
}

#ifdef _WIN32
// #286's bug check: one listing that could not open v2 (access denied, a
// share dropping out) took every comparison for deleted and dropped them all
// from the index, which then read every folder again at the next listing. It
// keeps the index as it is, as for a listing cut short.
TEST(MetricCache, AListingThatCannotOpenTheFolderKeepsTheIndex) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    const std::filesystem::path v2 = cache / "v2";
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
    std::filesystem::directory_iterator{v2, unlisted};
    const std::optional<std::vector<IndexedComparison>> while_denied = saved_index::comparisons(cache);
    // Settings' Delete of them all: none could be listed, so none's bitrate goes.
    std::filesystem::create_directories(bitrate_store_folder(cache));
    clear_saved_results(cache);
    ASSERT_TRUE(set_access(L"D:P(A;OICI;FA;;;WD)"));
    EXPECT_TRUE(std::filesystem::exists(bitrate_store_folder(cache)));
    EXPECT_TRUE(unlisted);
    ASSERT_TRUE(while_denied.has_value());
    EXPECT_EQ(while_denied->size(), 2U);
    EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
}
#endif

// #286's bug check: damage inside the index file (its header whole, a table
// page overwritten) was found only by a later read or write, which logged it,
// so every listing read the folders from then on, and Rebuild failed on it
// too. Damage found by any statement now deletes the file, which is made
// again from the folders: so too where the header is gone with the rest.
TEST(MetricCache, ADamagedSavedResultsIndexIsMadeAgain) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    // Overwritten from byte `kept` on: 4096, past the first page (the header and the schema).
    const auto damage = [&cache](std::streamoff kept) {
        const auto size = static_cast<std::streamoff>(std::filesystem::file_size(saved_index::file(cache)));
        ASSERT_GT(size, 4096);
        std::fstream file(saved_index::file(cache), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(kept);
        const std::string junk(static_cast<std::size_t>(size - kept), 'x');
        file.write(junk.data(), static_cast<std::streamsize>(junk.size()));
    };
    for (const std::streamoff kept : {4096, 0}) {
        SCOPED_TRACE(kept);
        damage(kept);
        const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache);
        ASSERT_TRUE(listed.has_value());
        EXPECT_EQ(listed->size(), 2U);
        damage(kept);
        EXPECT_EQ(cache_summary(cache).comparisons, 2);
        damage(kept);
        EXPECT_EQ(saved_index::rebuild(cache), 2);
        EXPECT_EQ(saved_index::comparisons(cache)->size(), 2U);
    }
}

#ifdef _WIN32
// #286's bug check: a file that could not be read once (an antivirus scan, a
// backup, OneDrive holding it) left its comparison out of the index for good
// (context.json), or its reference unknown (identity.json), so that any file
// at that path was "found". A folder with a file there but not read is read
// again at the next listing instead.
TEST(MetricCache, AFileHeldOpenIsReadAgainLater) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::vector<std::filesystem::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    const auto held_during_rebuild = [&cache](const std::filesystem::path& file) {
        // Opened sharing nothing, as a scan or a backup can.
        int held = -1;
        EXPECT_EQ(_wsopen_s(&held, file.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
        const std::optional<int> read = saved_index::rebuild(cache);
        _close(held);
        return read;
    };
    EXPECT_EQ(held_during_rebuild(saved[0] / "context.json"), 1);
    EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);

    held_during_rebuild(saved[0] / "identity.json");
    const std::optional<std::vector<IndexedComparison>> indexed = saved_index::comparisons(cache);
    ASSERT_TRUE(indexed.has_value());
    ASSERT_EQ(indexed->size(), 2U);
    for (const IndexedComparison& comparison : *indexed) {
        EXPECT_FALSE(comparison.source_identity.empty()) << comparison.label;
    }
}

// The same where a change tells the index (changed()): PSNR's score removed
// while context.json is held, the row stays as it was (not dropped as
// unreadable), and is read again once the file is free.
TEST(MetricCache, AFileHeldOpenDuringAChangeIsReadAgainLater) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, (saved / "context.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    {
        const saved_index::Change change(saved);
        std::filesystem::remove(saved / ("psnr_" + metric_identity_hash(*scores.request.metric("psnr")) + ".npz"));
    }
    const std::size_t listed_while_held = list_saved_comparisons(cache).size();
    _close(held);
    EXPECT_EQ(listed_while_held, 1U);
    const std::vector<SavedComparison> listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 1U);
    const std::vector<std::string> keys = listed.front().keys();
    EXPECT_EQ(std::count(keys.begin(), keys.end(), "psnr"), 0);
}

// A change the index could not take (its marker: every folder read at the
// next listing), that listing made while a file of the folder was held
// open: the folder was not written, the marker went, and its row stayed as
// it was before the change for good. It is marked instead, and read again.
TEST(MetricCache, AFolderHeldDuringAReadingOfEveryFolderIsReadAgain) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    test::edit_json(saved / "identity.json",
                    [](nlohmann::json& identity) { identity["source"]["path"] = "Y:/elsewhere/s.mp4"; });
    touch(cache / "saved_results.stale", "");  // as a change the index could not take leaves it
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, (saved / "context.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    const bool listed_while_held = saved_index::comparisons(cache).has_value();
    _close(held);
    EXPECT_TRUE(listed_while_held);
    const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed.has_value());
    ASSERT_EQ(listed->size(), 1U);
    EXPECT_EQ(listed->front().source_identity, "Y:/elsewhere/s.mp4");
}
#endif

// A listing stopped while it read every folder for a change the index could
// not take leaves its reading marker: the next listing reads every folder
// and removes it (and the fixed name of before). Two listings once shared
// one name, and each removed the marker the other was reading for.
TEST(MetricCache, AStoppedListingsReadingMarkerIsReadForAndRemoved) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    test::edit_json(saved / "identity.json",  // a change the index was not told of
                    [](nlohmann::json& identity) { identity["source"]["path"] = "Y:/elsewhere/s.mp4"; });
    touch(cache / "saved_results.stale.reading.1-2", "");
    touch(cache / "saved_results.stale.reading", "");
    const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed.has_value());
    ASSERT_EQ(listed->size(), 1U);
    EXPECT_EQ(listed->front().source_identity, "Y:/elsewhere/s.mp4");
    EXPECT_FALSE(std::filesystem::exists(cache / "saved_results.stale.reading.1-2"));
    EXPECT_FALSE(std::filesystem::exists(cache / "saved_results.stale.reading"));
}

// The other half: a listing stopped before it read every folder for the
// marker keeps it (under its reading marker's name), and only a listing that
// reads them all removes it.
TEST(MetricCache, AStoppedListingKeepsTheMarkerItReadFor) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const auto markers = [&cache] {
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(cache)) {
            if (const std::string name = entry.path().filename().string(); name.starts_with("saved_results.stale")) {
                names.push_back(name);
            }
        }
        return names;
    };
    touch(cache / "saved_results.stale", "");
    EXPECT_FALSE(saved_index::comparisons(cache, [] { return true; }).has_value());
    const std::vector<std::string> kept = markers();
    ASSERT_EQ(kept.size(), 1U);
    EXPECT_TRUE(kept.front().starts_with("saved_results.stale.reading."));
    ASSERT_TRUE(saved_index::comparisons(cache).has_value());
    EXPECT_TRUE(markers().empty());
}

#ifdef _WIN32
// An independent pass over the fixes above: a change made while the index
// file could not be written (read-only, held open by a backup, the disk
// full) was lost from it for good: changing() and changed() only logged.
// Such a change now leaves a marker beside the index, and the next listing
// that can use it reads every folder; a read-only index is not used (the
// folders are read).
TEST(MetricCache, AChangeTheIndexCannotTakeIsReadLater) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(list_saved_comparisons(cache).size(), 1U);
    const std::filesystem::path index = saved_index::file(cache);
    const auto lists_psnr = [&cache] {
        const std::vector<SavedComparison> list = list_saved_comparisons(cache);
        const std::vector<std::string> keys = list.empty() ? std::vector<std::string>{} : list.front().keys();
        return std::count(keys.begin(), keys.end(), "psnr") > 0;
    };
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_READONLY));
    clear_metrics(cache, folder / "s.mp4", folder / "a.mp4", scores.request.recipe, {*scores.request.metric("psnr")});
    EXPECT_FALSE(lists_psnr()) << "while the index file is read-only";
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_NORMAL));
    EXPECT_FALSE(lists_psnr()) << "once it can be written again";
    EXPECT_FALSE(std::filesystem::exists(cache / "saved_results.stale"));
}
#endif

#ifdef _WIN32
// Settings' Delete of every saved result (clear_saved_results) deletes each
// whole or not at all: one with a file held open stays, listed, with its
// files' bitrate (#134), and is counted. Deleted file by file, its
// context.json went and what was left was listed by nothing; and the index
// told nothing listed one that was gone. One gone already is not counted.
TEST(MetricCache, ADeleteAllLeavesOneInUseWholeAndSaysSo) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::vector<std::filesystem::path> saved{scores.save("a.mp4"), scores.save("b.mp4")};
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    SavedBitrate bitrate;
    bitrate.data = bitrate_data(folder / "a.mp4", {0.0}, {1 / 24.0}, {1000}, {true});
    const std::string hash_a = saved_content_hash(saved[0], false);
    const std::string hash_b = saved_content_hash(saved[1], false);
    for (const auto& [hash, name] : {std::pair(hash_a, "a.mp4"), std::pair(hash_b, "b.mp4")}) {
        bitrate.info.path = folder / name;
        save_bitrate(cache, hash, bitrate);
    }
    std::filesystem::path last;  // the last of a's files by name, after its context.json
    std::ptrdiff_t files = 0;
    for (const auto& file : std::filesystem::directory_iterator(saved[0])) {
        last = (std::max)(last, file.path());
        ++files;
    }
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, last.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    const ClearedResults cleared = clear_saved_results(cache);
    _close(held);
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_EQ(cleared.failed.size(), 1U);
    EXPECT_FALSE(std::filesystem::exists(saved[1]));
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(saved[0]), {}), files);
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    const std::vector<SavedComparison> listed = list_saved_comparisons(cache);
    ASSERT_EQ(listed.size(), 1U);
    EXPECT_EQ(listed.front().folder.filename(), saved[0].filename());

    // Its identity.json held: which bitrate is its files' cannot be told, so none goes.
    ASSERT_EQ(_wsopen_s(&held, (saved[0] / "identity.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    EXPECT_EQ(clear_saved_results(cache).failed.size(), 1U);
    _close(held);
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));

    SavedComparison gone;
    gone.folder = saved[1];
    const ClearedResults again = delete_and_count(cache, {listed.front(), gone});
    EXPECT_EQ(again.removed, 1);
    EXPECT_TRUE(again.failed.empty());
    // On a drive that went away, nothing is known to be gone.
    const std::filesystem::path unplugged = folder / "unplugged";
    gone.folder = unplugged / "v2" / saved[1].filename();
    EXPECT_EQ(delete_and_count(unplugged, {gone}).failed.size(), 1U);
}
#endif

#ifdef _WIN32
// The independent pass: v2 behind a junction whose target was away for one
// listing (an unplugged drive) was taken for "nothing saved", and the index
// was emptied, to read every folder again once it was back. Only a v2 that
// is not there at all empties it.
TEST(MetricCache, AJunctionAwayForOneListingKeepsTheIndex) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    const std::filesystem::path target = folder / "elsewhere";
    std::filesystem::rename(cache / "v2", target);
    const std::string link =
        "cmd /c mklink /J \"" + (cache / "v2").string() + "\" \"" + target.string() + "\" >nul";
    ASSERT_EQ(std::system(link.c_str()), 0);
    ASSERT_EQ(list_saved_comparisons(cache).size(), 2U);
    std::filesystem::rename(target, folder / "away");
    EXPECT_TRUE(list_saved_comparisons(cache).empty());  // nothing there to open meanwhile
    std::filesystem::rename(folder / "away", target);
    int read = 0;
    const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache, [&read] {
        ++read;
        return false;
    });
    std::filesystem::remove(cache / "v2");  // the link only
    ASSERT_TRUE(listed.has_value());
    EXPECT_EQ(listed->size(), 2U);
    EXPECT_EQ(read, 0) << "folders read again: the index was emptied";
}
#endif

// The independent pass: Settings' count, the first reading of the index
// for it (minutes, for a large cache on a share), could not be stopped, so
// the app went on running hidden after its window closed until it ended.
// Asked to stop, it reads no further and counts nothing (not falling back to
// walking every folder); the next count goes on from what was read.
TEST(MetricCache, SettingsCountStopsWhenAsked) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    int asked = 0;
    const CacheSummary stopped = cache_summary(cache, [&asked] {
        ++asked;
        return true;
    });
    EXPECT_GE(asked, 1);
    EXPECT_EQ(stopped.comparisons, 0);
    EXPECT_TRUE(stopped.saved.empty());
    EXPECT_EQ(cache_summary(cache).comparisons, 2);
}

// A Delete of many tells the index once for them all (one transaction, not
// one each: 25 ms a comparison on a VM runner's disk); what it lists after
// is what is left, read from the index.
TEST(MetricCache, ManySavedComparisonsAreDeletedAtOnce) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("a.mp4");
    scores.save("b.mp4");
    scores.save("c.mp4");
    std::vector<SavedComparison> list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 3U);
    ASSERT_TRUE(std::filesystem::exists(saved_index::file(cache)));
    SavedComparison outside;
    outside.folder = folder / "elsewhere";  // not one of v2's: refused, the rest deleted
    const std::vector<bool> gone = delete_saved_comparisons(cache, {list[0], outside, list[2]});
    EXPECT_EQ(gone, std::vector<bool>({true, false, true}));
    const std::optional<std::vector<IndexedComparison>> indexed = saved_index::comparisons(cache);
    ASSERT_TRUE(indexed.has_value());
    ASSERT_EQ(indexed->size(), 1U);
    EXPECT_EQ(indexed->front().name, platform::path_text(list[1].folder.filename()));
    EXPECT_EQ(list_saved_comparisons(cache).size(), 1U);
}

// Rebuild reads every folder again, with what another program changed inside
// one; a Delete of all leaves none.
TEST(MetricCache, ARebuiltIndexHasWhatWasChangedByHand) {
    const test::SavedScores scores({"vmaf", "psnr"});
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("a.mp4");
    const std::size_t score_files = list_saved_comparisons(cache).front().scores.size();

    // Changed inside by hand: seen once the index is made again.
    std::filesystem::remove(list_saved_comparisons(cache).front().scores.front().file);
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files);
    EXPECT_EQ(saved_index::rebuild(cache), 1);
    EXPECT_EQ(list_saved_comparisons(cache).front().scores.size(), score_files - 1);

    // All of it deleted: listed as none.
    EXPECT_EQ(clear_saved_results(cache).removed, 1);
    EXPECT_TRUE(list_saved_comparisons(cache).empty());
    EXPECT_EQ(cache_summary(cache).comparisons, 0);
    EXPECT_FALSE(std::filesystem::exists(saved));
}

// A file is known by its content where its path changed: the sampled hash
// reads the size and samples of the file (the same bytes anywhere give the
// same hash; a changed byte in a sample, another), and the pictures a video
// fingerprint decodes are mid-frame times a sixth of the length apart.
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
    const std::vector<double> times = fingerprint_times(8.0, 24.0);
    ASSERT_EQ(times.size(), 5U);
    EXPECT_DOUBLE_EQ(times[0], 32.5 / 24.0);
    EXPECT_DOUBLE_EQ(times[4], 160.5 / 24.0);
    EXPECT_EQ(fingerprint_times(7.999, 24.003), times);
    EXPECT_TRUE(fingerprint_times(8.0, 0.0).empty());
}

// The saved scores of files whose paths changed: a renamed or copied test
// video or reference (their sampled hashes). The result has the files'
// paths as they are now, its videos' details too (Video Compare decodes
// those, and a run file exported from the row keeps them).
TEST(MetricCache, ScoresFollowRenamedAndRemuxedFiles) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.result.source_info.path = folder / "s.mkv";
    scores.result.distorted_info.path = folder / "t.mkv";
    int fingerprinted = 0;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&fingerprinted](const std::filesystem::path& file,
                                             const CancelToken&) -> std::optional<std::string> {
        ++fingerprinted;
        // The remux holds the reference's stream; the other video another.
        const std::string name = platform::path_text(file.filename());
        return name == "other.mp4" ? std::string("another stream") : std::string("the reference's stream");
    });
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    EXPECT_TRUE(std::filesystem::exists(saved / "identity.json"));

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
    std::filesystem::remove(saved / "identity.json");
    ASSERT_TRUE(scores.load("t.mkv", "s.mkv"));
    EXPECT_FALSE(std::filesystem::exists(saved / "identity.json"));
    record_saved_files(cache, folder / "s.mkv", folder / "t.mkv", scores.request.recipe);
    EXPECT_TRUE(std::filesystem::exists(saved / "identity.json"));
}

// A remuxed reference keeps its scores by its video fingerprint (asked only
// once the test video matched), then its whole stream, recorded after the
// save; another reference is not taken for it, nor one with the same five
// pictures and another stream (a master exported again with a few frames
// changed: it took the first one's scores). A reference found by its stream
// for one comparison is so for every comparison of it: a master moved once
// is not read whole again for each.
TEST(MetricCache, ARemuxedReferenceIsKnownByItsWholeStream) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    int fingerprinted = 0;
    std::map<std::string, int> reads;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&fingerprinted](const std::filesystem::path& file,
                                             const CancelToken&) -> std::optional<std::string> {
        ++fingerprinted;
        // The remux holds the reference's stream; the other video another.
        const std::string name = platform::path_text(file.filename());
        return name == "other.mp4" ? std::string("another stream") : std::string("the reference's stream");
    });
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");

    // A remuxed reference: other bytes, the same stream. Not by its five
    // pictures alone: only once its stream is recorded (record_streams, after
    // the save, with streams read), and read whole by a lookup allowed to.
    touch(folder / "remux.mp4", std::string(5100, 'm'));
    const int before = fingerprinted;
    EXPECT_FALSE(scores.load("t.mkv", "remux.mp4"));
    set_stream_fingerprinter([&reads](const std::filesystem::path& file, int packets,
                                      const CancelToken&) -> std::optional<std::string> {
        const std::string name = platform::path_text(file.filename());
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
    test::edit_json(saved / "identity.json", [&folder](nlohmann::json& identity) {
        identity["source"]["confirmed"] = nlohmann::json::array({file_identity(folder / "remux moved.mp4")});
    });
    cache_parts::recorded_changed(saved);  // its identity.json read again
    const std::filesystem::path other = scores.save("u.mkv", "remux moved.mp4");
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

// A file found by its sampled hash at another path or time is the file
// saved only where its whole stream is the one recorded (streams read, by a
// lookup allowed to), or, with none recorded, where its size and time are
// those saved. A file changed in place between the hash's samples keeps its
// size and its hash, not its time: it took the old file's scores. The test
// video and the reference alike.
TEST(MetricCache, AFileKnownByItsSamplesAloneIsConfirmed) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    // Its bytes as the samples see them, written since: another time.
    const auto written_since = [&](const std::string& from, const std::string& to) {
        std::filesystem::copy_file(folder / from, folder / to);
        std::filesystem::last_write_time(folder / to,
                                         std::filesystem::last_write_time(folder / from) + std::chrono::hours(1));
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
    set_stream_fingerprinter([](const std::filesystem::path& file, int,
                                const CancelToken&) -> std::optional<std::string> {
        const std::string name = platform::path_text(file.filename());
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
    EXPECT_TRUE(std::filesystem::exists(saved));

    // Found by its stream: recorded with the comparison (record_saved_files,
    // after the scores are shown), so that the next process finds it by its
    // path without reading it (here: with streams no longer read).
    record_saved_files(cache, folder / "s.mkv", folder / "t touched.mkv", scores.request.recipe);
    EXPECT_EQ(test::read_json(saved / "identity.json")["distorted"]["confirmed"],
              nlohmann::json::array({file_identity(folder / "t touched.mkv")}));
    set_stream_fingerprinter(nullptr);
    EXPECT_TRUE(scores.load("t touched.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t changed.mkv", "s.mkv"));
}

// A file found by its sampled hash with no stream to tell: its size and its
// time those saved, the time to the 2 s a FAT disk or a zip archive keeps
// where it is kept so (a whole hundredth of a second), not more, and not a
// time to the 100 ns a second later (a copy saved then, damaged in its
// middle, took the scores). Near the times of two comparisons saved for its
// samples, test video or reference, it is neither. So too with streams read
// where none was recorded, or where the file's could not be read (a share
// that dropped): not another file for that.
TEST(MetricCache, AFileKnownByItsSamplesKeepsItsTimeToTwoSeconds) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::file_time_type scored = fine_time(folder.write("t.mkv", "the test video"));
    const std::filesystem::file_time_type reference_scored = fine_time(folder.write("s.mkv", "the reference"));
    scores.save("t.mkv", "s.mkv");
    const auto copy_at = [&](const std::string& name, std::filesystem::file_time_type time) {
        std::filesystem::copy_file(folder / "t.mkv", folder / name);
        std::filesystem::last_write_time(folder / name, time);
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
    const auto reference_at = [&](const std::string& name, std::filesystem::file_time_type time) {
        std::filesystem::copy_file(folder / "s.mkv", folder / name);
        std::filesystem::last_write_time(folder / name, time);
    };
    reference_at("s later.mkv", reference_scored + std::chrono::seconds(1));
    reference_at("s on fat.mkv", on_fat(reference_scored));
    EXPECT_TRUE(scores.load("t.mkv", "s on fat.mkv"));
    scores.save("t.mkv", "s later.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "s on fat.mkv"));
    // Streams read, none recorded; then one recorded, and the file's read fails.
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const std::filesystem::path& file, int,
                                const CancelToken&) -> std::optional<std::string> {
        const std::string name = platform::path_text(file.filename());
        return name == "dropped.mkv" ? std::nullopt : std::optional(std::string("same"));
    });
    copy_at("moved.mkv", scored);
    EXPECT_TRUE(load("moved.mkv"));
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    copy_at("dropped.mkv", scored);
    EXPECT_TRUE(load("dropped.mkv"));
}

// The lookups for files renamed, moved or remuxed take what each folder
// recorded from the saved results' index where there is one, not from
// every folder's identity.json and context.json (once a session: minutes
// for 20,000 on a disk, cold); where there is none yet (the first listing makes
// it), from the files as before. Told apart by a change made inside a
// folder by hand, which only the files show. The index only read: another
// process holding its write lock (a save, a Delete of many) does not hold
// the lookup up (it waited the index's 30 s, to bring it in line first,
// then read the files: the second Fable pass).
TEST(MetricCache, LookupsByContentReadTheIndex) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    folder.write("t.mkv", "the test video");
    copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
    const auto saved_in = [&scores](const std::filesystem::path& cache, bool listed) {
        scores.cache = cache;
        const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
        if (listed) {
            EXPECT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 1U);
        }
        // Its test video's sampled hash changed by hand, the index not told.
        test::edit_json(saved / "identity.json", [](nlohmann::json& identity) {
            identity["distorted"]["sampled"] = "changed by hand";
        });
        return saved;
    };
    const std::filesystem::path indexed = folder / "indexed";
    const std::filesystem::path in_index = saved_in(indexed, true);
    // A folder the index does not have yet (made by another program), and
    // another process writing to the index as the lookup runs.
    std::filesystem::copy(in_index, indexed / "v2" / "0000 made by another program");
    sqlite3* writer = nullptr;
    ASSERT_EQ(sqlite3_open(platform::path_text(saved_index::file(indexed)).c_str(), &writer), SQLITE_OK);
    ASSERT_EQ(sqlite3_exec(writer, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
    const std::filesystem::path found_while_written =
        recipe_directory(indexed, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe);
    sqlite3_exec(writer, "ROLLBACK", nullptr, nullptr, nullptr);
    sqlite3_close(writer);
    EXPECT_EQ(found_while_written, in_index);

    const std::filesystem::path unindexed = folder / "unindexed";
    const std::filesystem::path in_files = saved_in(unindexed, false);
    EXPECT_FALSE(std::filesystem::exists(saved_index::file(unindexed)));
    EXPECT_NE(recipe_directory(unindexed, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe), in_files);
}

// #285: comparisons saved for files then renamed, moved or copied, a
// remuxed reference, one test video compared with two references, and a
// comparison deleted since (by another program: the index not told); the
// lookups of those files, and the folder each should find (none: "").
// Made once for the tests that use it (SavedLookups): each save and each
// copy is time on a disk, and these tests only read what it made.
class SameFilesSaved {
public:
    // As the lookups' tests take videos' pictures and streams: the remux
    // holds s.mkv's, a copy or a renamed file its file's.
    static void fingerprint_videos() {
        set_video_fingerprinter([](const std::filesystem::path& file, const CancelToken&) -> std::optional<std::string> {
            const std::string name = platform::path_text(file.filename());
            return name == "remux.mp4" ? std::string("s.mkv") : name;
        });
        set_stream_fingerprinter([](const std::filesystem::path& file, int,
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

    SameFilesSaved() : request_(test::request_from(stored_)) {
        touch(folder / "s.mkv", std::string(5000, 's'));
        touch(folder / "s2.mkv", std::string(5200, '2'));
        touch(folder / "t.mkv", std::string(4000, 't'));
        touch(folder / "g.mkv", std::string(4100, 'g'));
        fingerprint_videos();
        a = platform::path_text(store("s.mkv", "t.mkv").filename());
        const std::string c = platform::path_text(store("s2.mkv", "t.mkv").filename());
        const std::filesystem::path d = store("s.mkv", "g.mkv");
        // The streams recorded after the saves (the remux is known by its reference's).
        record_streams(cache, folder / "t.mkv");
        // Saved before identity.json was recorded, its two files moved since
        // (a move keeps their sizes and times): known by its folder's name.
        touch(folder / "s3.mkv", std::string(5300, '3'));
        touch(folder / "t3.mkv", std::string(4300, 'u'));
        const std::filesystem::path e = store("s3.mkv", "t3.mkv");
        std::filesystem::remove(e / "identity.json");
        // The index made (no references looked for: quicker).
        EXPECT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 4U);
        std::filesystem::remove_all(d);
        std::filesystem::create_directories(folder / "moved");
        std::filesystem::rename(folder / "s3.mkv", folder / "moved" / "s3.mkv");
        std::filesystem::rename(folder / "t3.mkv", folder / "moved" / "t3.mkv");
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

    std::vector<std::string> expected() const {
        std::vector<std::string> found;
        for (const Lookup& lookup : lookups_) {
            found.push_back(lookup.found);
        }
        return found;
    }
    // What the lookups (the first `count` of them) find in `base`.
    std::vector<std::string> found_in(const std::filesystem::path& base, std::size_t count = SIZE_MAX) const {
        std::vector<std::string> found;
        StreamReads whole_streams{.whole = true};
        for (std::size_t i = 0; i < count && i < lookups_.size(); ++i) {
            const Lookup& lookup = lookups_[i];
            const std::filesystem::path at = recipe_directory(base, lookup.source, lookup.distorted, request_.recipe, &whole_streams);
            found.push_back(std::filesystem::exists(at) ? platform::path_text(at.filename()) : std::string());
        }
        return found;
    }
    // The cache copied to a base of its own (a process keeps each base's
    // listing), with or without its index.
    std::filesystem::path copy(const char* name, bool with_index) const {
        const std::filesystem::path to = folder / name;
        std::filesystem::copy(cache, to, std::filesystem::copy_options::recursive);
        if (!with_index) {
            std::filesystem::remove(saved_index::file(to));
        }
        return to;
    }

    const nlohmann::json stored_ = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    const std::filesystem::path cache = folder / "cache";
    std::string a;  // s.mkv against t.mkv
    // Copies of the cache: without its index, and with it (one for a test to
    // change, one to read through the index).
    std::filesystem::path files, held, indexed;

private:
    struct Lookup {
        std::filesystem::path source, distorted;
        std::string found;
    };
    std::filesystem::path store(const char* source, const char* distorted) {
        ComparisonResult result = test::result_from(stored_.at("result"));
        result.source = folder / source;
        result.distorted = folder / distorted;
        // One metric: the lookups know a comparison by its files and recipe,
        // and each saved file is time on a disk that a test cannot spare.
        return store_result(cache, result.source, result.distorted, request_.recipe, result, distorted,
                            {*request_.metric("psnr")});
    }
    const AnalysisRequest request_;
    std::vector<Lookup> lookups_;
};

class SavedLookups : public ::testing::Test {
protected:
    static void SetUpTestSuite() { saved = new SameFilesSaved(); }
    static void TearDownTestSuite() {
        delete saved;
        saved = nullptr;
    }
    void SetUp() override { SameFilesSaved::fingerprint_videos(); }
    void TearDown() override { SameFilesSaved::forget_fingerprinters(); }
    static SameFilesSaved* saved;
};
SameFilesSaved* SavedLookups::saved = nullptr;

// A lookup through the index finds what reading every folder's files finds.
TEST_F(SavedLookups, ThroughTheIndexFindWhatTheFilesFind) {
    EXPECT_EQ(saved->found_in(saved->cache), saved->expected());
    EXPECT_EQ(saved->found_in(saved->files), saved->expected());
    EXPECT_EQ(saved->found_in(saved->indexed), saved->expected());
    EXPECT_FALSE(std::filesystem::exists(saved_index::file(saved->files)));  // a lookup makes none
}

// A folder the index cannot vouch for (a change begun and not yet told,
// and a file of it held open) is read from its files, not taken from its
// row. (An index that cannot be used at all, read-only for one, is not
// opened: AChangeTheIndexCannotTakeIsReadLater.)
#ifdef _WIN32
TEST_F(SavedLookups, ReadTheFilesWhereTheIndexCannotSay) {
    // A save into s.mkv's comparison going on (begun, not yet told), its
    // test video recorded as another by then, and its identity.json held
    // open by another program (a scan, a backup) as the lookup reads the
    // index: the folder cannot be read again, so its row, older than the
    // file, is not taken; the lookup finds what reading the files finds
    // (nothing to know it by).
    const std::filesystem::path a = saved->held / "v2" / saved->a;
    saved_index::changing(a);
    test::edit_json(a / "identity.json", [](nlohmann::json& identity) {
        identity["distorted"]["path"] = "elsewhere.mkv:1:1";
        identity["distorted"]["sampled"] = "another";
    });
    int file = -1;
    ASSERT_EQ(_wsopen_s(&file, (a / "identity.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0),
              0);
    const std::string found_held = saved->found_in(saved->held, 1).front();
    _close(file);
    EXPECT_EQ(found_held, "");
}
#endif

#ifdef _WIN32
// #287's review: a folder left marked by no change still going on (a file
// of it could not be read as a change told the index), then removed by
// hand. Not indexed, nothing dropped its mark; indexed, it was skipped as
// a change going on, and its comparison stayed listed for good. The next
// listing drops both, under the write lock.
TEST(MetricCache, ALeftoverMarkOfAFolderRemovedByHandIsDropped) {
    const test::SavedScores scores;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path indexed = scores.save("a.mp4");
    ASSERT_EQ(saved_index::comparisons(cache).value_or(std::vector<IndexedComparison>{}).size(), 1U);
    const std::filesystem::path unindexed = cache / "v2" / "0000 made by another program";
    std::filesystem::copy(indexed, unindexed);
    std::vector<int> held;
    for (const std::filesystem::path& saved : {indexed, unindexed}) {
        int file = -1;
        ASSERT_EQ(_wsopen_s(&file, (saved / "context.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
        held.push_back(file);
    }
    saved_index::changed(std::vector<std::filesystem::path>{indexed, unindexed});  // not read whole: marked
    for (const int file : held) {
        _close(file);
    }
    std::filesystem::remove_all(indexed);
    std::filesystem::remove_all(unindexed);

    const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache);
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

// #205: every process's first save into a comparison (vml-cli adding a
// metric, the app's first run of the day) decoded the reference again for
// its picture fingerprint (five decodes, which a 2-hour film on a share takes
// a while for), though the folder's identity.json recorded it for this same
// file. It is taken from there.
TEST(MetricCache, ASaveTakesTheReferencesRecordedFingerprint) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    set_video_fingerprinter(nullptr);  // none worked out in this process
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    // As another process recorded it.
    ASSERT_EQ(test::read_json(saved / "identity.json")["source"]["path"], file_identity(folder / "s.mkv"));
    test::edit_json(saved / "identity.json",
                    [](nlohmann::json& identity) { identity["source"]["video"] = "recorded"; });

    int decoded = 0;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&decoded](const std::filesystem::path&, const CancelToken&) -> std::optional<std::string> {
        ++decoded;
        return std::string("decoded");
    });
    scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 0);
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["video"], "recorded");

    // Another reference at that path since: worked out again.
    touch(folder / "s.mkv", std::string(6000, 'S'));
    scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 1);
}

// An identity.json whose side is not an object ("source": null, written by
// hand or by another program) threw out of every read of it: the save into
// its folder (which reads what the folder recorded before), the index's
// reading of the folder (left marked stale, so every later listing read
// every folder again), and the lookup of a renamed copy. Such a side reads
// as not recorded, and the next save writes the file whole.
TEST(MetricCache, AnIdentitySideThatIsNotAnObjectReadsAsNotRecorded) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    set_video_fingerprinter(nullptr);
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    ASSERT_TRUE(saved_index::comparisons(cache).has_value());  // the index made
    test::edit_json(saved / "identity.json", [](nlohmann::json& identity) { identity["source"] = nullptr; });

    saved_index::changed(saved);
    EXPECT_FALSE(std::filesystem::exists(cache / "saved_results.stale"));
    const std::optional<std::vector<IndexedComparison>> listed = saved_index::comparisons(cache);
    EXPECT_TRUE(listed && listed->size() == 1 && listed->front().source_identity.empty());

    // The reference not recorded: a copy of it is not known as it.
    copy_keeping_time(folder / "s.mkv", folder / "s copy.mkv");
    std::optional<std::pair<ComparisonResult, std::string>> copied;
    EXPECT_NO_THROW(copied = scores.load("t.mkv", "s copy.mkv"));
    EXPECT_FALSE(copied.has_value());

    EXPECT_NO_THROW(scores.save("t.mkv", "s.mkv"));
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"].value("path", std::string()),
              file_identity(folder / "s.mkv"));
}

// A damaged field of a saved comparison's context.json reads as what was
// saved, or the comparison is not read at all: never as a default, which the
// list and Saved Results (read with no recipe) would show as the truth. Its
// lead (saved only with one) damaged: left out and not found; the list read
// a lead_frames that was a text or null as no lead, pairing frame N with N.
// Its own scale direction damaged: its recipe's, which every save writes too.
// Its frame count damaged: not read, never 0.
TEST(MetricCache, ADamagedSavedFieldReadsAsSavedOrNotAtAll) {
    test::SavedScores scores;
    scores.request.recipe.leads.source = 36;
    scores.request.recipe.scale_direction = ScaleDirection::distorted_to_source;
    scores.result.leads.source = 36;
    scores.result.scale_direction = ScaleDirection::distorted_to_source;
    set_video_fingerprinter(nullptr);
    const std::filesystem::path saved = scores.save("t.mp4");
    const nlohmann::json context = test::read_json(saved / "context.json");
    ASSERT_TRUE(context.at("recipe").contains("lead_frames"));
    // The comparison with its context.json changed by `damage` (told to the
    // index), as the list (then Saved Results) and a lookup read it.
    const auto read_with = [&](const std::function<void(nlohmann::json&)>& damage) {
        test::edit_json(saved / "context.json", [&](nlohmann::json& changed) {
            changed = context;
            damage(changed);
        });
        saved_index::changed(saved);
        const std::vector<SavedComparison> list = list_saved_comparisons(scores.cache);
        return std::pair{list.empty() ? std::nullopt : load_saved_comparison(list.front()),
                         scores.load("t.mp4")};
    };

    const auto [listed, found] = read_with([](nlohmann::json&) {});
    ASSERT_TRUE(listed && found);
    EXPECT_EQ(listed->first.leads.source, 36);
    EXPECT_EQ(listed->first.scale_direction, ScaleDirection::distorted_to_source);

    // (Each way a lead can be damaged: RunFile.ADamagedLeadIsRefusedNotReadAsNone, the same reader.)
    const auto [lead_listed, lead_found] =
        read_with([](nlohmann::json& changed) { changed["recipe"]["lead_frames"] = "36"; });
    EXPECT_FALSE(lead_listed);
    EXPECT_FALSE(lead_found);

    const auto [own_listed, own_found] = read_with([](nlohmann::json& changed) { changed["scale_direction"] = 5; });
    ASSERT_TRUE(own_listed && own_found);
    EXPECT_EQ(own_listed->first.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(own_found->first.scale_direction, ScaleDirection::distorted_to_source);
    const auto [both_listed, both_found] = read_with([](nlohmann::json& changed) {
        changed["scale_direction"] = 5;
        changed["recipe"]["scale_direction"] = "sideways";
    });
    EXPECT_FALSE(both_listed);
    EXPECT_FALSE(both_found);

    const auto [count_listed, count_found] =
        read_with([](nlohmann::json& changed) { changed["compared_frame_count"] = "72"; });
    EXPECT_FALSE(count_listed);
    EXPECT_FALSE(count_found);
}

// A file confirmed by its stream is recorded in identity.json beside a side
// whose path is not a text (a file damaged, or edited by hand), rather than
// the read of that path throwing out of record_saved_files: the command
// line's video failed with it, its scores found.
TEST(MetricCache, AConfirmedFileIsRecordedBesideAPathThatIsNotAText) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    // The remux holds the reference's pictures and stream.
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([](const std::filesystem::path&, const CancelToken&) -> std::optional<std::string> {
        return "the reference's pictures";
    });
    set_stream_fingerprinter([](const std::filesystem::path&, int, const CancelToken&) -> std::optional<std::string> {
        return "the reference's stream";
    });
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    touch(folder / "remux.mp4", std::string(5100, 'm'));
    StreamReads whole{.whole = true};
    ASSERT_TRUE(scores.load("t.mkv", "remux.mp4", &whole));
    test::edit_json(saved / "identity.json", [](nlohmann::json& identity) { identity["source"]["path"] = 5; });

    EXPECT_NO_THROW(record_saved_files(cache, folder / "remux.mp4", folder / "t.mkv", scores.request.recipe));
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["confirmed"],
              nlohmann::json::array({file_identity(folder / "remux.mp4")}));
}

// The command line makes the reference's fingerprint as its run starts
// (fingerprint_ahead), so that its user does not wait for it after the
// scores: a save asking for it meanwhile waits for that one instead of
// decoding the reference again, and one stopped by its cancel is not kept.
TEST(MetricCache, AFingerprintBeingMadeIsWaitedForAndAStoppedOneIsNotKept) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    folder.write("s.mkv", "the reference");
    std::mutex mutex;
    std::condition_variable changed;
    int decoded = 0;
    bool release = false;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&](const std::filesystem::path&,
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
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    EXPECT_EQ(decoded, 2);
    EXPECT_EQ(test::read_json(saved / "identity.json")["source"]["video"], "made");
}

// A run on a reference scored in an earlier one takes the fingerprint saved
// then: the five decodes behind it, begun while the saved ones are looked
// through, are stopped, and not begun once they are known.
TEST(MetricCache, AFingerprintAnEarlierRunSavedStopsTheOneMadeAhead) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    touch(folder / "scored before.mkv", std::string(5100, 'b'));
    touch(folder / "new.mkv", std::string(5200, 'n'));
    std::vector<std::string> made;
    const test::FingerprintersOff off_at_the_end;
    set_video_fingerprinter([&made](const std::filesystem::path& file,
                                    const CancelToken& cancel) -> std::optional<std::string> {
        const std::string name = platform::path_text(file.filename());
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
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    // Another process's saved scores, of a file this one has not looked at.
    const std::filesystem::path theirs = folder / "theirs" / saved.parent_path().filename() / saved.filename();
    std::filesystem::create_directories(theirs.parent_path());
    std::filesystem::copy(saved, theirs, std::filesystem::copy_options::recursive);
    test::edit_json(theirs / "identity.json", [&folder](nlohmann::json& identity) {
        identity["source"]["path"] = file_identity(folder / "scored before.mkv");
    });

    made.clear();
    fingerprint_ahead(folder / "scored before.mkv", folder / "theirs", CancelToken());
    fingerprint_ahead(folder / "new.mkv", folder / "theirs", CancelToken());
    EXPECT_EQ(made, std::vector<std::string>{"new.mkv"});
}

// Issue #136: a lookup whose own folder is missing looked up the times of
// every saved comparison's identity.json and context.json, each time. A
// comparison is read again only where its folder's time changed: a file
// rewritten in place, which leaves it as it was, is not looked at.
TEST(MetricCache, ComparisonsAreReadAgainOnlyWhereTheirFolderChanged) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    copy_keeping_time(folder / "t.mkv", folder / "t renamed.mkv");
    const auto folder_of = [&](const std::string& distorted) {
        return recipe_directory(cache, folder / "s.mkv", folder / distorted, scores.request.recipe);
    };
    ASSERT_EQ(folder_of("t renamed.mkv"), saved);

    // Rewritten in place: not read again, so still found.
    const std::uintmax_t size = std::filesystem::file_size(saved / "identity.json");
    {
        std::fstream file(saved / "identity.json", std::ios::binary | std::ios::in | std::ios::out);
        file << std::string(size, ' ');  // the same size, nothing recorded
    }
    EXPECT_EQ(folder_of("t renamed.mkv"), saved);
}

// The saved comparisons are listed once and kept (issue #136: the whole
// folder was listed again at every lookup or save whose own folder is
// missing): a comparison another process saves is found only once the
// folder's time changes; what this process saves is found at once; one
// another process deleted is not picked, though the folder's time stayed.
// The folder's time is set by hand, as NTFS would set it and as a RAM
// drive or FAT would not.
TEST(MetricCache, SavedComparisonsAreListedOnceAndKept) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path cache = scores.cache;
    for (const std::string name : {"t", "u", "w"}) {
        folder.write(name + ".mkv", name);
        copy_keeping_time(folder / (name + ".mkv"), folder / (name + " renamed.mkv"));
    }
    const auto folder_of = [&](const std::string& name) {
        return recipe_directory(cache, folder / "s.mkv", folder / (name + " renamed.mkv"), scores.request.recipe);
    };
    const std::filesystem::path v2 = cache / "v2";
    const std::filesystem::path t = scores.save("t.mkv", "s.mkv");
    // As another process would (saved here before the lookup, which takes
    // what this process saves).
    scores.cache = folder / "other process";
    const std::filesystem::path elsewhere = scores.save("u.mkv", "s.mkv");
    scores.cache = cache;
    ASSERT_EQ(folder_of("t"), t);
    const std::filesystem::file_time_type listed = std::filesystem::last_write_time(v2);

    // Saved by another process, the folder's time left: not listed again.
    const std::filesystem::path u = v2 / elsewhere.filename();
    std::filesystem::copy(elsewhere, u);
    std::filesystem::last_write_time(v2, listed);
    EXPECT_NE(folder_of("u"), u);
    // The folder's time changed: listed again, found.
    std::filesystem::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_EQ(folder_of("u"), u);

    // Saved by this process: found without a listing.
    const std::filesystem::path w = scores.save("w.mkv", "s.mkv");
    std::filesystem::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_EQ(folder_of("w"), w);

    // Deleted by another process, the folder's time left: not picked.
    std::filesystem::remove_all(t);
    std::filesystem::last_write_time(v2, listed + std::chrono::seconds(1));
    EXPECT_NE(folder_of("t"), t);
    EXPECT_FALSE(std::filesystem::exists(t));
}

// A test video remuxed (raw <-> MKV <-> MP4) keeps its scores by its stream
// fingerprint, recorded after the save, read at the same rate, with the
// same reference: its first packets first, the whole stream only where they
// matched, and only by a lookup allowed to (StreamReads with `whole`, told
// first): any other, and a save, reads none and says one was wanted. An
// encode that changed only later scenes (x265 zones) shares the first
// packets, not the stream; a raw stream read at another rate is another
// comparison; a lookup cancelled reads nothing.
TEST(MetricCache, ARemuxedTestStreamKeepsItsScores) {
    test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    touch(folder / "s.mkv", std::string(5000, 's'));
    // "<first packets>/<rest>|<container bytes>": the fake fingerprinter's
    // stream, which a remux keeps and its container's bytes do not.
    touch(folder / "t.mkv", "A/a|" + std::string(4000, 'k'));
    ComparisonRecipe& recipe = scores.request.recipe;
    recipe.test_rate = 24000.0 / 1001.0;
    int heads = 0;
    int wholes = 0;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&](const std::filesystem::path& file, int packets,
                                 const CancelToken&) -> std::optional<std::string> {
        std::ifstream in(file, std::ios::binary);
        std::string stream;
        std::getline(in, stream, '|');
        ++(packets > 0 ? heads : wholes);
        return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
    });
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    // The save reads no stream: recorded after it, once.
    EXPECT_EQ(heads + wholes, 0);
    EXPECT_FALSE(test::read_json(saved / "identity.json")["distorted"].contains("stream"));
    EXPECT_TRUE(streams_wanted(cache, folder / "t.mkv"));
    const auto saved_time = std::filesystem::last_write_time(saved / "identity.json");
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(wholes, 2);  // the test video's and its reference's
    // As when the save and the record fall in one tick of the clock files
    // are stamped from (about 16 ms on Windows by default): the file's time
    // does not show the record.
    std::filesystem::last_write_time(saved / "identity.json", saved_time);
    EXPECT_FALSE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_FALSE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(wholes, 2);
    EXPECT_FALSE(streams_wanted(cache, folder / "never saved.mkv"));
    const nlohmann::json identity = test::read_json(saved / "identity.json");
    EXPECT_EQ(identity["distorted"]["rate"], "23.98");
    EXPECT_EQ(identity["distorted"]["stream_head"], "A");
    EXPECT_EQ(identity["distorted"]["stream"], "A/a");
    EXPECT_EQ(identity["source"]["stream"], std::string(5000, 's'));
    EXPECT_EQ(identity["source"]["stream_format"], stream_fingerprint_format);
    ComparisonRecipe raw = recipe;
    raw.test_raw = true;
    EXPECT_FALSE(recipe.identity().contains("test_rate"));
    EXPECT_DOUBLE_EQ(raw.identity()["test_rate"].get<double>(), 23.976);
    std::vector<std::filesystem::path> announced;
    const auto load_as = [&](const ComparisonRecipe& asked, const std::string& test,
                             const std::string& reference = "s.mkv") {
        StreamReads whole{.whole = true,
                          .announce = [&announced](const std::filesystem::path& file) { announced.push_back(file); }};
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
    EXPECT_EQ(announced, std::vector<std::filesystem::path>{folder / "t.265"});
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
    const std::filesystem::path old_saved = scores.save("old.mkv", "s.mkv");
    std::filesystem::remove(old_saved / "identity.json");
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

// Comparisons saved for the stream tests below, with a stream fingerprinter
// that counts its whole reads: raw pictures (.y4m) have no stream (empty),
// broken.mkv cannot be read, any other file's stream is its name.
struct StreamsSaved {
    StreamsSaved() {
        set_stream_fingerprinter([this](const std::filesystem::path& file, int packets,
                                        const CancelToken&) -> std::optional<std::string> {
            const std::string name = platform::path_text(file.filename());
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

    std::filesystem::path store(const std::string& source, const std::string& distorted) {
        if (!std::filesystem::exists(folder / source)) {
            touch(folder / source, std::string(5000 + source.size(), 's'));
        }
        touch(folder / distorted, std::string(4000 + distorted.size(), 't'));
        ComparisonResult result = test::result_from(stored.at("result"));
        result.source = folder / source;
        result.distorted = folder / distorted;
        return store_result(cache, result.source, result.distorted, request.recipe, result, distorted,
                            {*request.metric("psnr")});
    }
    static nlohmann::json identity_of(const std::filesystem::path& saved) {
        return test::read_json(saved / "identity.json");
    }

    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    const std::filesystem::path cache = folder / "cache";
    const AnalysisRequest request = test::request_from(stored);
    std::map<std::string, int> reads;
};

// A reference's stream is read once for all its comparisons: one another
// comparison (another process) recorded is taken by the next save and
// record, not read again.
TEST(MetricCache, AReferenceStreamRecordedElsewhereIsNotReadAgain) {
    StreamsSaved saved;
    const std::filesystem::path first = saved.store("s.mkv", "t1.mkv");
    test::edit_json(first / "identity.json", [](nlohmann::json& identity) {
        identity["source"]["stream"] = "recorded elsewhere";
        identity["source"]["stream_format"] = stream_fingerprint_format;
    });
    const std::filesystem::path second = saved.store("s.mkv", "t2.mkv");
    EXPECT_TRUE(record_streams(saved.cache, saved.folder / "t2.mkv"));
    EXPECT_EQ(StreamsSaved::identity_of(second)["source"]["stream"], "recorded elsewhere");
    EXPECT_EQ(saved.reads["s.mkv"], 0);
    EXPECT_EQ(saved.reads["t2.mkv"], 1);
}

// Raw pictures (.y4m), reference or test video, have no coded stream: it is
// recorded as none (empty), and neither is wanted again, nor its
// identity.json written again. A read that failed is not wanted, nor read,
// again in this process. Else each save or lookup that found their scores
// read them (the command line: at every run).
TEST(MetricCache, AVideoWithNoStreamOrAFailedReadIsNotWantedAgain) {
    StreamsSaved saved;
    const std::filesystem::path raw = saved.store("raw.y4m", "raw test.y4m");
    EXPECT_TRUE(record_streams(saved.cache, saved.folder / "raw test.y4m"));
    EXPECT_EQ(StreamsSaved::identity_of(raw)["source"]["stream"], "");
    EXPECT_EQ(StreamsSaved::identity_of(raw)["distorted"]["stream"], "");
    EXPECT_FALSE(streams_wanted(saved.cache, saved.folder / "raw test.y4m"));
    EXPECT_FALSE(record_streams(saved.cache, saved.folder / "raw test.y4m"));

    saved.store("broken.mkv", "t4.mkv");
    EXPECT_TRUE(record_streams(saved.cache, saved.folder / "t4.mkv"));  // the test video's
    EXPECT_FALSE(streams_wanted(saved.cache, saved.folder / "t4.mkv"));
    EXPECT_FALSE(record_streams(saved.cache, saved.folder / "t4.mkv"));
    EXPECT_EQ(saved.reads["broken.mkv"], 1);
}

// A side's "confirmed" files were confirmed against the stream recorded
// then: recording a stream where there was none, or another, drops them,
// else a stale confirmation would give those files the new stream.
TEST(MetricCache, ConfirmationsGoWithTheStreamTheyWereMadeAgainst) {
    StreamsSaved saved;
    const std::filesystem::path folder = saved.store("s.mkv", "t.mkv");
    const auto confirm = [&](const std::optional<std::string>& stream) {
        test::edit_json(folder / "identity.json", [&](nlohmann::json& identity) {
            identity["distorted"]["confirmed"] = nlohmann::json::array({file_identity(saved.folder / "s.mkv")});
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
    ComparisonResult result = test::result_from(saved.stored.at("result"));
    result.source = saved.folder / "s.mkv";
    result.distorted = saved.folder / "t.mkv";
    store_result(saved.cache, result.source, result.distorted, saved.request.recipe, result, "t",
                 {*saved.request.metric("psnr")});
    EXPECT_EQ(StreamsSaved::identity_of(folder)["distorted"]["stream"], "t.mkv");
    EXPECT_FALSE(StreamsSaved::identity_of(folder)["distorted"].contains("confirmed"));
}

// Up to 3.1.1 the stream of an MP4 or WMV that lists its cover before its
// video was the cover's, the same for every encode with that cover: one was
// "confirmed" to be another, and shown its scores. Such a record, where it can
// be one, finds nothing and is read again; any other is kept.
TEST(MetricCache, AStreamThatMayBeACoversIsNotTrusted) {
    StreamsSaved saved;
    const std::filesystem::path folder = saved.store("s.mkv", "a.mp4");
    const std::filesystem::path other = saved.folder / "b.mp4";
    touch(other, std::string(3000, 'b'));
    const auto finds_other = [&](const std::string& codec, const std::string& stream) {
        test::edit_json(folder / "context.json",
                        [&codec](nlohmann::json& context) { context["distorted_info"]["codec_name"] = codec; });
        test::edit_json(folder / "identity.json", [&](nlohmann::json& identity) {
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
    const nlohmann::json again = StreamsSaved::identity_of(folder)["distorted"];
    EXPECT_EQ(again["stream"], "a.mp4");
    EXPECT_FALSE(again.contains("confirmed"));
    EXPECT_FALSE(streams_wanted(saved.cache, saved.folder / "a.mp4"));  // trusted from now on
}

#ifdef _WIN32
// Whether a stream may be a cover's is in context.json. Held open by another
// program as a save or a record reads it, nothing is told: identity.json stays
// as it is, rather than be written without a stream that no file may be left
// to read again.
TEST(MetricCache, AStreamIsKeptWhileItsContextCannotBeRead) {
    StreamsSaved saved;
    const std::filesystem::path folder = saved.store("s.mkv", "a.mp4");
    test::edit_json(folder / "identity.json", [](nlohmann::json& identity) {
        identity["distorted"].update(
            {{"stream", "a stream"}, {"stream_head", "a stream"}, {"stream_format", stream_fingerprint_format}});
    });
    const nlohmann::json identity = StreamsSaved::identity_of(folder);
    int held = -1;
    ASSERT_EQ(_wsopen_s(&held, (folder / "context.json").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYRW, 0), 0);
    cache_parts::FolderEdit edit(folder);
    cache_parts::record_identity(edit, folder, saved.folder / "s.mkv", saved.folder / "a.mp4", saved.request.recipe,
                                 false);
    cache_parts::note_confirmed(folder, cache_parts::VideoSide::test, "another path");
    EXPECT_FALSE(cache_parts::record_confirmed(folder));
    EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, folder, saved.folder / "s.mkv", std::nullopt),
                 std::runtime_error);
    _close(held);
    EXPECT_EQ(StreamsSaved::identity_of(folder), identity);
}
#endif

// A comparison whose files moved is rewritten as another version may have saved
// it: what this one does not know of it stays.
TEST(MetricCache, MovedPathsKeepWhatThisVersionDoesNotKnow) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    for (const char* file : {"identity.json", "context.json"}) {
        test::edit_json(saved / file, [](nlohmann::json& data) { data["later"] = {1, nullptr}; });
    }
    test::edit_json(saved / "identity.json", [](nlohmann::json& identity) { identity["source"]["later"] = "kept"; });
    nlohmann::json identity = test::read_json(saved / "identity.json");
    nlohmann::json context = test::read_json(saved / "context.json");
    const std::filesystem::path moved = folder.write("moved.mkv", "s.mkv");

    cache_parts::FolderEdit edit(saved);
    cache_parts::rewrite_saved_paths(edit, saved, moved, std::nullopt);

    identity["source"]["path"] = file_identity(moved);
    context["source"] = context["source_info"]["path"] = platform::path_text(moved);
    EXPECT_EQ(test::read_json(saved / "identity.json"), identity);
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
}

// An MP4 cut with an edit list keeps the packets before its first picture
// shown, which its remux to MKV or a raw stream shows: the stream hashed
// leaves them out (packets FFmpeg's MP4 reader times before 0, never a raw
// stream's untimed ones), so the remux is another video. A stream recorded
// before (format 1, which hashed them) is as if none were: read again, and
// never matched meanwhile.
TEST(MetricCache, AStreamRecordedInAnotherFormIsReadAgainAndNotMatched) {
    const std::vector<std::string> command = stream_fingerprint_command("t.mp4", "h264", "ffmpeg", 0);
    const auto bsf = std::find(command.begin(), command.end(), "-bsf:v");
    ASSERT_NE(bsf, command.end());
    EXPECT_NE(std::find(command.begin(), command.end(), "0:V:0"), command.end());  // never a cover
    EXPECT_EQ(*(bsf + 1), "noise=drop=lt(pts\\,0)*gt(pts\\,nopts),h264_mp4toannexb,filter_units=pass_types=1-5");

    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    touch(folder / "s.mkv", std::string(5000, 's'));
    touch(folder / "t.mkv", "A/a|" + std::string(4000, 'k'));
    touch(folder / "t.mp4", "A/a|" + std::string(4100, 'p'));
    scores.request.recipe.test_rate = 24.0;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([](const std::filesystem::path& file, int packets,
                                const CancelToken&) -> std::optional<std::string> {
        std::ifstream in(file, std::ios::binary);
        std::string stream;
        std::getline(in, stream, '|');
        return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
    });
    const std::filesystem::path saved = scores.save("t.mkv", "s.mkv");
    ASSERT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_EQ(test::read_json(saved / "identity.json")["distorted"]["stream_format"], stream_fingerprint_format);
    const auto load = [&] {
        StreamReads whole{.whole = true};
        return scores.load("t.mp4", "s.mkv", &whole);
    };
    EXPECT_TRUE(load());

    test::edit_json(saved / "identity.json", [](nlohmann::json& identity) {
        identity["distorted"].erase("stream_format");  // as recorded before
    });
    // Read again as a record of an earlier version is: its folder's time
    // changed (a lookup that would take it reads it again where it did: as_read).
    std::filesystem::last_write_time(saved, std::filesystem::last_write_time(saved) + std::chrono::seconds(2));
    EXPECT_FALSE(load());
    EXPECT_TRUE(streams_wanted(cache, folder / "t.mkv"));
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_TRUE(load());
}

// "Recognize scored test videos even after they're remuxed" off is no stream fingerprinter: a remux is
// then not matched, even by a stream read while it was on, and a file looked
// up while it is off is read once it is on again, not left unread until a
// restart.
TEST(MetricCache, TestVideosAreReadOnlyWhileRecognisingRemuxesIsOn) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    touch(folder / "s.mkv", std::string(5000, 's'));
    touch(folder / "t.mkv", "A/a|" + std::string(4000, 'k'));
    touch(folder / "t.mp4", "A/a|" + std::string(4100, 'p'));
    scores.request.recipe.test_rate = 24.0;
    const StreamFingerprinter reader = [](const std::filesystem::path& file, int packets,
                                          const CancelToken&) -> std::optional<std::string> {
        std::ifstream in(file, std::ios::binary);
        std::string stream;
        std::getline(in, stream, '|');
        return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
    };
    scores.save("t.mkv", "s.mkv");
    const auto load = [&] {
        StreamReads whole{.whole = true};
        return scores.load("t.mp4", "s.mkv", &whole);
    };
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter(nullptr);  // off
    EXPECT_FALSE(record_streams(cache, folder / "t.mkv"));
    set_stream_fingerprinter(reader);  // turned on
    EXPECT_TRUE(record_streams(cache, folder / "t.mkv"));
    EXPECT_TRUE(load());
    set_stream_fingerprinter(nullptr);  // off again: the remux's stream, read, is not used
    EXPECT_FALSE(load());
}

// A stream re-tagged (h264_metadata from BT.601 to BT.709, or muxed into a
// container that states other tags) is read with another YUV->RGB matrix,
// which SSIMULACRA2, Butteraugli and CVVDP score: another stream. A range
// not stated is read as limited, as a remux to MP4 can drop it.
TEST(MetricCache, AStreamReadWithOtherColourIsAnotherStream) {
    VideoInfo untagged;
    untagged.codec_name = "h264";
    untagged.pix_fmt = "yuv420p";
    VideoInfo bt601 = untagged;
    bt601.color_space = "smpte170m";
    bt601.color_primaries = "smpte170m";
    bt601.color_transfer = "smpte170m";
    VideoInfo bt709 = untagged;
    bt709.color_space = "bt709";
    bt709.color_primaries = "bt709";
    bt709.color_transfer = "bt709";
    const std::string digest(64, 'a');
    EXPECT_NE(stream_fingerprint_of(digest, bt601, 0), stream_fingerprint_of(digest, bt709, 0));
    EXPECT_NE(stream_fingerprint_of(digest, untagged, 0), stream_fingerprint_of(digest, bt709, 0));
    VideoInfo limited = bt709;
    limited.color_range = "tv";
    EXPECT_EQ(stream_fingerprint_of(digest, limited, 0), stream_fingerprint_of(digest, bt709, 0));
}

// A remux that changes only the parameter sets' crop (h264_metadata's
// crop_right) or the pixel aspect ratio has the same coded pictures, but is
// decoded to another size or shape: another stream. A ratio not stated is
// square.
TEST(MetricCache, AStreamReadAtAnotherSizeOrShapeIsAnotherStream) {
    VideoInfo full;
    full.codec_name = "h264";
    full.pix_fmt = "yuv420p";
    full.width = 1920;
    full.height = 1080;
    VideoInfo cropped = full;
    cropped.width = 1904;
    VideoInfo anamorphic = full;
    anamorphic.sar = "4:3";
    VideoInfo unstated = full;
    unstated.sar = "0:1";
    const std::string digest(64, 'a');
    EXPECT_NE(stream_fingerprint_of(digest, cropped, 0), stream_fingerprint_of(digest, full, 0));
    EXPECT_NE(stream_fingerprint_of(digest, anamorphic, 0), stream_fingerprint_of(digest, full, 0));
    EXPECT_EQ(stream_fingerprint_of(digest, unstated, 0), stream_fingerprint_of(digest, full, 0));
}

// A file's bitrate is saved by its content and read back as it was, under
// the path the file has now; frame types the command line did not read are
// told apart from types read and unknown. Settings counts and clears it with
// the saved scores.
TEST(MetricCache, BitrateIsSavedByContent) {
    const test::Folder folder;
    const std::filesystem::path cache = folder / "cache";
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

    const std::optional<SavedBitrate> moved = saved_bitrate_of_file(cache, "content", folder / "moved.mkv");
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
    nlohmann::json metadata = nlohmann::json::parse(*npy_text_value(earlier.at("metadata")));
    metadata.erase("frame_types_whole");
    metadata.erase("identity");  // nor the file's size and time
    earlier["metadata"] = npy_text(metadata.dump());
    const std::string bytes = npz_bytes({earlier.begin(), earlier.end()});
    std::ofstream(bitrate_store_folder(cache) / "earlier.npz", std::ios::binary) << bytes;
    const std::optional<SavedBitrate> unsure = saved_bitrate_of_file(cache, "earlier", folder / "a.mkv");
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
    std::filesystem::last_write_time(folder / "b moved.mkv",
                                     std::filesystem::last_write_time(folder / "b.mkv") + std::chrono::hours(1));
    EXPECT_FALSE(saved_bitrate_of_file(cache, "b's", folder / "b moved.mkv"));
    // Saved without them (an older version): read again from a file there.
    EXPECT_FALSE(saved_bitrate_of_file(cache, "earlier", folder / "b.mkv"));

    EXPECT_GT(cache_summary(cache).bytes, 0U);
    clear_saved_results(cache);  // as Settings clears: the bitrate too
    EXPECT_FALSE(std::filesystem::exists(bitrate_store_folder(cache)));
    EXPECT_EQ(cache_summary(cache).bytes, 0U);
}

// A comparison's saved bitrate is the reading of the file its scores were
// made from, by its size and time as identity.json recorded them, not of the
// file at its path now: a newer encode under the same name (#134's case: an
// export draws the old one's bitrate beside its scores), and not a reading
// saved later from another file of the same sampled hash (changed between
// its samples). Saved Results' statistics the same.
TEST(MetricCache, AComparisonsSavedBitrateIsOfItsOwnFile) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path saved = scores.save("t.mp4");
    const std::string hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = folder / "t.mp4";
    bitrate.data = bitrate_data(bitrate.info.path, {0.0}, {1 / 24.0}, {1000}, {true});
    save_bitrate(cache, hash, bitrate);
    const auto exported = [&] {
        return load_saved_bitrate(cache, hash, folder / "t.mp4", saved_video_identity(saved, false).files, true);
    };
    // Another encode under its name since: the comparison's reading still.
    std::filesystem::last_write_time(folder / "t.mp4",
                                     std::filesystem::last_write_time(folder / "t.mp4") + std::chrono::hours(1));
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
    test::edit_json(saved / "identity.json", [&folder](nlohmann::json& identity) {
        identity["distorted"]["confirmed"] = nlohmann::json::array({file_identity(folder / "t.mp4")});
    });
    EXPECT_TRUE(saved_file_at(saved, false, folder / "t.mp4"));
    EXPECT_TRUE(exported());
}

// The build that made a score comes back with it, saved again unchanged
// (not as the build that saves it); a score saved before builds said, none.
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

// A pair with an MPEG-2 or MPEG-4 Part 2 video, which the GPUs decode to
// other pictures than FFmpeg's, loads the scores saved since such a video was
// decoded in software, not those saved before (as an HEVC pair's are saved);
// other pairs load every score.
TEST(MetricCache, AnMpegPairsScoresSavedBeforeSoftwareDecodingAreCalculatedAgain) {
    test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    // How many scores load when the test video was saved as `saved_as` and
    // the comparison's context then says `now`.
    const auto loaded_after = [&](const std::string& saved_as, const std::string& now) {
        scores.result.distorted_info.codec_name = saved_as;
        test::edit_json(scores.save("t.mp4") / "context.json",
                        [&now](nlohmann::json& context) { context["distorted_info"]["codec_name"] = now; });
        const auto loaded = scores.load("t.mp4");
        return loaded ? loaded->first.metric_results.keys().size() : 0;
    };
    const std::size_t all = loaded_after("hevc", "hevc");
    EXPECT_EQ(all, scores.request.metrics.size());
    EXPECT_EQ(loaded_after("hevc", "mpeg2video"), 0U);
    EXPECT_EQ(loaded_after("mpeg2video", "mpeg2video"), all);
    EXPECT_EQ(loaded_after("hevc", "mpeg4"), 0U);
}

// Scores saved under an older black-bar rule (issue #12's rule 1: a context
// without "black_bars_rule"; rule 2) are read as saved, with no bars found
// again: a rule change applies to new calculations only. Their files go only
// when new scores with other crops are saved there.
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
        const std::filesystem::path directory = scores.save("t.mp4");
        request.metrics = every_metric;
        test::edit_json(directory / "context.json", [&rule](nlohmann::json& context) {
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
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    CvvdpSettings other_display = test::cvvdp_from(stored);
    other_display.resize_to_display = !other_display.resize_to_display;
    const AnalysisRequest other_request = analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {},
                                                           other_display, VideoInfo{}, VideoInfo{});
    const auto other_displays = [&] {
        const auto listed = other_cvvdp_scores(scores.cache, scores.folder / "s.mp4", scores.folder / "t.mp4",
                                               request.recipe, other_request.metrics);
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

// A score of a pair with a video scored with its AV1 film grain, or an AV1
// video whose grain is not known, says in its saved file that it was decoded
// as dav1d decodes it (av1_grain_dav1d): one this run made as its pair says,
// one it kept as it was saved. Outside Windows only scores that say so are
// taken, from the saved scores or kept from a run file (a comparison saved
// before 2.3: none); Windows takes them all, as before. A kept score that
// says nothing never replaces a saved one that says it. Three tests, as every
// file saved costs a write (a few ms on Windows).
class Av1GrainMark : public ::testing::Test {
protected:
    Av1GrainMark() {
        touch(folder / "s.mp4", "s");
        touch(folder / "t.mp4", "t");
        // A frame metric and a sequence one, whose files carry the mark each way.
        std::erase_if(request.metrics,
                      [](const MetricRequestSpec& spec) { return spec.key != "vmaf" && spec.key != "cvvdp"; });
    }

    // The result with its test video `codec`, its grain `grain` (nothing: not
    // known) scored with it unless `without`, and every score marked `mark`.
    ComparisonResult made(const std::string& codec, std::optional<unsigned> grain, bool without,
                          std::optional<bool> mark) const {
        ComparisonResult result = reference;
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
    std::filesystem::path store(const ComparisonResult& result) const {
        return store_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t",
                            request.metrics);
    }
    // How many scores load.
    std::size_t loaded() const {
        const auto loaded = load_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe,
                                        request.metrics, request.metric_backends);
        return loaded ? loaded->first.metric_results.keys().size() : 0;
    }
    // Whether each saved file has the mark, and how many scores load.
    std::pair<bool, std::size_t> saved(const ComparisonResult& result) const {
        std::filesystem::remove_all(folder / "cache");
        const std::filesystem::path directory = store(result);
        std::set<bool> marked;
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(directory)) {
            if (entry.path().extension() == ".npz") {
                const nlohmann::json metadata =
                    nlohmann::json::parse(*npy_text_value(read_npz(entry.path())->at("metadata")));
                marked.insert(metadata.value("av1_grain_dav1d", 0) == 1);
            }
        }
        const auto loaded = load_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe,
                                        request.metrics, request.metric_backends);
        const std::size_t count = loaded ? loaded->first.metric_results.keys().size() : 0;
        if (loaded) {
            for (const std::string& key : loaded->first.metric_results.keys()) {
                const FrameMetricResult* frame = loaded->first.metric_results.frame(key);
                EXPECT_EQ(frame ? frame->av1_grain_dav1d : loaded->first.metric_results.sequence(key)->av1_grain_dav1d,
                          std::optional(marked.contains(true))) << key;
            }
        }
        EXPECT_EQ(marked.size(), 1u);
        return std::pair(marked.contains(true), count);
    }

#ifdef _WIN32
    static constexpr bool marks_count = false;
#else
    static constexpr bool marks_count = true;
#endif
    static constexpr unsigned av1 = film_grain_av1;
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    AnalysisRequest request = test::request_from(stored);
    const ComparisonResult reference = test::result_from(stored.at("result"));
};

TEST_F(Av1GrainMark, ThoseThisRunMadeAreMarkedAsThePairSays) {
    ASSERT_EQ(request.metrics.size(), 2u);
    const std::size_t all = request.metrics.size();
    EXPECT_EQ(saved(made("av1", av1, false, std::nullopt)), std::pair(true, all));
    EXPECT_EQ(saved(made("av1", av1, true, std::nullopt)), std::pair(false, all));  // left out: its own identity
    EXPECT_EQ(saved(made("av1", 0u, false, std::nullopt)), std::pair(false, all));   // no grain
    EXPECT_EQ(saved(made("hevc", std::nullopt, false, std::nullopt)), std::pair(false, all));
    EXPECT_EQ(saved(made("av2", unsigned(film_grain_av2), false, std::nullopt)), std::pair(false, all));  // other grain
    // Grain not known (a scan that failed): decoded as dav1d decodes it, so
    // marked and taken.
    EXPECT_EQ(saved(made("av1", std::nullopt, false, std::nullopt)), std::pair(true, all));
}

TEST_F(Av1GrainMark, KeptOnesStayAsSavedAndNeverUnmarkASavedOne) {
    const std::size_t all = request.metrics.size();
    // Kept from an earlier result: as it was saved.
    EXPECT_EQ(saved(made("av1", av1, false, false)),std::pair(false, marks_count ? 0 : all));
    EXPECT_EQ(saved(made("av1", std::nullopt, false, true)), std::pair(true, all));
    // A run file's scores (unmarked) stored again over the marked ones: the
    // saved ones keep their mark, and still load everywhere; over unusable
    // ones they are written.
    saved(made("av1", av1, false, std::nullopt));
    const std::filesystem::path again = store(made("av1", av1, false, false));
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(again)) {
        if (entry.path().extension() == ".npz") {
            const nlohmann::json metadata =
                nlohmann::json::parse(*npy_text_value(read_npz(entry.path())->at("metadata")));
            EXPECT_EQ(metadata.value("av1_grain_dav1d", 0), 1) << entry.path().filename().string();
        }
    }
    EXPECT_EQ(loaded(), all);
    // A marked file of another format (unusable) is replaced as before.
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(again)) {
        if (entry.path().extension() == ".npz") {
            std::map<std::string, NpyArray> arrays = *read_npz(entry.path());
            nlohmann::json metadata = nlohmann::json::parse(*npy_text_value(arrays.at("metadata")));
            metadata["format_version"] = -1;
            arrays["metadata"] = npy_text(metadata.dump());
            std::ofstream(entry.path(), std::ios::binary | std::ios::trunc)
                << npz_bytes({arrays.begin(), arrays.end()});
        }
    }
    store(made("av1", av1, false, false));
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(again)) {
        if (entry.path().extension() == ".npz") {
            const nlohmann::json metadata =
                nlohmann::json::parse(*npy_text_value(read_npz(entry.path())->at("metadata")));
            EXPECT_NE(metadata.value("format_version", -1.0), -1.0) << entry.path().filename().string();
            EXPECT_FALSE(metadata.contains("av1_grain_dav1d")) << entry.path().filename().string();
        }
    }
}

TEST_F(Av1GrainMark, OnlyMarkedOnesCountOutsideWindows) {
    const std::size_t all = request.metrics.size();
    // A context saved before 2.3 (no film grain written) asks for the mark
    // outside Windows: the same unmarked scores no longer load there.
    const std::filesystem::path directory = store(made("hevc", std::nullopt, false, std::nullopt));
    test::edit_json(directory / "context.json",
                    [](nlohmann::json& context) { context["distorted_info"]["codec_name"] = "av1"; });
    EXPECT_EQ(loaded(), marks_count ? 0 : all);
    // An AV1 video's grain in another shape: not known either. A video with no codec named makes the context unreadable
    // on every system (video_info_from_dict): nothing loads.
    for (const auto& [change, expected] :
         std::vector<std::pair<std::function<void(nlohmann::json&)>, std::size_t>>{
             {[](nlohmann::json& info) { info["film_grain"] = "av1"; }, marks_count ? 0 : all},
             {[](nlohmann::json& info) { info.erase("codec_name"); }, 0}}) {
        test::edit_json(directory / "context.json",
                        [&change](nlohmann::json& context) { change(context["distorted_info"]); });
        EXPECT_EQ(loaded(), expected);
    }

    // A run's scores kept for its next run: outside Windows not a run file's
    // (unmarked) of such a pair; this session's (nothing) and marked ones are.
    const auto kept = [&](const ComparisonResult& result) {
        return reusable_keys(result, request.metrics, request.metric_backends,
                             [](const std::string&) { return true; }, {})
            .size();
    };
    const std::size_t keepable = kept(made("hevc", std::nullopt, false, false));
    ASSERT_GT(keepable, 0u);
    EXPECT_EQ(kept(made("av1", av1, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(made("av1", std::nullopt, false, false)), marks_count ? 0 : keepable);
    EXPECT_EQ(kept(made("av1", av1, false, std::nullopt)), keepable);
    EXPECT_EQ(kept(made("av1", av1, false, true)), keepable);
}

// A pair with H.264 in a lossless 4:4:4 profile, which NVIDIA's GPUs before
// the RTX 50 series decoded to other pictures (9f983c8), or of no known
// profile (a context saved before 2.3) where the video read now has none
// either, loads only the scores saved since; one with other H.264 loads
// every score, also from a context that has no profile.
TEST(MetricCache, ALosslessH264PairsScoresSavedBeforeExactDecodingAreCalculatedAgain) {
    test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    scores.result.distorted_info.codec_name = "h264";
    // How many scores load when the test video's profile was `saved_as` and
    // the comparison's context then says `now` (nothing: not recorded), with
    // the video read now as `read_now`.
    const auto loaded_after = [&](const std::string& saved_as, const std::optional<std::string>& now,
                                  const std::string& read_now = "") {
        scores.request.recipe.distorted_profile = read_now;
        scores.result.distorted_info.profile = saved_as;
        test::edit_json(scores.save("t.mp4") / "context.json", [&now](nlohmann::json& context) {
            if (now) {
                context["distorted_info"]["profile"] = *now;
            } else {
                context["distorted_info"].erase("profile");
            }
        });
        const auto loaded = scores.load("t.mp4");
        return loaded ? loaded->first.metric_results.keys().size() : 0;
    };
    const std::size_t all = loaded_after("High", "High");
    EXPECT_EQ(all, scores.request.metrics.size());
    EXPECT_EQ(loaded_after("High", "High 4:4:4 Predictive"), 0U);  // saved as by a build without the mark
    EXPECT_EQ(loaded_after("High", std::nullopt), 0U);
    EXPECT_EQ(loaded_after("High", std::nullopt, "High 10"), all);  // a context of before v2.1
    EXPECT_EQ(loaded_after("High", std::nullopt, "High 4:4:4 Predictive"), 0U);
    EXPECT_EQ(loaded_after("High 4:4:4 Predictive", "High 4:4:4 Predictive"), all);
}

// Which saved scores answer a request: made by a compatible implementation
// (on the GPU, by the request's Vship build), and not known to be wrong;
// and where a perceptual metric's score counts.
TEST(MetricCache, AnswersAsThePythonApp) {
    const nlohmann::json reference = test::load_reference("metric_cache.json");
    for (const nlohmann::json& item : reference.at("answers")) {
        VmafOptions options;
        const VshipBuild build = vship_build_from(item.value("vship_build", std::string("vship-fast")));
        options.devices.set("ssimulacra2", device_of_build(build));
        const AnalysisRequest request =
            analysis_request(options, {"ssimulacra2", "xpsnr", "vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        std::vector<ColourTags> infos;
        for (const nlohmann::json& info : item.at("infos")) {
            infos.push_back({info.at("pix_fmt"), info.at("color_transfer"), {}, {}, {}, 0});  // no siting, matrix, range
        }
        EXPECT_EQ(answers(*request.metric(item.at("key")), test::provenance_from(item.at("provenance")), infos, false),
                  item.at("answers").get<bool>())
            << item.dump();
    }
    for (const nlohmann::json& item : reference.at("made_as_chosen")) {
        const bool can = item.at("gpu_can_score");
        MetricProvenance made;
        made.compute_backend = item.at("produced");
        EXPECT_EQ(made_as_chosen(item.at("key"), device_or_none(item.at("choice")), made,
                                 [can](const std::string&) { return can; }),
                  item.at("counts").get<bool>())
            << item.dump();
    }
    const ComparisonResult result = test::result_from(reference.at("reusable").at("result"));
    for (const nlohmann::json& item : reference.at("reusable").at("cases")) {
        const AnalysisRequest asked = test::request_from(item);
        const bool can = item.at("gpu_can_score");
        const MetricResultSet kept = reusable(result, asked.metrics, item.at("backends"),
                                              [can](const std::string&) { return can; },
                                              colour_tags(result.source_info, result.distorted_info));
        EXPECT_EQ(nlohmann::json(kept.keys()), item.at("kept")) << item.dump();
    }
}

// A GPU score of Vship 5.1 (v2.1's) is kept for a video set to Vship 5.1.2,
// but for a pair a later colour fix reads otherwise: with two guessed
// matrices or its chroma apart, for a score made before those fixes, or with
// a full-range gray video saved before "/4" (its mappings before cannot
// tell scores made before the gray fix). Vship-fast's scores are kept for a video set to
// Vship-fast; neither build's answers the other's. A CPU score saved before
// 8-bit videos were converted to RGB precisely is calculated again for a
// pair with an 8-bit video; one saved before an untagged pair was read with
// one colour matrix, for a pair whose heights gave the videos different
// guesses; the rest are kept, whichever the build.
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
    gpu.parameters["color_tags"] = nlohmann::json(score_identity::vship_colour_tags_unlent).dump();
    EXPECT_FALSE(answers(spec, gpu, full_gray, false));
    gpu.parameters["color_tags"] = nlohmann::json(score_identity::vship_colour_tags).dump();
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
    cpu.parameters["color_tags"] = nlohmann::json(score_identity::cpu_colour_tags_8_bit_rgb).dump();
    EXPECT_TRUE(answers(spec, cpu, ten_bit(guessed_apart), false));
    EXPECT_FALSE(answers(spec, cpu, guessed_alike, false));  // 8-bit
    cpu.parameters["color_tags"] = nlohmann::json(score_identity::cpu_colour_tags).dump();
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

// Two untagged videos are read with the reference's guess, and one untagged
// video with the other's tag.
TEST(MetricCache, AnUntaggedPairIsReadWithOneMatrix) {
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
}

// A video without colour tags is read with the other's, whichever it is; a
// score saved before that is calculated again only where that reads it
// otherwise.
TEST(MetricCache, AnUntaggedVideoIsReadWithTheOthersColours) {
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

    for (const auto& [source_read, distorted_read] :
         {with_shared_colours(hlg, untagged), with_shared_colours(untagged, hlg)}) {
        EXPECT_EQ(source_read.color_transfer, "arib-std-b67");
        EXPECT_EQ(distorted_read.color_transfer, "arib-std-b67");
        EXPECT_EQ(distorted_read.color_primaries, "bt2020");
        EXPECT_EQ(distorted_read.color_space, "bt2020nc");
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
                                  {"color_tags", nlohmann::json(score_identity::vship_colour_tags_unlent).dump()}}};
    EXPECT_FALSE(answers(spec, saved, colour_tags(hlg, untagged), false));
    EXPECT_TRUE(answers(spec, saved, colour_tags(hlg, hlg), false));
}

// What each request loads from a comparison folder that a version before v2.1 saved: the same scores, frames and
// provenance, and nothing where it finds none.
TEST(MetricCache, LoadsThePythonAppsSavedScores) {
    const nlohmann::json saved = test::load_reference("metric_cache.json").at("saved");
    const test::Folder folder;
    const std::filesystem::path base = folder / "cache";
    lay_saved_scores(folder, base, test::request_from(saved.at("loads").at(0)).recipe);
    for (const nlohmann::json& item : saved.at("loads")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const AnalysisRequest request = test::request_from(item);
        expect_loaded(load_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, request.metrics,
                                  request.metric_backends),
                      item.at("loaded"), saved.at("label"));
    }
}

// What the window finds for a row in saved scores of before v2.1: the scores its ticked metrics ask for, every other
// score it can show (displayable_metric_specs), and CVVDP's scores for other displays.
TEST(MetricCache, FindsWhatTheWindowShowsAsThePythonApp) {
    const nlohmann::json saved = test::load_reference("metric_cache.json").at("saved");
    const test::Folder folder;
    const std::filesystem::path base = folder / "cache";
    lay_saved_scores(folder, base, test::request_from(saved.at("window_loads").at(0)).recipe);
    for (const nlohmann::json& item : saved.at("window_loads")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const AnalysisRequest request = test::request_from(item);
        const std::vector<MetricRequestSpec> shown =
            displayable_metric_specs(test::options_from(item.at("options")), test::cvvdp_from(item));
        std::vector<std::string> identities;
        for (const MetricRequestSpec& spec : shown) {
            identities.push_back(python_json_compact(spec.identity()));
        }
        EXPECT_EQ(nlohmann::json(identities), item.at("displayable"));
        expect_loaded(load_result(base, folder / "s.mp4", folder / "t.mp4", request.recipe, request.metrics,
                                  request.metric_backends, shown),
                      item.at("loaded"), saved.at("label"));
        const std::optional<OtherCvvdpScores> others =
            other_cvvdp_scores(base, folder / "s.mp4", folder / "t.mp4", request.recipe, request.metrics, shown);
        const nlohmann::json& expected = item.at("other_cvvdp");
        ASSERT_EQ(others.has_value(), !expected.is_null());
        if (others) {
            EXPECT_EQ(others->parameters, expected.at("parameters"));
            ASSERT_EQ(others->scores.size(), expected.at("scores").size());
            for (std::size_t i = 0; i < others->scores.size(); ++i) {
                EXPECT_EQ(nlohmann::json(others->scores[i].first.parameters()),
                          expected.at("scores")[i].at("parameters"));
                EXPECT_EQ(others->scores[i].second, *test::reference_number(expected.at("scores")[i].at("score")));
            }
        }
    }
}

// What Recalculate leaves of saved scores of before v2.1: each request's scores go, with those that would answer it,
// and the folder with its last score.
TEST(MetricCache, ClearsAsThePythonApp) {
    const nlohmann::json clears = test::load_reference("metric_cache.json").at("saved").at("clears");
    for (const nlohmann::json& item : clears) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const test::Folder folder;
        const std::filesystem::path base = folder / "cache";
        const AnalysisRequest request = test::request_from(item);
        lay_saved_scores(folder, base, request.recipe);
        EXPECT_EQ(clear_metrics(base, folder / "s.mp4", folder / "t.mp4", request.recipe, request.metrics),
                  item.at("removed").get<int>());
        std::vector<std::string> left;
        const std::filesystem::path directory =
            recipe_directory(base, folder / "s.mp4", folder / "t.mp4", request.recipe);
        std::error_code error;
        for (std::filesystem::directory_iterator entry(directory, error);
             !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
            left.push_back(platform::path_text(entry->path().filename()));
        }
        std::sort(left.begin(), left.end());
        EXPECT_EQ(nlohmann::json(left), item.at("left"));
    }
}

// A VMAF from the saved scores has the model its own file says it was made
// with, and the choice of the request it answers, whatever was saved after
// it: CVVDP alone (no model), or VMAF with another model chosen. Each save
// rewrites context.json with the models of the result being saved.
TEST(MetricCache, ASavedVmafKeepsTheModelItWasMadeWith) {
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const ComparisonResult made = test::result_from(test::load_reference("metric_cache.json").at("stored").at("result"));
    const std::string standard = "version=vmaf_v0.6.1";
    const std::string four_k = "version=vmaf_4k_v0.6.1";
    using Models = std::pair<std::string, std::optional<std::string>>;
    // Saves VMAF made with `model` for this model choice; with no model,
    // CVVDP alone.
    const auto save = [&](const std::string& choice, const std::string& model) {
        VmafOptions options;
        options.model_choice = choice;
        ComparisonResult result = made;
        result.metric_results = MetricResultSet();
        result.model = model;
        if (model.empty()) {
            result.model_choice.reset();
            result.metric_results.add(*made.metric_results.sequence("cvvdp"));
        } else {
            result.model_choice = choice;
            FrameMetricResult vmaf = *made.metric_results.frame("vmaf");
            vmaf.provenance.parameters["model"] = nlohmann::json(model).dump();
            result.metric_results.add(vmaf);
        }
        const AnalysisRequest request = analysis_request(options, {model.empty() ? "cvvdp" : "vmaf"}, {},
                                                         CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        store_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe, result, "t", request.metrics);
    };
    const auto load = [&](const std::string& choice) {
        VmafOptions options;
        options.model_choice = choice;
        const AnalysisRequest request =
            analysis_request(options, {"vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{});
        const auto loaded = load_result(folder / "cache", folder / "s.mp4", folder / "t.mp4", request.recipe,
                                        request.metrics, request.metric_backends);
        return loaded ? Models(loaded->first.model, loaded->first.model_choice) : Models();
    };

    save(four_k, four_k);
    save(four_k, "");  // another display's CVVDP alone, saved last
    EXPECT_EQ(load(four_k), Models(four_k, four_k));
    save(standard, standard);  // VMAF with another model, saved last
    EXPECT_EQ(load(four_k), Models(four_k, four_k));
    EXPECT_EQ(load(standard), Models(standard, standard));
}

// A run takes a saved VMAF only from the file its request reads: one made
// with the 4K model never stands for the standard model's, though made by
// the same engine on the same device (Saved Results' "the one the Videos tab
// would use" picked the newer 4K score of a 640x360 comparison).
TEST(MetricCache, ARunTakesOnlyTheFileItsRequestReads) {
    const auto spec_for = [](const std::string& model) {
        VmafOptions options;
        options.model_choice = model;
        return analysis_request(options, {"vmaf"}, {}, CvvdpSettings{}, VideoInfo{}, VideoInfo{}).metrics.at(0);
    };
    const MetricRequestSpec standard = spec_for("version=vmaf_v0.6.1");
    const MetricRequestSpec four_k = spec_for("version=vmaf_4k_v0.6.1");
    MetricProvenance made;
    made.compute_backend = "gpu";
    made.implementation_compatibility_id = standard.implementation_compatibility_id;
    const std::filesystem::path folder = "comparison";
    const auto takes = [&](const MetricRequestSpec& asked, const MetricRequestSpec& saved) {
        return run_takes(folder, asked, metric_path(folder, saved), made, std::nullopt,
                         [](const std::string&) { return true; }, {}, false);
    };
    EXPECT_TRUE(takes(standard, standard));
    EXPECT_FALSE(takes(standard, four_k));
    EXPECT_TRUE(takes(four_k, four_k));
}

// A SSIMULACRA2 request that leaves the device open reads each
// implementation's own file: a run with a GPU takes the GPU's score from its
// file, and the CPU's only where the GPU cannot calculate it (the Saved
// Results pick took neither, and fell back to the newest).
TEST(MetricCache, ARunTakesAPerceptualScoreFromItsImplementationsFile) {
    const MetricRequestSpec asked = analysis_request(VmafOptions{}, {"ssimulacra2"}, automatic_metric_backends,
                                                     CvvdpSettings{}, VideoInfo{}, VideoInfo{})
                                        .metrics.at(0);
    const std::filesystem::path folder = "comparison";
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

// A 3-SSIM score saved by either device answers a run that asks for the other: their scores are the same, and a PC
// whose GPU cannot make them would otherwise calculate them again on every run.
TEST(MetricCache, A3SsimScoreOfEitherDeviceAnswersForBoth) {
    const nlohmann::json stored = test::load_reference("metric_cache.json").at("stored");
    const test::Folder folder;
    touch(folder / "s.mp4", "s");
    touch(folder / "t.mp4", "t");
    const auto request_on = [](bool gpu) {
        VmafOptions options;
        options.devices.set("3ssim", gpu ? MetricDevice::gpu : MetricDevice::cpu);
        return analysis_request(options, {"3ssim"}, automatic_metric_backends, CvvdpSettings{}, VideoInfo{},
                                VideoInfo{});
    };
    for (const bool made_on_gpu : {true, false}) {
        const AnalysisRequest saving = request_on(made_on_gpu);
        ComparisonResult result = test::result_from(stored.at("result"));
        FrameMetricResult score = *result.metric_results.frame("ssimulacra2");
        score.key = "3ssim";
        score.provenance = {"3ssim", "structural-v2", made_on_gpu ? "gpu" : "cpu", score_identity::structural("3ssim"),
                            {{"coverage_step", "1"}}};
        result.metric_results = MetricResultSet();
        result.metric_results.add(score);
        const std::filesystem::path base = folder / (made_on_gpu ? "by_gpu" : "by_cpu");
        store_result(base, folder / "s.mp4", folder / "t.mp4", saving.recipe, result, "t", saving.metrics);

        const AnalysisRequest asking = request_on(!made_on_gpu);
        const auto read = load_result(base, folder / "s.mp4", folder / "t.mp4", asking.recipe, asking.metrics,
                                      asking.metric_backends);
        ASSERT_TRUE(read);
        EXPECT_TRUE(read->first.metric_results.has("3ssim"));
    }
}

// Arrays come back from an .npz file as they went in, text past ASCII too,
// and a file that is not one reads as none.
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

// An array numpy saved in Fortran order, its header's keys in numpy's order
// (fortran_order before shape): refused where it has two dimensions, whose
// values would be read in the wrong order; one dimension has only one order.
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
        std::vector<std::string> ids;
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

// Settings > Saved Results' rule for a metric's several saved scores: the
// one the Videos tab would use (else the newest), the newest, or the one the
// newest app made; the device's and engine's first; never one that can't be
// read or is out of date.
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

// A comparison's files of a metric: each read for how it was made (the window's Saved Results and the command
// line's saved show), one out of date never picked, a metric with one file not read.
TEST(SavedResults, PicksAComparisonsScoreByTheRule) {
    using std::chrono::hours;
    const auto now = std::chrono::system_clock::now();
    SavedComparison saved;
    saved.scores = {{"vmaf_new", "vmaf", now, 0},
                    {"vmaf_outdated_gpu", "vmaf", now - hours(1), 0},
                    {"vmaf_old_gpu", "vmaf", now - hours(2), 0},
                    {"psnr_only", "psnr", now, 0}};
    std::map<std::filesystem::path, SavedScore> scores;
    for (const auto& [file, device] : {std::pair{"vmaf_new", "cpu"}, {"vmaf_outdated_gpu", "gpu"},
                                       {"vmaf_old_gpu", "gpu"}}) {
        FrameMetricResult metric;
        metric.provenance.compute_backend = device;
        scores[file] = SavedScore{metric, std::string(file) == "vmaf_outdated_gpu"};
    }
    std::vector<std::filesystem::path> read;
    const auto score_of = [&](const std::filesystem::path& file) -> const SavedScore* {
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

// PF-22: a folder's start replaced in a path, a whole name of it only, either
// separator, and on Windows any case.
TEST(MetricCache, ARelocatedPathTakesTheNewFolderForTheOld) {
    const auto moved = [](const char* path, const char* from, const char* to) {
        const std::optional<std::filesystem::path> found = relocated_path(path, from, to);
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

// PF-22: saved results whose files moved are rewritten to their new paths
// only where the file there is the one scored (its sampled hash); one with
// another file there is left as it is. A rewritten one keeps its saved
// date, is listed with its reference found at its new path, and its scores
// are found by the new paths.
TEST(MetricCache, RelocatedResultsFollowTheirFilesWhereTheyAreTheSame) {
    const test::SavedScores scores({"vmaf", "cvvdp"});  // one by frame, one by second
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path old_folder = folder / "old";
    const std::filesystem::path new_folder = folder / "new";
    scores.save("old/a.mp4", "old/r.mp4", "a.mp4");
    scores.save("old/b.mp4", "old/r.mp4", "b.mp4");
    std::filesystem::create_directories(new_folder);
    for (const char* name : {"r.mp4", "a.mp4"}) {
        copy_keeping_time(old_folder / name, new_folder / name);
    }
    touch(new_folder / "b.mp4", "another encode");  // not the one scored
    std::filesystem::remove_all(old_folder);
    const std::vector<SavedComparison> before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 2u);

    const std::vector<PlannedRelocation> plan = plan_relocation(before, old_folder, new_folder);
    ASSERT_EQ(plan.size(), 2u);
    std::map<std::string, const PlannedRelocation*> by_label;
    for (const PlannedRelocation& planned : plan) {
        by_label[planned.label] = &planned;
    }
    EXPECT_TRUE(by_label.at("a.mp4")->verified());
    EXPECT_EQ(by_label.at("b.mp4")->reference.check, RelocationCheck::same_file);
    EXPECT_EQ(by_label.at("b.mp4")->test.check, RelocationCheck::different_file);
    EXPECT_FALSE(by_label.at("b.mp4")->verified());
    const std::vector<RelocationResult> done = relocate_saved(plan);
    for (std::size_t i = 0; i < plan.size(); ++i) {
        EXPECT_EQ(done[i], plan[i].label == "a.mp4" ? RelocationResult::rewritten : RelocationResult::not_verified)
            << plan[i].label;
    }

    for (const SavedComparison& listed : list_saved_comparisons(cache)) {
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
    const auto moved = scores.load("new/a.mp4", "new/r.mp4");
    ASSERT_TRUE(moved);
    EXPECT_EQ(moved->first.metric_results.keys().size(), scores.request.metrics.size());
}

// The break-it pass (2026-12-02): a relative new folder is of the current
// folder, never written into the saved results as it is; and a file
// replaced between the preview and the rewrite is not vouched for.
TEST(MetricCache, ARelocationWritesAbsolutePathsOfTheFilesItChecked) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    scores.save("old/a.mp4", "old/r.mp4", "a.mp4");
    scores.save("old/b.mp4", "old/r.mp4", "b.mp4");
    std::filesystem::create_directories(folder / "new");
    for (const char* name : {"r.mp4", "a.mp4", "b.mp4"}) {
        copy_keeping_time(folder / "old" / name, folder / "new" / name);
    }
    const std::filesystem::path was = std::filesystem::current_path();
    std::filesystem::current_path(folder.path());
    const std::vector<PlannedRelocation> plan = plan_relocation(list_saved_comparisons(cache), "old", "new");
    std::filesystem::current_path(was);
    ASSERT_EQ(plan.size(), 2u);
    for (const PlannedRelocation& planned : plan) {
        EXPECT_TRUE(planned.verified()) << planned.label;
        EXPECT_TRUE(planned.test.to.is_absolute()) << planned.label;
    }
    touch(folder / "new" / "b.mp4", "written again since the preview");
    const std::vector<RelocationResult> done = relocate_saved(plan);
    for (std::size_t i = 0; i < plan.size(); ++i) {
        EXPECT_EQ(done[i], plan[i].label == "a.mp4" ? RelocationResult::rewritten : RelocationResult::changed_since)
            << plan[i].label;
    }
    for (const SavedComparison& listed : list_saved_comparisons(cache)) {
        // As resolved: on macOS the relative "new" is written as /private/var/..., the test folder's /var/... resolved.
        EXPECT_EQ(identity_path(listed.distorted.parent_path()),
                  identity_path(folder / (listed.label == "a.mp4" ? "new" : "old")))
            << listed.label;
    }
}

// The Relocate dialog's Stop cancels its preview's token: a plan whose
// token is cancelled ends with nothing planned.
TEST(MetricCache, ARelocationPlanCancelledPlansNothing) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    scores.save("old/a.mp4", "old/r.mp4");
    const std::vector<SavedComparison> saved = list_saved_comparisons(scores.cache);
    EXPECT_EQ(plan_relocation(saved, folder / "old", folder / "new").size(), 1u);
    CancelToken cancel;
    cancel.cancel();
    EXPECT_TRUE(plan_relocation(saved, folder / "old", folder / "new", {}, cancel).empty());
}

// Relocate files vouches for a file at its new path by the lookups' rule: its
// sampled hash, and its size and time those recorded (2 s apart at most, as
// a FAT disk keeps them), or, with streams read, its whole stream the one
// recorded. One with the same samples written since (another time, no
// stream to tell) is not rewritten: it may be changed between them.
TEST(MetricCache, RelocateVouchesOnlyForAFileAsScored) {
    const test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    const std::filesystem::path old_folder = folder / "old";
    const std::filesystem::path new_folder = folder / "new";
    const std::filesystem::file_time_type scored = fine_time(folder.write("old/a.mp4", "the test video"));
    scores.save("old/a.mp4", "old/r.mp4");
    std::filesystem::create_directories(new_folder);
    copy_keeping_time(old_folder / "r.mp4", new_folder / "r.mp4");
    copy_keeping_time(old_folder / "a.mp4", new_folder / "a.mp4");
    const auto test_check = [&] {
        const std::vector<PlannedRelocation> plan = plan_relocation(list_saved_comparisons(cache), old_folder,
                                                                    new_folder);
        EXPECT_EQ(plan.size(), 1u);
        EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
        return plan.empty() ? RelocationCheck::not_found : plan.front().test.check;
    };
    std::filesystem::last_write_time(new_folder / "a.mp4", on_fat(scored));  // a FAT disk's 2 s
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
    std::filesystem::last_write_time(new_folder / "a.mp4", scored + std::chrono::hours(1));
    EXPECT_EQ(test_check(), RelocationCheck::written_since);
    EXPECT_EQ(relocate_saved(plan_relocation(list_saved_comparisons(cache), old_folder, new_folder)).front(),
              RelocationResult::not_verified);

    // Its stream recorded, and streams read: the stream decides, another
    // stream being another file.
    bool same_stream = true;
    const test::FingerprintersOff off_at_the_end;
    set_stream_fingerprinter([&same_stream](const std::filesystem::path& file, int,
                                            const CancelToken&) -> std::optional<std::string> {
        const std::string name = platform::path_text(file.filename());
        return same_stream || name != "a.mp4" ? name : platform::path_text(file);  // the test video's alone
    });
    ASSERT_TRUE(record_streams(cache, old_folder / "a.mp4"));
    same_stream = false;
    EXPECT_EQ(test_check(), RelocationCheck::different_file);
    same_stream = true;
    std::filesystem::last_write_time(new_folder / "a.mp4", scored + std::chrono::hours(2));  // read again
    EXPECT_EQ(test_check(), RelocationCheck::same_file);
}

// A resolution test moves with its reference: its test video has no file of
// its own (a made-up path beside the reference's), so it is known as a test
// by what its save recorded, its new path made as a new test's would be, and
// it is written as a new save writes it (the reference's file as the test
// video's, not the made-up path's "no file" identity).
TEST(MetricCache, ARelocatedResolutionTestFollowsItsReference) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    const std::filesystem::path& cache = scores.cache;
    ResampleTarget target{1280, "720p"};
    target.scaler = "lanczos";
    scores.request.recipe.resample_test = target;
    const std::filesystem::path old_folder = folder / "old";
    const std::filesystem::path new_folder = folder / "new";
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
    std::filesystem::create_directories(new_folder);
    copy_keeping_time(old_folder / "r.mp4", new_folder / "r.mp4");
    std::filesystem::remove_all(old_folder);
    const std::vector<SavedComparison> before = list_saved_comparisons(cache);
    ASSERT_EQ(before.size(), 1u);

    const std::vector<PlannedRelocation> plan = plan_relocation(before, old_folder, new_folder);
    ASSERT_EQ(plan.size(), 1u);
    const std::filesystem::path test_path = synthetic_resample_distorted_path(new_folder / "r.mp4", target);
    EXPECT_EQ(plan[0].reference.check, RelocationCheck::same_file);
    EXPECT_TRUE(plan[0].test.moves);
    EXPECT_EQ(plan[0].test.check, RelocationCheck::follows_reference);
    EXPECT_EQ(plan[0].test.to, test_path);
    EXPECT_TRUE(plan[0].verified());
    EXPECT_EQ(relocate_saved(plan), std::vector<RelocationResult>{RelocationResult::rewritten});

    const std::vector<SavedComparison> after = list_saved_comparisons(cache);
    ASSERT_EQ(after.size(), 1u);
    EXPECT_EQ(after[0].source, new_folder / "r.mp4");
    EXPECT_EQ(after[0].distorted, test_path);
    EXPECT_TRUE(after[0].reference_found);
    const nlohmann::json identity = test::read_json(after[0].folder / "identity.json");
    EXPECT_EQ(identity["distorted"]["path"], file_identity(new_folder / "r.mp4"));
    EXPECT_EQ(identity["distorted"]["path"], identity["source"]["path"]);
    const nlohmann::json context = test::read_json(after[0].folder / "context.json");
    EXPECT_EQ(platform::path_from_text(context["distorted_info"]["path"].get<std::string>()), new_folder / "r.mp4");
    EXPECT_TRUE(scores.load("new/r.mp4", "new/r.mp4"));
}

// Saved Results' reports: a comparison whose files are as scored is healthy;
// one whose test video was written again since is stale (and its score file
// of an older format named, its metric missing from the Card as one never
// scored is); one with both files gone is lost (and its two score files that
// can't be read, one cut short and one with no score in it, named as an older
// format's is: the rest is still read); the same two files saved
// under two recipes are each other's duplicates (one of a range: partial). The
// time to score what is missing comes from the speeds given, and is unknown
// for a metric with none.
TEST(MetricCache, ReportsTellEachSavedComparisonsHealthAndGaps) {
    test::SavedScores scores;
    const test::Folder& folder = scores.folder;
    std::map<std::string, std::filesystem::path> saved;
    for (const std::string name : {"healthy", "stale", "lost", "twice"}) {
        saved[name] = scores.save(name + ".mp4", name + "_ref.mp4", name);
    }
    scores.request.recipe.range_end = 30;
    scores.save("twice.mp4", "twice_ref.mp4", "twice");
    touch(folder / "stale.mp4", "written again since, at another size");
    std::filesystem::remove(folder / "lost_ref.mp4");
    std::filesystem::remove(folder / "lost.mp4");
    const nlohmann::json old_metadata{{"format_version", 1}, {"kind", "frame"}, {"key", "psnr"}, {"provenance", {}}};
    std::ofstream(saved["stale"] / "psnr_0123456789abcdef.npz", std::ios::binary)
        << npz_bytes({{"metadata", npy_text(old_metadata.dump())}});
    std::ofstream(saved["lost"] / "ssim_0123456789abcdef.npz", std::ios::binary) << "PK cut short";
    nlohmann::json no_score = old_metadata;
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
    EXPECT_EQ(health["stale"]->older_format, std::vector<std::string>{"psnr"});
    EXPECT_EQ(health["lost"]->older_format, (std::vector<std::string>{"psnr", "ssim"}));
    EXPECT_EQ(card["lost"]->missing, (std::vector<std::string>{"psnr", "ssim"}));
    EXPECT_EQ(health["twice"]->duplicates, std::vector<std::string>{health["twice (range)"]->id});
    EXPECT_EQ(health["twice (range)"]->duplicates, std::vector<std::string>{health["twice"]->id});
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
    EXPECT_EQ(scored.missing, (std::vector<std::string>{"psnr", "ssim"}));
    EXPECT_FALSE(scored.fill.seconds);  // neither has a speed
    EXPECT_EQ(scored.fill.unknown, (std::vector<std::string>{"psnr", "ssim"}));
    EXPECT_EQ(estimate_text(scored.fill), "unknown");

    // A speed of PSNR's on the CPU, at a quarter of the pixels: scaled up to the reference's.
    speeds.add("psnr", SpeedSample{Device::cpu, 960LL * 540, 0.001, speed_machine(pc, Device::cpu)});
    SavedAudit again = audit;
    audit_gaps(again, options);
    const CardRow& filled = again.card[static_cast<std::size_t>(&scored - audit.card.data())];
    ASSERT_GT(filled.reference_frames, 0);
    ASSERT_TRUE(filled.fill.seconds);
    EXPECT_DOUBLE_EQ(*filled.fill.seconds, 0.004 * static_cast<double>(filled.reference_frames));
    EXPECT_EQ(filled.fill.unknown, std::vector<std::string>{"ssim"});
    EXPECT_NE(estimate_text(filled.fill).find(" + unknown (SSIM)"), std::string::npos);
    EXPECT_FALSE(health["stale"]->rescore.nothing());  // its older PSNR to score again, its speed unknown then
}

// This PC's speeds: each done pass of a run gives each of its metrics its
// seconds a frame (pauses left out, shared by the pass's metrics; a YUV
// metric's planes ride with it); a failed or empty pass gives none. An
// estimate takes the median at the nearest size, scaled to the size asked,
// on the device asked where it has samples there, else on the other. The
// newest 50 are kept, and they are read back as written. Speeds are of the
// machine they were timed on: the same board with another CPU or GPU (an
// upgrade, or back again) estimates from its own runs only, and a device
// whose model isn't known keeps no speed. The GPU is the one a run scores on,
// named without a GPU check (#385's review: one scoring only VMAF on the GPU
// may never have a Vship probe answer): the GPU chosen, else every GPU listed.
// Where a metric runs is the run's own plan's, from Settings' routes.
TEST(MetricCache, SharedEstimatesDoNotAgeOutAnObservedSoloPass) {
    MachineFacts machine;
    machine.cpu = "test";
    machine.scoring_gpu = "test";
    const auto gpu = speed_machine(machine, Device::gpu);
    SpeedHistory history;
    PassState pass;
    pass.metrics = {{"psnr", Device::gpu}};
    history.add("psnr", {Device::gpu, 100, 0.3, gpu, true});
    EXPECT_EQ(history.estimate(pass, 100, machine)->basis, SpeedBasis::shared);
    history.add("psnr", {Device::gpu, 100, 0.01, gpu});
    for (std::size_t i = 0; i < SpeedHistory::samples_kept + 1; ++i)
        history.add("psnr", {Device::gpu, 100, 0.3, gpu, true});
    const auto loaded = SpeedHistory::from_json(history.to_json());
    const auto prediction = loaded.estimate(pass, 100, machine);
    ASSERT_TRUE(prediction);
    EXPECT_EQ(prediction->basis, SpeedBasis::solo);
    EXPECT_DOUBLE_EQ(prediction->seconds_per_frame, 0.01);
    EXPECT_EQ(loaded.estimate_metric("psnr", Device::cpu, 100, machine)->basis, SpeedBasis::other_device);
    pass.metrics.push_back({"vmaf", Device::gpu});
    EXPECT_FALSE(loaded.estimate(pass, 100, machine));
}

TEST(MetricCache, SpeedsAreKeptFromRunsAndScaledToTheVideo) {
    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    pc.scoring_gpu = "GeForce RTX 3060 Ti";
    RunFacts facts;
    facts.settings.source.width = 1920;
    facts.settings.source.height = 1080;
    PassTiming done{TaskKind::gpu_vmaf,
                    {"vmaf", "psnr_yuv", "psnr_yuv_y"},
                    Device::gpu,
                    12.0,
                    2.0,
                    std::nullopt,
                    250,
                    25.0,
                    "done",
                    std::nullopt,
                    {}};
    PassTiming failed = done;
    failed.end = "failed";
    PassTiming empty = done;
    empty.metric_keys = {"ssim"};
    empty.frames = 0;
    facts.passes = {done, failed, empty};
    SpeedHistory speeds;
    speeds.add_run(facts, pc);
    constexpr long long hd = 1920LL * 1080;
    EXPECT_DOUBLE_EQ(*speeds.seconds_per_frame("vmaf", Device::gpu, hd, pc), 10.0 / 250 / 2);
    EXPECT_DOUBLE_EQ(*speeds.seconds_per_frame("psnr_yuv", Device::cpu, hd, pc), 10.0 / 250 / 2);  // no CPU sample
    EXPECT_FALSE(speeds.seconds_per_frame("psnr_yuv_y", Device::gpu, hd, pc));
    // The whole pass, by its metrics and their places, at the speed it had once it ran
    PassState pass;
    pass.metrics = {{"psnr_yuv"}, {"vmaf", Device::gpu}, {"psnr_yuv_y"}};
    EXPECT_FALSE(speeds.pass_seconds_per_frame(pass, hd, pc));
    facts.passes[0].gpu_keys = {"vmaf"};
    speeds.add_run(facts, pc);
    EXPECT_DOUBLE_EQ(*speeds.pass_seconds_per_frame(pass, hd, pc), 1.0 / 25.0);
    EXPECT_DOUBLE_EQ(*speeds.pass_seconds_per_frame(pass, 4 * hd, pc), 4.0 / 25.0);
    EXPECT_EQ(SpeedHistory::from_json(speeds.to_json()).to_json(), speeds.to_json());
    auto reloaded = SpeedHistory::from_json(speeds.to_json());
    reloaded.add("vmaf", SpeedSample{Device::gpu, hd, 0.008, speed_machine(pc, Device::gpu)});
    EXPECT_DOUBLE_EQ(*reloaded.seconds_per_frame("vmaf", Device::gpu, hd, pc), 0.008);
    EXPECT_FALSE(speeds.seconds_per_frame("ssim", Device::gpu, hd, pc));
    MachineFacts new_cpu = pc;
    new_cpu.cpu = "Ryzen 9 9950X3D";
    MachineFacts new_gpu = pc;
    new_gpu.scoring_gpu = "GeForce RTX 5090";
    MachineFacts no_gpu = pc;
    no_gpu.scoring_gpu.clear();
    for (const MachineFacts* other : {&new_cpu, &new_gpu, &no_gpu}) {
        EXPECT_FALSE(speeds.seconds_per_frame("vmaf", Device::gpu, hd, *other))
            << other->cpu << " " << other->scoring_gpu;
    }
    SpeedHistory unnamed;
    unnamed.add_run(facts, no_gpu);
    EXPECT_TRUE(unnamed.empty());  // a GPU pass of no GPU named: not kept
    const std::vector<std::string> listed{"NVIDIA GeForce RTX 3060 Ti", "AMD Radeon(TM) Graphics"};
    EXPECT_EQ(scoring_gpu(std::nullopt, listed), "AMD Radeon(TM) Graphics + NVIDIA GeForce RTX 3060 Ti");
    EXPECT_EQ(scoring_gpu("NVIDIA GeForce RTX 3060 Ti", listed), "NVIDIA GeForce RTX 3060 Ti");
    EXPECT_EQ(scoring_gpu("radeon", listed), "AMD Radeon(TM) Graphics");
    EXPECT_EQ(scoring_gpu("Arc", listed), "");  // names none: no GPU scores
    EXPECT_EQ(scoring_gpu("Apple M4", {}), "Apple M4");
    Settings routes;
    test::put(routes.default_devices, "cambi", MetricDevice::cpu);
    for (const auto& [key, on] :
         {std::pair("vmaf", Device::gpu), std::pair("vmaf_v1", Device::gpu), std::pair("cambi", Device::cpu),
          std::pair("ms_ssim", Device::gpu), std::pair("ssimulacra2", Device::gpu), std::pair("cvvdp", Device::gpu),
          std::pair("psnr", Device::gpu)}) {
        EXPECT_EQ(metric_device(routes, key), on) << key;
    }
    test::put(routes.default_devices, "psnr", MetricDevice::cpu);
    EXPECT_EQ(metric_device(routes, "psnr"), Device::cpu);
    test::put(routes.default_devices, "vmaf", MetricDevice::cpu);
    EXPECT_EQ(metric_device(routes, "vmaf"), Device::cpu);

    SpeedHistory sized;
    const std::string gpu = speed_machine(pc, Device::gpu);
    const std::string cpu = speed_machine(pc, Device::cpu);
    for (const double each : {0.01, 0.03, 0.02}) {
        sized.add("cvvdp", SpeedSample{Device::gpu, hd, each, gpu});
    }
    sized.add("cvvdp", SpeedSample{Device::gpu, 4 * hd, 1.0, gpu});
    sized.add("cvvdp", SpeedSample{Device::cpu, hd, 9.0, cpu});
    sized.add("cvvdp", SpeedSample{Device::gpu, hd, 0.001, speed_machine(new_gpu, Device::gpu)});  // the 5090's, apart
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::gpu, hd, pc), 0.02);
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::gpu, hd / 2, pc), 0.01);  // 1080p's, halved
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::gpu, 3 * hd, pc), 0.75);  // 4K's, at 3/4 of its pixels
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::cpu, hd, pc), 9.0);
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::gpu, hd, new_gpu), 0.001);
    EXPECT_DOUBLE_EQ(*sized.seconds_per_frame("cvvdp", Device::cpu, hd, new_gpu), 9.0);  // the same CPU's
    EXPECT_FALSE(sized.seconds_per_frame("cvvdp", Device::cpu, hd, new_cpu));
    for (int i = 0; i < 60; ++i) {
        sized.add("cvvdp", SpeedSample{Device::cpu, hd, 1.0 + i, cpu});
    }
    const SpeedHistory read = SpeedHistory::from_json(nlohmann::json::parse(sized.to_json().dump()));
    EXPECT_EQ(read.to_json(), sized.to_json());
    EXPECT_EQ(read.to_json()["samples"]["cvvdp"]["cpu"].size(), SpeedHistory::samples_kept);
    EXPECT_DOUBLE_EQ(*read.seconds_per_frame("cvvdp", Device::cpu, hd, pc),
                     35.5);  // the median of the newest 50: 11 to 60

    const test::Folder folder;
    const std::filesystem::path file = folder / "speeds.json";
    EXPECT_TRUE(record_run_speeds(facts, pc, file));
    EXPECT_TRUE(record_run_speeds(facts, pc, file));
    EXPECT_EQ(load_speed_history(file).to_json()["samples"]["vmaf"]["gpu"].size(), 2U);
    facts.passes = {failed};
    EXPECT_FALSE(record_run_speeds(facts, pc, folder / "none.json"));  // nothing to keep: nothing written
    EXPECT_FALSE(std::filesystem::exists(folder / "none.json"));
}

// The break-it pass (2026-12-02): a speeds.json of the wrong shape (a text
// format, a cut file) reads as no history, never an error that ends the
// reports (on the window's scan thread, the app).
TEST(MetricCache, ASpeedHistoryOfTheWrongShapeReadsAsNone) {
    const test::Folder folder;
    for (const char* text : {R"({"format":"1","samples":{}})", R"({"format":1,"samples":[1]})", "{\"form"}) {
        touch(folder / "speeds.json", text);
        EXPECT_TRUE(load_speed_history(folder / "speeds.json").empty()) << text;
    }
}

// A speeds.json there that can't be read (held by antivirus), or of a later version's format, is not written over
// with this run's samples alone: a run lost every sample kept before. A file not there is made.
TEST(MetricCache, ASpeedHistoryThatCannotBeReadIsNotWrittenOver) {
    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    RunFacts facts;
    facts.settings.source.width = 1920;
    facts.settings.source.height = 1080;
    facts.passes = {PassTiming{TaskKind::gpu_vmaf, {"vmaf"}, Device::gpu, 12.0, 2.0, std::nullopt, 250, 25.0, "done",
                               std::nullopt, {}}};
    const test::Folder folder;
    const std::filesystem::path file = folder / "speeds.json";
    const std::string kept = R"({"format":2,"samples":{},"kept":true})";
    touch(file, kept);
    {
        const test::ReadingDenied held(file);
        if (!held.denied()) {
            GTEST_SKIP() << "run as root, who reads any file";
        }
        EXPECT_FALSE(record_run_speeds(facts, pc, file));
    }
    EXPECT_EQ(platform::read_file(file), kept);
    const std::string later = R"({"format":3,"samples":{}})";
    touch(file, later);
    EXPECT_FALSE(record_run_speeds(facts, pc, file));
    EXPECT_EQ(platform::read_file(file), later);
    EXPECT_TRUE(record_run_speeds(facts, pc, folder / "new.json"));
    EXPECT_FALSE(load_speed_history(folder / "new.json").empty());
}

}  // namespace
}  // namespace vml

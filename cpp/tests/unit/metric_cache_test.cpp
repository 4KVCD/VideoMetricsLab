#include "cache_fixture.h"
#include "run_saves.h"

namespace vml {
namespace {
using namespace cache_fixture;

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
    test::write_verified_fixture(psnr, "not a score file");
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
        test::write_verified_fixture(file, "short write");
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

}  // namespace
}  // namespace vml

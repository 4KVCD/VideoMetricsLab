#include "cache_fixture.h"
#include "miniz.h"

namespace vml {
namespace {
using namespace cache_fixture;

optional<Device> device_or_none(const json& data) {
    if (data.is_null()) return nullopt;
    return data.get<Device>();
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

// Both metrics must survive together. A miss has no comparison at all.
const Strings frame_and_sequence{"vmaf", "cvvdp"};

void expect_pair(const optional<CachedComparison>& hit, bool reusable = true) {
    ASSERT_EQ(hit.has_value(), reusable);
    if (hit) {
        EXPECT_EQ(hit->first.metric_results.keys(), frame_and_sequence);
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
    expect_pair(scores.lookup());
    edit("profile", lossless);
    EXPECT_FALSE(scores.lookup());
    current = "High 10";
    EXPECT_FALSE(scores.lookup()) << "a known saved profile takes precedence";
    edit("profile", nullptr);
    expect_pair(scores.lookup());
    current = lossless;
    EXPECT_FALSE(scores.lookup());
    current.clear();
    EXPECT_FALSE(scores.lookup());
    for (const string codec : {"hevc", "mpeg2video", "mpeg4"}) {
        edit("codec_name", codec);
        SCOPED_TRACE(codec);
        expect_pair(scores.lookup(), codec == "hevc");
    }

    // New scores need both decoding fixes. Only the file missing a mark becomes outdated.
    scores.result.source_info.codec_name = "h264";
    scores.result.source_info.profile = lossless;
    video.codec_name = "mpeg2video";
    video.profile.clear();
    ASSERT_EQ(scores.store(), saved);
    expect_pair(scores.lookup());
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
        expect_pair(scores.lookup());
        EXPECT_EQ(scores.displays(scores.request.recipe).value().size(), 1U);
    }
    scores.write({scores.spec("vmaf")});
    expect_pair(scores.lookup());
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
    static constexpr bool reuse_unmarked = true;
#else
    static constexpr bool reuse_unmarked = false;
#endif

    void expect_saved(const fs::path& directory, const ComparisonResult& expected, bool marked,
                      bool reusable) const {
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
        expect_pair(loaded, reusable);
        if (!loaded) return;
        const auto& metrics = loaded->first.metric_results;
        EXPECT_EQ(frame_of(metrics, "vmaf").av1_grain_dav1d, optional(marked));
        EXPECT_EQ(sequence_of(metrics).av1_grain_dav1d, optional(marked));
    }
    void save_and_check(const string& name, const ComparisonResult& scored, bool marked, bool reusable = true) {
        SCOPED_TRACE(name);
        cache = folder / name;
        expect_saved(store(scored), scored, marked, reusable);
    }
};

TEST_F(Av1GrainMark, FreshScoresReflectGrainInThePair) {
    save_and_check("synthesized", marked_result("av1", av1, false, nullopt), true);
    save_and_check("excluded", marked_result("av1", av1, true, nullopt), false);
    save_and_check("scan failed", marked_result("av1", nullopt, false, nullopt), true);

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
    save_and_check("imported unmarked", marked_result("av1", av1, false, false), false, reuse_unmarked);
    save_and_check("imported marked", marked_result("av1", nullopt, false, true), true);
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
    expect_saved(saved, original, true, true);
    for (const auto& file : npz_files(saved)) {
        patch_metadata(file, [](json& fields) { fields["format_version"] = -1; });
    }
    ASSERT_EQ(store(imported), saved);
    expect_saved(saved, imported, false, reuse_unmarked);
}

TEST_F(Av1GrainMark, LegacyContextAndRunReuseRespectPlatformGrainRules) {
    const auto directory = store(marked_result("hevc", nullopt, false, nullopt));
    JsonEdits context{directory / "context.json"};
    const auto check = [&](const json& patch, bool reusable) {
        context.publish({{"distorted_info", patch}});
        expect_pair(lookup(), reusable);
    };
    check({{"codec_name", "av1"}}, reuse_unmarked);
    check({{"film_grain", "av1"}}, reuse_unmarked);
    check({{"codec_name", nullptr}}, false);

    const auto kept = [&](const ComparisonResult& scored) {
        return reusable_keys(scored, request.metrics, request.metric_backends,
                             [](const string&) { return true; }, {});
    };
    const auto keepable = kept(marked_result("hevc", nullopt, false, false));
    ASSERT_EQ(keepable, frame_and_sequence);
    const auto unmarked = reuse_unmarked ? keepable : Strings{};
    EXPECT_EQ(kept(marked_result("av1", av1, false, false)), unmarked);
    EXPECT_EQ(kept(marked_result("av1", nullopt, false, false)), unmarked);
    EXPECT_EQ(kept(marked_result("av1", av1, false, nullopt)), keepable);
    EXPECT_EQ(kept(marked_result("av1", av1, false, true)), keepable);
}

TEST(MetricCache, AnswersAsThePythonApp) {
    const auto& reference = legacy_fixture();
    test::check_rows(reference, "answers", 14, [](const json& item) {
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
    });
    test::check_rows(reference, "made_as_chosen", 12, [](const json& item) {
        const bool can = item.at("gpu_can_score");
        MetricProvenance made;
        made.compute_backend = item.at("produced");
        EXPECT_EQ(made_as_chosen(item.at("key"), device_or_none(item.at("choice")), made,
                                 [can](const string&) { return can; }), item.at("counts").get<bool>())
            << item.dump();
    });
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
#ifdef __linux__
            if (build == VshipBuild::cuda && std::string_view(key) == "ssimulacra2") {
                const auto& cuda = required(request.metric(key), key);
                EXPECT_NE(cuda.implementation_compatibility_id, id);
                MetricProvenance saved{"Vship/ssimulacra2", "Vship 5.1.2 CUDA", "gpu",
                                       std::string(score_identity::linux_cuda_ssimu2),
                                       {{"coverage_step", "1"}, {"color_tags", json(score_identity::vship_colour_tags).dump()}}};
                EXPECT_TRUE(answers(cuda, saved, {}, false));
                EXPECT_FALSE(answers(spec, saved, {}, false));
                EXPECT_FALSE(answers(fast_spec, saved, {}, false));
                saved.implementation_compatibility_id = score_identity::vship51_gpu(key);
                EXPECT_FALSE(answers(cuda, saved, {}, false));
                saved.implementation_compatibility_id = score_identity::libjxl_cpu(key);
                saved.compute_backend = "cpu";
                EXPECT_TRUE(answers(cuda, saved, {}, false));
                continue;
            }
#endif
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

TEST(MetricCache, CustomModelScoresFollowTheModelsContentsAndOlderOnesItsStamp) {
    Cache pair;
    const auto file = pair.folder / "model.json";
    touch(file, R"({"weight":1})");
    const auto stamp = fs::last_write_time(file);
    VmafOptions options;
    options.model_choice = string(custom_model_choice);
    options.custom_model_path = platform::path_text(file);
    const Strings keys{"vmaf", "vmaf_yuv_u"};
    const auto request = [&](ModelFile model_file = ModelFile::contents) {
        return analysis_request(options, keys, {}, {}, {}, {}, model_file);
    };
    auto plane = pair.frame("vmaf");
    pair.result.metric_results = only_metric(plane);
    plane.key = "vmaf_yuv_u";
    pair.result.metric_results.add(plane);
    pair.result.model_choice = options.model_choice;
    // Versions before v3.5 saved the stamp alone. Their scores are found, and cleared with the request's own.
    pair.request = request(ModelFile::stamp);
    pair.store();
    pair.request = request();
    ASSERT_TRUE(pair.lookup());
    EXPECT_EQ(pair.lookup()->first.metric_results.keys(), keys);
    clear_metrics(pair.cache, pair.source, pair.distorted, pair.request.recipe, pair.request.metrics);
    EXPECT_FALSE(pair.lookup());
    // The window's lookup adds the contents later, to the same identity.
    auto stamped = request(ModelFile::stamp);
    CustomModels().add_contents(stamped.metrics);
    EXPECT_EQ(stamped.metrics.at(0).identity(), pair.request.metrics.at(0).identity());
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

// v3.4's graphics card code read RGB pictures' brightness within 0.0001 dB of today's: no reason to calculate again.
TEST(MetricCache, HdrScoresOfV34AnswerWhateverMadeThem) {
    for (const auto* key : {"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}) {
        const auto spec = metric_spec(VmafOptions{}, metric_definition(key), {});
        for (const auto* device : {"gpu", "cpu"}) {
            const MetricProvenance saved{key, "structural-v1", device, spec.implementation_compatibility_id,
                                         {{"intermediate", json("rgb48le").dump()}}};
            EXPECT_TRUE(answers(spec, saved, {}, false)) << key << " " << device;
        }
    }
}

// Up to v3.4, FFmpeg's gray pictures of a video that states a matrix other than BT.601 held a converted luma.
TEST(MetricCache, A3SsimScoreOfAConvertedLumaIsNotUsed) {
    const auto spec = metric_spec(VmafOptions{}, metric_definition("3ssim"), {});
    const auto used = [&](const char* version, const char* intermediate, const char* matrix, const char* pix_fmt) {
        const MetricProvenance saved{"3ssim", version, "gpu", spec.implementation_compatibility_id,
                                     {{"intermediate", json(intermediate).dump()}}};
        VideoInfo info;
        info.pix_fmt = pix_fmt;
        info.color_space = matrix;
        return answers(spec, saved, colour_tags(info, VideoInfo{}), false);
    };
    EXPECT_FALSE(used("structural-v2", "gray16le", "bt709", "yuv420p"));
    EXPECT_FALSE(used("structural-v2", "gray16le", "bt2020nc", "yuv420p10le"));
    EXPECT_TRUE(used("structural-v3", "gray16le", "bt709", "yuv420p"));
    EXPECT_TRUE(used("structural-v2", "Y", "bt709", "yuv420p"));
    EXPECT_TRUE(used("structural-v2", "gray16le", "smpte170m", "yuv420p"));
    EXPECT_TRUE(used("structural-v2", "gray16le", "", "yuv420p"));
    EXPECT_TRUE(used("structural-v2", "gray16le", "gbr", "gbrp"));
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
    const auto scalar = read_npz(folder / "a.npz", {"score", "metadata"});
    ASSERT_TRUE(scalar);
    EXPECT_EQ(scalar->size(), 2u);
    EXPECT_EQ(npy_numbers(scalar->at("score")), (vector<double>{9.75}));
    EXPECT_EQ(npy_text_value(scalar->at("metadata")), npy_text_value(arrays->at("metadata")));
    test::write_verified_fixture(folder / "b.npz", "not a zip");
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
        const string archive(static_cast<const char*>(bytes), size);
        mz_free(bytes);
        mz_zip_writer_end(&zip);
        test::write_verified_fixture(folder / "a.npz", archive);
        return read_npz(folder / "a.npz");
    };
    EXPECT_TRUE(read_array_of("(6,)"));
    EXPECT_FALSE(read_array_of("(2, 3)"));
    EXPECT_FALSE(read_npz(folder / "a.npz", {"score"}));  // Even an omitted member must be valid.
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

}  // namespace
}  // namespace vml

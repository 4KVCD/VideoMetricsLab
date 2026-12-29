#include "cache_fixture.h"

namespace vml {
namespace {
using namespace cache_fixture;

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
    using Keys = std::multiset<string>;
    Keys requested() const {
        Keys keys;
        for (const auto& metric : request.metrics) keys.insert(metric.key);
        return keys;
    }
    static Keys keys_of(const MetricResultSet& scores) {
        return {scores.keys().begin(), scores.keys().end()};
    }
    static Keys loaded_keys(const optional<CachedComparison>& hit) {
        return keys_of(hit.value().first.metric_results);
    }
    void expect_psnr(const ComparisonRecipe& recipe, float first, const Keys& expected = {"psnr"}) const {
        SCOPED_TRACE(recipe.identity().dump());
        const auto loaded = load(recipe);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded_keys(loaded), expected);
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
    auto remaining = requested();
    ASSERT_EQ(remaining.erase("vmaf"), 1U);
    EXPECT_EQ(keys_of(again.metric_results), remaining);

    auto own = psnr(1);
    own.source_crop = CropBox{1920, 804, 0, 138};
    save(source_only, own);
    expect_psnr(source_only, 1);  // conflicting bars
    save(source_only, psnr(1));
    expect_psnr(source_only, 1, requested());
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
    ASSERT_TRUE(tested);
    EXPECT_EQ(loaded_keys(tested), requested());
    EXPECT_EQ(tested->first.distorted_crop, result.source_crop);
}

TEST_F(ScalerReuse, UnscaledScoresCanChangeScalerOrDirection) {
    save(automatic, unscaled);
    const auto other = load(lanczos).value().first;
    EXPECT_EQ(other.scale_algorithm, "lanczos");
    EXPECT_FALSE(other.source_crop);
    auto remaining = requested();
    ASSERT_EQ(remaining.erase("vmaf"), 1U);
    EXPECT_EQ(loaded_keys(load(lanczos, {"vmaf"})), remaining);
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
    expect_psnr(lanczos, 1, requested());
}

TEST_F(ScalerReuse, OldAndNewFolderNamesRespectScaling) {
    request.metrics = {spec("vmaf"), spec("cvvdp")};
    const auto dir = save(lanczos, result);
    for (const auto& other : {automatic, bilinear}) {
        EXPECT_FALSE(load(other));
        EXPECT_EQ(clear(other), 0);
    }
    EXPECT_EQ(recipe_directory(cache, source, distorted, lanczos), dir);
    EXPECT_EQ(loaded_keys(load(lanczos)), requested());
}

TEST_F(ScalerReuse, MigrateExplicitBicubicAndReuseOnlyUnscaledScores) {
    request.metrics = {spec("vmaf"), spec("cvvdp")};
    // Early versions explicitly included bicubic in the folder hash.
    auto identity = automatic.identity();
    identity["scale_algorithm"] = "bicubic";
    const auto old = comparison_hash(file_identity(source), file_identity(distorted), identity);
    for (bool scaled : {true, false}) {
        const auto base = folder / (scaled ? "scaled" : "same");
        const auto now = put(base, automatic, scaled ? result : unscaled);
        fs::rename(now, now.parent_path() / old);
        EXPECT_EQ(loaded_keys(read(base, automatic)), requested());
        EXPECT_TRUE(fs::is_directory(now.parent_path() / old));
        EXPECT_EQ(recipe_directory(base, source, distorted, automatic), now);
        EXPECT_TRUE(fs::is_directory(now));
        const auto alternative = read(base, lanczos);
        if (scaled) {
            EXPECT_FALSE(alternative);
        } else {
            EXPECT_EQ(loaded_keys(alternative), requested());
        }
        EXPECT_EQ(loaded_keys(read(base, automatic)), requested());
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
    EXPECT_EQ(keys_of(fallback), requested());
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
            EXPECT_EQ(keys_of(answer.first.metric_results), requested());
            ++delivered;
            reads.cancel.cancel();
        });
    EXPECT_EQ(delivered, 1);
    EXPECT_FALSE(cancelled);
    EXPECT_EQ(save(lanczos, psnr(1)), named(lanczos));
    EXPECT_FALSE(fs::exists(named(automatic)));
    EXPECT_EQ(save(automatic, psnr(2)), named(automatic));
    expect_psnr(automatic, 2);
    expect_psnr(lanczos, 1, requested());
}

class ConflictingScaler : public ScalerReuse, public ::testing::WithParamInterface<bool> {};

TEST_P(ConflictingScaler, ClearingPreservesBothVersions) {
    request.metrics = {spec("psnr")};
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
    request.metrics = {spec("psnr")};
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
    expect_psnr(lanczos, 1, {"psnr", "ssimulacra2"});
    EXPECT_THROW(save(automatic, psnr(2)), std::runtime_error);
    EXPECT_EQ(npz_files(named(automatic)).size() + npz_files(named(lanczos)).size(), 3U);
}

TEST_F(ScalerReuse, NeitherSaveNorClearCanClaimUnreadableContext) {
    request.metrics = {spec("psnr")};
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
    EXPECT_EQ(loaded_keys(load(lanczos)), requested());
    cache = folder / "same";
    misplace(lanczos, unscaled, automatic);
    EXPECT_EQ(loaded_keys(load(automatic)), requested());
}

}  // namespace
}  // namespace vml

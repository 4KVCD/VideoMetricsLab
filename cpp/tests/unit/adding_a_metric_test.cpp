#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "ffmpeg_run_parts.h"
#include "vml/analysis_request.h"
#include "vml/chroma_vmaf.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_share.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/pair_scorer.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/resources.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "yuv_scores.h"

namespace vml {
namespace {

using enum MetricScorer;
using Keys = std::vector<std::string>;

void check_guide(const MetricDefinition& metric) {
    const auto guide = metric_guide(metric.key);
    EXPECT_FALSE(guide.brief.empty());
    EXPECT_FALSE(guide.measures.empty());
    EXPECT_EQ(guide.ranges.empty(), guide.ranges_source.empty());
    EXPECT_TRUE(metric.thresholds.empty() || !guide.ranges.empty());

    // Weak segments need a limit or a band on the bad side of the scale.
    EXPECT_EQ(!metric.thresholds.empty() + !metric.bands_of.empty() + metric.weak_limit.has_value(), 1);
    if (metric.weak_limit) return;
    const auto bands = metric.bands_of.empty() ? metric.thresholds : metric_definition(metric.bands_of).thresholds;
    const char worse = metric.direction == MetricDirection::lower_is_better ? '>' : '<';
    EXPECT_GT(std::ranges::count(bands, worse, &Threshold::comparison), 0);
}

// A copied extractor row must not give a new metric another metric's score.
// Y planes sharing a luma score use its saved key. Composites sharing planes use one pass.
void check_features(const MetricDefinition& metric, const CpuFeature* feature) {
    const auto calculation = [](const CpuFeature& row) {
        return std::tie(row.extractor, row.feature, row.value, row.cb, row.cr);
    };
    std::string_view alias = metric.key == "vmaf_yuv_y" ? "vmaf" : "";
    if (feature) {
        for (const auto& other : metrics()) {
            const auto* row = cpu_feature(other.key);
            if (!row || other.key == metric.key) continue;
            if (!feature->extractor.empty() && calculation(*row) == calculation(*feature)) {
                EXPECT_TRUE(metric.saved_as == other.key || other.saved_as == metric.key) << other.key;
            }
            if (metric.is_plane() && !other.is_plane() && row->value == CpuFeature::Value::feature &&
                !feature->feature.empty() && row->feature == feature->feature && row->extractor == feature->extractor) {
                alias = other.key;
            }
            if (!feature->cb.empty() && row->feature == feature->feature &&
                row->cb == feature->cb && row->cr == feature->cr) {
                EXPECT_EQ(memory_groups({std::string(metric.key), std::string(other.key)}).size(), 1U) << other.key;
            }
        }
    }
    EXPECT_EQ(metric.saved_as, alias);
}

void check_scorer(const MetricDefinition& metric) {
    const std::string key(metric.key);
    const auto scorer = metric.scorer;
    const bool engine = scorer == libvmaf_or_engine;
    const bool vship = scorer == vship_or_cpu || scorer == vship_only;
    const bool ffmpeg = !vship && scorer != structural;
    const bool derived = scorer == vmaf_of_planes && !is_chroma_vmaf(key);
    EXPECT_EQ(metric.ffmpeg_binding.has_value(), ffmpeg);
    if (metric.ffmpeg_binding) {
        EXPECT_EQ(metric.ffmpeg_binding->bool_option, "compute_" + key);
    }
    EXPECT_EQ(automatic_metric_backends.contains(key), chosen_backend(key, {}).has_value());
    if (scorer == vship_only) {
        const auto id = metric_spec(VmafOptions{}, metric, {}).implementation_compatibility_id;
        EXPECT_TRUE(score_identity::is_vship_fast_id(id) || score_identity::is_vship51_id(id)) << id;
    }
    EXPECT_TRUE(metric.reads_reference || !metric.reads_chroma);
    EXPECT_EQ(std::ranges::count(run_parts::column_keys, metric.key), ffmpeg && !derived ? 1 : 0);
    EXPECT_EQ(std::ranges::count(job_parts::planes_metrics, metric.key, &job_parts::PlanesMetric::key),
              made_of_exact_planes(key) ? 1 : 0);
    EXPECT_EQ(gpu_metrics_of({key}, {}), engine ? Keys{key} : Keys{});
    EXPECT_EQ(gpu_task_cost(vship, {key}, 3840, 2160, false).weight > 0, !derived && scorer != libvmaf_only);

    const auto* feature = cpu_feature(key);
    EXPECT_EQ(feature != nullptr, engine || scorer == libvmaf_only || is_chroma_vmaf(key));
    check_features(metric, feature);
    if (!metric.is_plane()) return;
    const auto& parent = metric_definition(metric.plane_of);
    EXPECT_FALSE(parent.is_plane());
    EXPECT_EQ(metric.scorer, parent.scorer);
    EXPECT_EQ(metric.reads_chroma, parent.reads_chroma);
    EXPECT_EQ(section_of(key), section_of(parent.key));
    EXPECT_EQ(metric_guide(key).measures, metric_guide(parent.key).measures);
    if (const auto* whole = cpu_feature(parent.key); whole && feature) {
        EXPECT_EQ(feature->cost, whole->cost);
    }
}

// See docs/ADDING_A_METRIC.md. Describe checks all three rendered metric lists separately.
TEST(AddingAMetric, EveryMetricHasWhatItNeeds) {
    std::ifstream file(std::filesystem::path(VML_SOURCE_DIR) / ".." / "docs" / "USER_GUIDE.md");
    const std::string guide{std::istreambuf_iterator<char>(file), {}};
    ASSERT_FALSE(guide.empty());
    const Settings settings;
    const auto devices = nlohmann::json::parse(settings.text()).at("metric_devices");
    const std::string help = cli::command_facts("compare").help;
    const auto body = help.find("\n\n");
    ASSERT_NE(body, std::string::npos);
    for (const auto& metric : metrics()) {
        const std::string key(metric.key);
        SCOPED_TRACE(key);
        for (const auto text : {metric.label, metric.short_label, metric.table_header, metric.axis_label}) {
            EXPECT_FALSE(text.empty()) << "empty label in metrics.cpp";
        }
        EXPECT_EQ(settings.default_compute(key) != nullptr, !metric.is_plane());
        check_scorer(metric);
        if (metric.is_plane()) continue;
        check_guide(metric);
        EXPECT_NE(guide.find("`" + key + "`"), std::string::npos) << "docs/USER_GUIDE.md";
        EXPECT_EQ(devices.at(key), "gpu");
        std::vector<std::string_view> choices;
        for (const auto device : devices_of_metric(key)) choices.push_back(metric_device_word(device));
        const auto option = cli::device_option(key) + " {" + join(choices, ",") + "}";
        EXPECT_NE(help.find(option, body), std::string::npos) << option << " in compare --help";
    }
    for (const auto* key : run_parts::column_keys) {
        EXPECT_NE(find_metric(key), nullptr) << key;
    }
}

TEST(AddingAMetric, LibvmafScoresThoseOfItsExtractors) {
    if (!std::filesystem::exists(libvmaf_library_path())) {
        GTEST_SKIP() << "the app ships no libvmaf-fast for this system yet";
    }
    Keys keys;
    for (const MetricDefinition& entry : metrics()) {
        if (entry.scorer == libvmaf_only || entry.scorer == libvmaf_or_engine) keys.emplace_back(entry.key);
    }
    constexpr int side = 352;  // the smallest MS-SSIM YUV takes
    std::vector<std::uint8_t> reference(PackedFrame(side, side, 8).bytes());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        reference[i] = static_cast<std::uint8_t>(60 + i * 7 % 96);
    }
    std::vector<std::uint8_t> test = reference;
    for (std::size_t i = 0; i < test.size(); i += 3) {
        test[i] += 4;
    }
    CpuScorer scorer(side, side, 8, keys, 1, {.threads = 1});
    scorer.add(reference, test);
    const PairScores scores = scorer.finish();
    ASSERT_EQ(scores.by_metric.size(), keys.size());
    for (const auto& [key, values] : scores.by_metric) {
        EXPECT_TRUE(values.size() == 1 && std::isfinite(values.front())) << key << " has no score of the pair";
    }
}

}  // namespace
}  // namespace vml

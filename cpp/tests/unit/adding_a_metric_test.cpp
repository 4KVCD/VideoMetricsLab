// What a new metric still lacks (docs/ADDING_A_METRIC.md). Add its entry to the registry (core/src/metrics.cpp), then
// run this: every failure names the metric, the file and what belongs there. A place in which a forgotten metric would
// pass unseen has its line here; the compiler names the others (MustBeGiven).
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "argument_texts.h"
#include "arguments.h"
#include "ffmpeg_run_parts.h"
#include "vml/analysis_request.h"
#include "vml/chroma_vmaf.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_share.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/pair_scorer.h"
#include "vml/platform/system.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "yuv_scores.h"

namespace vml {
namespace {

using enum MetricScorer;
using Keys = std::vector<std::string>;

// A metric with what its scorer says of it.
struct Metric {
    const MetricDefinition& entry;
    std::string key;
    const MetricDefinition& whole;  // its metric, where it is a plane; else itself
    bool libvmaf = false;           // scored with libvmaf's CPU extractors (CpuScorer)
    bool engine = false;            // ... or by the Vulkan engine in their place
    bool vship = false;
    bool gpu = false;               // a GPU can score it

    explicit Metric(const MetricDefinition& metric)
        : entry(metric), key(metric.key), whole(metric_definition(scored_by(metric.key))) {
        // VMAF YUV itself and its Y are made, not scored: its U and V are.
        const bool chroma_vmaf = is_chroma_vmaf(key);
        const MetricScorer scorer = metric.scorer;
        engine = scorer == libvmaf_or_engine;
        libvmaf = engine || scorer == libvmaf_only || chroma_vmaf;
        vship = scorer == vship_or_cpu || scorer == vship_only;
        gpu = engine || vship || chroma_vmaf || scorer == vmaf_model || scorer == hdr_vmaf || scorer == structural;
    }

    // Whether a run of FFmpeg's, libvmaf's or the engine's gives it.
    bool from_a_run() const { return entry.scorer != structural && !vship && (libvmaf || entry.scorer != vmaf_of_planes); }
};

bool has(const Keys& keys, std::string_view key) { return std::ranges::find(keys, key) != keys.end(); }

// Fails with the metric's name and `lacks`, where it belongs, unless `there` is what it should be.
void expect(const Metric& metric, bool there, bool wanted, const std::string& lacks) {
    EXPECT_EQ(there, wanted) << metric.key << (wanted ? " has no " : " should have no ") << lacks;
}

void expect_texts(const Metric& metric) {
    const MetricDefinition& entry = metric.entry;
    for (const std::string_view text : {entry.label, entry.short_label, entry.table_header, entry.axis_label}) {
        EXPECT_FALSE(text.empty()) << metric.key << " has an empty text in its entry (core/src/metrics.cpp)";
    }
    if (entry.is_plane()) {
        return;  // it has its metric's
    }
    const MetricGuide guide = metric_guide(metric.key);
    expect(metric, !guide.brief.empty() && !guide.measures.empty(), true,
           "few words and tooltip text (guides in core/src/metrics.cpp)");
    EXPECT_EQ(guide.ranges.empty(), guide.ranges_source.empty())
        << metric.key << ": ranges without a source, or a source without ranges (guides in core/src/metrics.cpp)";
    if (!entry.thresholds.empty()) {
        EXPECT_FALSE(guide.ranges.empty()) << metric.key << " has bands, but no ranges in its tooltip (guides)";
    }
}

// How it is switched on, and what finds its saved scores.
void expect_asked_for(const Metric& metric) {
    expect(metric, metric.entry.ffmpeg_binding.has_value(), !metric.vship && metric.entry.scorer != structural, ".ffmpeg_binding in its entry");
    if (metric.entry.has_switch()) {  // another metric's name, copied with its entry, would switch that one
        EXPECT_EQ(metric.entry.ffmpeg_binding->bool_option, "compute_" + metric.key)
            << metric.key << "'s .ffmpeg_binding in its entry";
    }
    expect(metric, automatic_metric_backends.contains(metric.key), chosen_backend(metric.key, {}).has_value(),
           "entry in automatic_metric_backends (vml/analysis_request.h)");
    if (metric.entry.scorer == vship_only) {
        const std::string id = analysis_request(VmafOptions{}, {metric.key}, {}, {}, {}, {})
                                   .metrics.front()
                                   .implementation_compatibility_id;
        EXPECT_TRUE(score_identity::is_vship_fast_id(id) || score_identity::is_vship51_id(id))
            << metric.key << " is looked up under " << id << ", no id of Vship's (analysis_request.cpp)";
    }
    expect(metric, Settings().default_compute(metric.key) != nullptr, !metric.entry.is_plane(),
           "default_compute_" + metric.key + " member (vml/settings.h) in saved_fields (core/src/settings.cpp)");
}

// A row copied with its extractor's feature left in it would give the new metric the other's scores. Only a Y plane
// that is saved as the other metric (.saved_as) has the same.
void expect_a_calculation_of_its_own(const Metric& metric) {
    const CpuFeature* const row = cpu_feature(metric.key);
    if (row == nullptr || row->extractor.empty()) {  // VMAF YUV's U and V: ChromaVmaf's
        return;
    }
    const auto calculation = [](const CpuFeature& of) {
        return std::tuple(of.extractor, of.feature, of.value, of.cb, of.cr);
    };
    for (const MetricDefinition& other : metrics()) {
        const CpuFeature* const others = cpu_feature(other.key);
        if (others != nullptr && other.key != metric.key && calculation(*others) == calculation(*row)) {
            EXPECT_TRUE(metric.entry.saved_as == other.key || other.saved_as == metric.key)
                << metric.key << " has the extractor and feature of " << other.key << " (cpu_features)";
        }
    }
}

void expect_scored(const Metric& metric) {
    const CpuFeature* const feature = cpu_feature(metric.key);
    expect(metric, feature != nullptr, metric.libvmaf, "row in cpu_features (core/src/libvmaf_cpu.cpp)");
    EXPECT_TRUE(metric.entry.reads_reference || !metric.entry.reads_chroma)
        << metric.key << ": a metric of the test picture alone (.reads_reference) gets its luma alone, no chroma";
    expect(metric, has({run_parts::column_keys.begin(), run_parts::column_keys.end()}, metric.key), metric.from_a_run(),
           "place in column_keys (core/src/ffmpeg_run_parts.h)");
    expect(metric, gpu_task_cost(metric.vship, {metric.key}, 3840, 2160, false).weight > 0, metric.gpu,
           "measured GPU time and memory in metric_costs (core/src/gpu_share.cpp)");
    expect(metric, has(gpu_metrics_of({metric.key}, {}), metric.key), metric.engine,
           "place in gpu_metrics_of (core/src/gpu_cpu_metrics.cpp, whose GpuMetricsScorer starts and reads it)");
    expect(metric, metric.entry.route_choice != RouteChoice::vmaf,
           metric.engine || metric.entry.scorer == structural || metric.entry.scorer == vship_or_cpu,
           "GPU/CPU choice of its own (.route_choice in its entry, gpu_routes in vml/gpu_choices.h)");
}

// A metric without bands says where weak segments start.
void expect_judged(const Metric& metric) {
    if (metric.entry.is_plane()) {
        return;  // as its metric
    }
    const MetricDefinition& entry = metric.entry;
    EXPECT_EQ(!entry.thresholds.empty() + !entry.bands_of.empty() + entry.weak_limit.has_value(), 1)
        << metric.key << " needs one of .thresholds, .bands_of and .weak_limit in its entry";
    if (!entry.bands_of.empty()) {
        const MetricDefinition* const banded = find_metric(entry.bands_of);
        ASSERT_TRUE(banded != nullptr && !banded->thresholds.empty()) << metric.key << "'s .bands_of has no bands";
    }
    const char worse = entry.direction == MetricDirection::lower_is_better ? '>' : '<';
    const auto bands = entry.bands_of.empty() ? entry.thresholds : metric_definition(entry.bands_of).thresholds;
    EXPECT_TRUE(entry.weak_limit || std::ranges::find(bands, worse, &Threshold::comparison) != bands.end())
        << metric.key << " has no band on its bad side ('" << worse << "'), where weak segments start";
}

// A plane is its metric's in all its scorer needs, and a Y plane that is another metric's score is saved as it.
void expect_planes(const Metric& metric) {
    const MetricDefinition& entry = metric.entry;
    const CpuFeature* const feature = cpu_feature(metric.key);
    if (entry.is_plane()) {
        EXPECT_FALSE(metric.whole.is_plane()) << metric.key << " is a plane of a plane";
        EXPECT_TRUE(entry.scorer == metric.whole.scorer && entry.route_choice == metric.whole.route_choice &&
                    entry.reads_chroma == metric.whole.reads_chroma)
            << metric.key << "'s .scorer, .route_choice or .reads_chroma is not " << metric.whole.key << "'s";
        if (const CpuFeature* const whole = cpu_feature(metric.whole.key); whole != nullptr && feature != nullptr) {
            EXPECT_EQ(feature->cost, whole->cost) << metric.key << "'s cost is not its metric's (cpu_features)";
        }
    }
    std::string_view same_score = metric.key == "vmaf_yuv_y" ? "vmaf" : "";
    for (const MetricDefinition& other : metrics()) {
        const CpuFeature* const others = cpu_feature(other.key);
        if (entry.is_plane() && !other.is_plane() && feature != nullptr && others != nullptr &&
            others->value == CpuFeature::Value::feature && feature->extractor == others->extractor &&
            !feature->feature.empty() && feature->feature == others->feature) {
            same_score = other.key;
        }
    }
    EXPECT_EQ(entry.saved_as, same_score) << metric.key << ": .saved_as in its entry";
}

// The metrics made of three planes' scores: with each other, and from a saved Y.
void expect_made(const Metric& metric) {
    const bool listed = std::ranges::any_of(job_parts::planes_metrics,
                                            [&](const job_parts::PlanesMetric& made) { return made.key == metric.key; });
    EXPECT_EQ(listed, made_of_exact_planes(metric.key))
        << metric.key << " is in one of planes_metrics (core/src/yuv_scores.h) and made_of_exact_planes "
        << "(core/src/libvmaf_cpu.cpp), not in both";
    const CpuFeature* const feature = cpu_feature(metric.key);
    for (const MetricDefinition& other : metrics()) {
        const CpuFeature* const others = cpu_feature(other.key);
        if (feature != nullptr && others != nullptr && !feature->cb.empty() && feature->feature == others->feature &&
            feature->cb == others->cb && feature->cr == others->cr) {
            EXPECT_EQ(memory_groups({metric.key, std::string(other.key)}).size(), 1U)
                << metric.key << " and " << other.key
                << " read the same planes, so one pass scores both (group_name in core/src/memory_fit.cpp)";
        }
    }
}

std::string user_guide() {
    std::ifstream file(std::filesystem::path(VML_SOURCE_DIR) / ".." / "docs" / "USER_GUIDE.md", std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

// Whether `text` has `word` on its own, not as a part of a longer key ("psnr" in "psnr_yuv").
bool names(const std::string& text, const std::string& word) {
    const auto part_of_a_word = [&text](std::size_t at) {
        return at < text.size() && (std::isalnum(static_cast<unsigned char>(text[at])) != 0 || text[at] == '_');
    };
    for (std::size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
        if ((at == 0 || !part_of_a_word(at - 1)) && !part_of_a_word(at + word.size())) {
            return true;
        }
    }
    return false;
}

TEST(AddingAMetric, EveryMetricHasWhatItNeeds) {
    const std::string guide = user_guide();
    ASSERT_FALSE(guide.empty());
    for (const MetricDefinition& entry : metrics()) {
        ASSERT_NE(find_metric(scored_by(entry.key)), nullptr) << entry.key << "'s .plane_of is no metric";
        const Metric metric(entry);
        expect_texts(metric);
        expect_asked_for(metric);
        expect_scored(metric);
        expect_a_calculation_of_its_own(metric);
        expect_judged(metric);
        expect_planes(metric);
        expect_made(metric);
        if (!entry.is_plane()) {
            EXPECT_TRUE(names(guide, metric.key)) << metric.key << " is not in docs/USER_GUIDE.md's list of -m keys";
            for (const char* const help : {cli::argument_texts::compare_sections, cli::argument_texts::target_sections,
                                           cli::argument_texts::bdrate_sections}) {
                EXPECT_TRUE(names(help, metric.key)) << metric.key << " is not in a --help (cli/argument_texts.cpp)";
            }
        }
    }
    // Nothing in the tables is a metric the registry does not have.
    for (const std::string_view key : run_parts::column_keys) {
        EXPECT_NE(find_metric(key), nullptr) << key << " in column_keys is no metric";
    }
    const std::string settings = Settings().text();
    for (const GpuRoute& route : gpu_routes) {
        const std::string setting = "default_" + std::string(route.name) + "_on_gpu";
        EXPECT_NE(settings.find('"' + setting + '"'), std::string::npos)
            << setting << " is not in saved_fields (core/src/settings.cpp)";
        EXPECT_NE(std::string(cli::argument_texts::compare_sections).find(cli::route_option(route) + " {gpu,cpu}"),
                  std::string::npos)
            << cli::route_option(route) << " is not in compare's --help (cli/argument_texts.cpp)";
        EXPECT_TRUE(std::ranges::any_of(metrics(), [&](const MetricDefinition& entry) {
            return entry.route_choice == route.choice;
        })) << "a choice in gpu_routes that no metric follows";
    }
}

// One small pair through libvmaf: each metric it scores has an extractor that starts as its cpu_features row says
// (one with options: its branch in extractors_for), and a feature that extractor gives.
TEST(AddingAMetric, LibvmafScoresThoseOfItsExtractors) {
    if (!std::filesystem::exists(libvmaf_folder() / platform::shared_library_name("libvmaf"))) {
        GTEST_SKIP() << "the app ships no libvmaf-fast for this system yet";
    }
    Keys keys;
    for (const MetricDefinition& entry : metrics()) {
        if (const Metric metric(entry); metric.libvmaf && !is_chroma_vmaf(metric.key)) {
            keys.push_back(metric.key);
        }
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

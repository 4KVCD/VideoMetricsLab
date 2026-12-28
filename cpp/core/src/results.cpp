#include "vml/results.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

#include "vml/build_info.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/score_identity.h"
#include "vml/stats.h"

namespace vml {

MetricProvenance current_ffmpeg_provenance(const std::string& key, const std::string& version,
                                           std::map<std::string, std::string> parameters, const std::string& build) {
    const bool xpsnr = key == "xpsnr";
    return MetricProvenance{xpsnr ? "ffmpeg/xpsnr" : "ffmpeg/libvmaf",
                            "ffmpeg " + version,
                            "cpu",
                            std::string(xpsnr ? score_identity::xpsnr : score_identity::libvmaf),
                            std::move(parameters),
                            build_stamp(),
                            build};
}

std::string made_text(const MetricProvenance& provenance) {
    std::string made = provenance.implementation + " " + provenance.implementation_version;
    while (!made.empty() && made.back() == ' ') {
        made.pop_back();
    }
    if (!provenance.implementation_build.empty()) {
        made += " (" + provenance.implementation_build + ")";
    }
    return made;
}

namespace {

MetricAggregation aggregation_for(std::string_view key) {
    const auto* definition = find_metric(key);
    return definition ? definition->aggregation : MetricAggregation::arithmetic;
}

}  // namespace

std::optional<double> FrameMetricResult::aggregate() const {
    return aggregate_scores(values, aggregation_for(key));
}

MetricSummary FrameMetricResult::summary(std::span<const float> samples) const {
    const auto aggregation = aggregation_for(key);
    MetricSummary result{aggregate_scores(samples, aggregation), 0, static_cast<long long>(samples.size())};
    // A finite arithmetic mean rules out +inf. Error averages can be finite
    // with identical frames, and opposite infinities can give a NaN mean.
    if (result.score && (aggregation != MetricAggregation::arithmetic || !std::isfinite(*result.score))) {
        result.identical = std::ranges::count(samples, std::numeric_limits<float>::infinity());
    }
    return result;
}

std::optional<FrameMetricResult> sampled_subset(const FrameMetricResult& result, int step) {
    if (step <= 1 || std::none_of(result.frame.begin(), result.frame.end(), [step](int f) { return f % step != 0; })) {
        return std::nullopt;
    }
    FrameMetricResult kept{result.key, {}, {}, {}, result.provenance, result.av1_grain_dav1d};
    const bool exact = result.exact.size() == result.frame.size();
    for (std::size_t i = 0; i < result.frame.size(); ++i) {
        if (result.frame[i] % step == 0) {
            kept.frame.push_back(result.frame[i]);
            kept.time.push_back(result.time[i]);
            kept.values.push_back(result.values[i]);
            if (exact) {
                kept.exact.push_back(result.exact[i]);
            }
        }
    }
    return kept;
}

// Attach derived data to the installed series. Replacing it creates a fresh entry
// while graphs and background exports can keep reading the previous snapshot.
struct MetricResultSet::Entry {
    explicit Entry(MetricResult series) : result(std::move(series)) {}

    MetricResult result;
    mutable std::once_flag computed;
    mutable MetricSummary summary;
    mutable std::once_flag stats_computed;
    mutable std::shared_ptr<const ScoreStats> stats;
};

void MetricResultSet::store(std::shared_ptr<const Entry> item) {
    const auto& key = std::visit([](const auto& series) -> const std::string& { return series.key; }, item->result);
    const auto [entry, inserted] = entries_.insert_or_assign(key, std::move(item));
    if (inserted) keys_.push_back(entry->first);
}

void MetricResultSet::add(MetricResult result) {
    store(std::make_shared<const Entry>(std::move(result)));
}

bool MetricResultSet::copy_from(const MetricResultSet& other, std::string_view key) {
    const auto found = other.entries_.find(key);
    if (found == other.entries_.end()) return false;
    store(found->second);
    return true;
}

void MetricResultSet::add_all(const MetricResultSet& other) {
    for (const auto& key : other.keys()) copy_from(other, key);
}

void MetricResultSet::add_missing_from(const MetricResultSet& previous, const std::vector<std::string>& requested) {
    for (const auto& key : previous.keys()) {
        if (!has(key) && std::ranges::find(requested, key) == requested.end()) copy_from(previous, key);
    }
}

void MetricResultSet::remove(const std::string& key) {
    if (const auto found = entries_.find(key); found != entries_.end()) {
        std::erase(keys_, found->first);
        entries_.erase(found);
    }
}

const MetricResultSet::Entry* MetricResultSet::find(std::string_view key) const {
    const auto found = entries_.find(key);
    return found == entries_.end() ? nullptr : found->second.get();
}

const FrameMetricResult* MetricResultSet::frame(std::string_view key) const {
    const auto* entry = find(key);
    return entry ? std::get_if<FrameMetricResult>(&entry->result) : nullptr;
}

const SequenceMetricResult* MetricResultSet::sequence(std::string_view key) const {
    const auto* entry = find(key);
    return entry ? std::get_if<SequenceMetricResult>(&entry->result) : nullptr;
}

MetricSummary MetricResultSet::summary(std::string_view key) const {
    const auto* entry = find(key);
    if (!entry) return {};
    std::call_once(entry->computed, [entry] {
        if (const auto* frame = std::get_if<FrameMetricResult>(&entry->result)) {
            entry->summary = frame->summary(frame->values);
        } else {
            entry->summary.score = std::get<SequenceMetricResult>(entry->result).score;
        }
    });
    return entry->summary;
}

std::shared_ptr<const ScoreStats> MetricResultSet::statistics(std::string_view key) const {
    const auto* entry = find(key);
    if (!entry) return {};
    std::call_once(entry->stats_computed, [entry] {
        std::visit([entry](const auto& series) {
            if (!series.values.empty()) {
                const auto& metric = metric_definition(series.key);
                entry->stats = std::make_shared<const ScoreStats>(compute_stats(series.values, metric));
            }
        }, entry->result);
    });
    return entry->stats;
}

std::span<const int> MetricResultSet::frame_axis() const {
    for (const auto& metric : metrics()) {
        if (metric.kind == MetricKind::frame) {
            if (const auto* series = frame(metric.key)) return series->frame;
        }
    }
    return {};
}

void drop_planes_not_in(MetricResultSet& scores, const std::vector<std::string>& wanted) {
    scores.remove_if([&](const auto& key) {
        return is_plane_metric(key) && std::ranges::find(wanted, key) == wanted.end();
    });
}

void drop_planes_of_scored_metrics(MetricResultSet& scores) {
    // Parents and plain luma aliases (e.g. SSIM) are not planes and survive this filter.
    scores.remove_if([&](const auto& key) {
        const auto* metric = find_metric(key);
        return metric && metric->is_plane() &&
               (scores.has(metric->plane_of) || (!metric->saved_as.empty() && scores.has(metric->saved_as)));
    });
}

std::optional<MetricResultSet> with_v1_in_its_column(const ComparisonResult& result) {
    const MetricResultSet& scores = result.metric_results;
    const FrameMetricResult* vmaf = scores.frame("vmaf");
    const bool v1_choice = result.model_choice && is_builtin_model_choice(*result.model_choice);
    if (!v1_choice || vmaf == nullptr || scores.has("vmaf_v1")) {
        return std::nullopt;
    }
    MetricResultSet moved;
    for (const std::string& key : scores.keys()) {
        if (key == "vmaf") {
            FrameMetricResult v1 = *vmaf;
            v1.key = "vmaf_v1";
            moved.add(std::move(v1));
        } else {
            moved.copy_from(scores, key);
        }
    }
    return moved;
}

long long scored_frame_count(const ComparisonResult& result) {
    long long most = 0;
    for (const std::string& key : result.metric_results.keys()) {
        if (const FrameMetricResult* scored = result.metric_results.frame(key)) {
            most = std::max(most, static_cast<long long>(scored->frame.size()));
        }
    }
    return most > 0 ? most : result.compared_frame_count;
}

}  // namespace vml

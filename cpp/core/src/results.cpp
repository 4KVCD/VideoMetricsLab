#include "vml/results.h"

#include <algorithm>

#include "vml/build_info.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/score_identity.h"
#include "vml/stats.h"

namespace vml {

namespace {

void remember_key(std::vector<std::string>& keys, const std::string& key) {
    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
        keys.push_back(key);
    }
}

}  // namespace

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

std::optional<double> FrameMetricResult::aggregate() const {
    const MetricDefinition* definition = find_metric(key);
    const MetricAggregation aggregation = definition != nullptr ? definition->aggregation : MetricAggregation::arithmetic;
    const std::vector<double> scores(values.begin(), values.end());
    return aggregate_scores(scores, aggregation);
}

FrameMetricResult sampled_every(FrameMetricResult result, int step) {
    if (step <= 1 || std::none_of(result.frame.begin(), result.frame.end(), [step](int f) { return f % step != 0; })) {
        return result;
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

void MetricResultSet::add(FrameMetricResult result) {
    remember_key(keys_, result.key);
    sequences_.erase(result.key);
    const std::string key = result.key;
    frames_.insert_or_assign(key, std::move(result));
}

void MetricResultSet::remove(const std::string& key) {
    std::erase(keys_, key);
    frames_.erase(key);
    sequences_.erase(key);
}

void drop_planes_not_in(MetricResultSet& scores, const std::vector<std::string>& wanted) {
    const std::vector<std::string> keys = scores.keys();  // a copy: remove changes them
    for (const std::string& key : keys) {
        const MetricDefinition* metric = find_metric(key);
        if (metric != nullptr && metric->is_plane() && std::find(wanted.begin(), wanted.end(), key) == wanted.end()) {
            scores.remove(key);
        }
    }
}

void drop_planes_of_scored_metrics(MetricResultSet& scores) {
    const std::vector<std::string> keys = scores.keys();  // a copy: remove changes them
    const auto has = [&keys](std::string_view key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); };
    for (const std::string& key : keys) {
        const MetricDefinition* metric = find_metric(key);
        // (a Y saved as its plain metric, PSNR YUV's as PSNR's: saved_as, is that metric's score)
        if (metric != nullptr && metric->is_plane() &&
            (has(metric->plane_of) || (saved_as(key) != key && has(saved_as(key))))) {
            scores.remove(key);
        }
    }
}

void MetricResultSet::add(SequenceMetricResult result) {
    remember_key(keys_, result.key);
    frames_.erase(result.key);
    const std::string key = result.key;
    sequences_.insert_or_assign(key, std::move(result));
}

void MetricResultSet::copy_from(const MetricResultSet& other, const std::string& key) {
    if (const FrameMetricResult* frame = other.frame(key)) {
        add(*frame);
    } else if (const SequenceMetricResult* sequence = other.sequence(key)) {
        add(*sequence);
    }
}

void MetricResultSet::add_all(const MetricResultSet& other) {
    for (const std::string& key : other.keys()) {
        copy_from(other, key);
    }
}

bool MetricResultSet::has(const std::string& key) const { return frames_.contains(key) || sequences_.contains(key); }

const FrameMetricResult* MetricResultSet::frame(const std::string& key) const {
    const auto found = frames_.find(key);
    return found == frames_.end() ? nullptr : &found->second;
}

const SequenceMetricResult* MetricResultSet::sequence(const std::string& key) const {
    const auto found = sequences_.find(key);
    return found == sequences_.end() ? nullptr : &found->second;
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

FrameScores frame_scores_from_results(const MetricResultSet& results) {
    // Frames are matched by frame number alone, which identifies the frame;
    // the view takes the first metric's times (others' can differ by
    // rounding for the same frames).
    FrameScores scores;
    const FrameMetricResult* first = nullptr;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.kind != MetricKind::frame) {
            continue;
        }
        const FrameMetricResult* result = results.frame(std::string(metric.key));
        if (result == nullptr) {
            continue;
        }
        if (first == nullptr) {
            first = result;
            scores.frame = result->frame;
            scores.time = result->time;
        }
        if (result->frame == first->frame) {
            scores.metrics[result->key] = result->values;
        }
    }
    return scores;
}

}  // namespace vml

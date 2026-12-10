#include "vml/saved_audit.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>
#include <variant>

#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/csv_rows.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/results_summary.h"
#include "vml/time_format.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// A share of the reference's frames below which a comparison of the whole
// videos counts as cut short (a run stopped, or a test video much shorter).
constexpr double whole_share = 0.9;

void add_once(std::vector<std::string>& list, const std::string& text) {
    if (!text.empty() && std::find(list.begin(), list.end(), text) == list.end()) {
        list.push_back(text);
    }
}

std::vector<std::string> in_metric_order(const std::vector<std::string>& keys) {
    std::vector<std::string> ordered;
    for (const MetricDefinition& metric : metrics()) {
        if (std::find(keys.begin(), keys.end(), metric.key) != keys.end()) {
            add_once(ordered, std::string(metric.key));
        }
    }
    for (const std::string& key : keys) {  // a metric this build doesn't know, last
        add_once(ordered, key);
    }
    return ordered;
}

bool is_plane(const std::string& key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->is_plane();
}

// Where a comparison's file is, `recorded` in its identity.json.
AuditFile file_state(const std::filesystem::path& path, const cache_parts::SavedVideo& recorded) {
    std::error_code error;
    if (path.empty() || !std::filesystem::is_regular_file(path, error)) {
        return AuditFile::gone;
    }
    return reference_still_there(path, recorded.path, recorded.sampled) ? AuditFile::here : AuditFile::stale;
}

std::string path_as_compared(const std::filesystem::path& path) {
    return platform::name_as_compared(platform::path_text(path.lexically_normal().make_preferred()));
}

double number_at(const nlohmann::json& object, const char* name) {
    const nlohmann::json value = object.is_object() ? object.value(name, nlohmann::json()) : nlohmann::json();
    return value.is_number() ? value.get<double>() : 0.0;
}

// The range a recipe compared, as text ("10-30 s", "from 120 frames"); empty: the whole videos.
std::string range_text(const nlohmann::json& recipe) {
    const double start = number_at(recipe, "range_start");
    const double end = number_at(recipe, "duration_limit");
    if (start <= 0 && end <= 0) {
        return {};
    }
    // No unit saved: seconds (RangeUnit); any saved unit but frames shows as milliseconds.
    const nlohmann::json unit_value = recipe.value("range_unit", nlohmann::json());
    const std::string unit = !unit_value.is_string()                                                ? "s"
                             : range_unit_named(unit_value.get<std::string>()) == RangeUnit::frames ? "frames"
                                                                                                    : "ms";
    const auto number = [](double value) { return format_general(value); };
    if (end <= 0) {
        return "from " + number(start) + " " + unit;
    }
    return number(start) + "-" + number(end) + " " + unit;
}

// What a score file's metadata says of how it was made, added to `row`.
void add_made(HealthRow& row, const nlohmann::json& metadata) {
    if (!metadata.is_object() || !metadata.contains("provenance")) {
        return;
    }
    MetricProvenance provenance;
    try {
        provenance = provenance_from_dict(metadata["provenance"]);
    } catch (const std::exception&) {
        return;
    }
    add_once(row.builds, provenance.made_by);
    add_once(row.implementations, std::string(python_strip(made_text(provenance))));
    add_once(row.devices, provenance.compute_backend);
    const nlohmann::json key = metadata.value("key", nlohmann::json());
    if (const auto model = provenance.parameters.find("model");
        model != provenance.parameters.end() && key.is_string() && uses_vmaf_model(key.get<std::string>())) {
        std::string value = model->second;
        std::erase(value, '"');
        std::string shown = model_shown(value);
        if (shown.starts_with("version=")) {
            shown.erase(0, std::string_view("version=").size());
        }
        add_once(row.models, shown);
    }
}

AuditEstimate estimate(const std::vector<std::string>& keys, const AuditOptions& options, long long pixels,
                       long long frames) {
    AuditEstimate estimate;
    for (const std::string& key : keys) {
        if (is_plane(key)) {
            continue;  // calculated with its metric
        }
        const Device on = options.device_of ? options.device_of(key) : Device::gpu;
        const std::optional<double> each =
            options.speeds != nullptr && frames > 0
                ? options.speeds->seconds_per_frame(key, on, pixels, options.machine)
                : std::nullopt;
        if (each) {
            estimate.seconds = estimate.seconds.value_or(0.0) + *each * static_cast<double>(frames);
        } else {
            estimate.unknown.push_back(key);
        }
    }
    return estimate;
}

// The starting condition taken where the rules have none on a metric scored.
SegmentRules rules_for(const SegmentRules& rules, const ComparisonResult& result) {
    SegmentRules used = rules;
    const std::vector<std::string> keys = result.metric_results.keys();
    if (const std::optional<WeakCondition> start = starting_condition_for(rules.conditions, keys, "vmaf")) {
        used.conditions = {*start};
    }
    return scored_rules(result.metric_results, used);
}

using LoadedComparison = std::optional<std::pair<ComparisonResult, std::string>>;

// The pixels of the reference's pictures, as the comparison saved it (0: not known).
long long pixels_of(const LoadedComparison& loaded) {
    return loaded ? static_cast<long long>(loaded->first.source_info.width) * loaded->first.source_info.height : 0;
}

// Each score file of `comparison` read once into `reads`, and what each
// says of how it was made, or of a metric of an older format (or unreadable)
// or that would be calculated again, added to `row`.
void read_score_files(const SavedComparison& comparison, const nlohmann::json& context, HealthRow& row,
                      SavedScoreReads& reads) {
    const cache_parts::PairFacts pair = cache_parts::pair_facts(context);
    for (const SavedScoreFile& file : comparison.scores) {
        if (reads.contains(file.file)) {
            continue;  // a YUV metric's Y, listed under two keys
        }
        cache_parts::SavedScoreFileRead read = cache_parts::read_saved_score_file(file.file, pair);
        add_made(row, read.metadata);
        if (!read.score) {  // of another format, or unreadable: cut short, empty, or with no score in it
            add_once(row.older_format, file.key);
        } else if (read.score->outdated) {
            add_once(row.outdated, file.key);
        }
        reads.emplace(file.file, std::move(read.score));
    }
    row.older_format = in_metric_order(row.older_format);
    row.outdated = in_metric_order(row.outdated);
}

// The Health Report's row of `comparison`, its score files read into
// `reads` (each once: what the rule picks from, and what is loaded).
HealthRow health_row(const SavedComparison& comparison, const nlohmann::json& context,
                     const std::optional<cache_parts::SavedIdentity>& identity,
                     const LoadedComparison& loaded, const std::string& range, const AuditOptions& options,
                     SavedScoreReads& reads) {
    HealthRow health;
    health.id = platform::path_text(comparison.folder.filename());
    health.folder = comparison.folder;
    health.label = comparison.label;
    health.test = comparison.distorted;
    health.reference = comparison.source;
    health.saved = comparison.saved;
    health.bytes = comparison.bytes;
    health.format_version = static_cast<int>(number_at(context, "format_version"));
    const auto recorded = [&identity](cache_parts::VideoSide side) {
        return identity ? identity->video(side) : cache_parts::SavedVideo();
    };
    health.reference_file = file_state(comparison.source, recorded(cache_parts::VideoSide::reference));
    health.test_file = file_state(comparison.distorted, recorded(cache_parts::VideoSide::test));
    if (context.is_object() && context.value("saved_by", nlohmann::json()).is_string()) {
        add_once(health.builds, context["saved_by"].get<std::string>());
    }
    if (loaded) {
        const VideoInfo& source = loaded->first.source_info;
        health.compared_frames = loaded->first.compared_frame_count;
        health.reference_frames = source.nb_frames > 0 ? source.nb_frames
                                  : source.duration > 0 && source.fps > 0
                                      ? std::llround(source.duration * source.fps)
                                      : 0;
    }
    if (!range.empty()) {
        health.partial = "range " + range;
    } else if (health.reference_frames > 0 && health.compared_frames > 0 &&
               static_cast<double>(health.compared_frames) <
                   whole_share * static_cast<double>(health.reference_frames)) {
        health.partial =
            std::to_string(health.compared_frames) + " of " + std::to_string(health.reference_frames) + " frames";
    }
    read_score_files(comparison, context, health, reads);
    std::vector<std::string> rescore = health.older_format;
    for (const std::string& key : health.outdated) {
        add_once(rescore, key);
    }
    // Scored again as it was: over the frames it compared (a range, a part).
    const long long frames = health.compared_frames > 0 ? health.compared_frames : health.reference_frames;
    health.rescore = estimate(rescore, options, pixels_of(loaded), frames);
    return health;
}

// Each metric's score added to `result` from the first of its files, in
// load order, that is read and not outdated; the card scored when the
// newest of them was.
void add_saved_scores(ComparisonResult& result, const SavedComparison& comparison,
                      const std::map<std::string, std::filesystem::path>& chosen, const SavedScoreReads& reads,
                      CardRow& card) {
    for (const std::string& key : comparison.keys()) {
        for (const SavedScoreFile* file : score_files_in_load_order(comparison, key, chosen)) {
            const auto read = reads.find(file->file);
            if (read == reads.end() || !read->second || read->second->outdated) {
                continue;
            }
            std::visit(
                [&result, &key](auto metric) {
                    metric.key = key;
                    result.metric_results.add(std::move(metric));
                },
                read->second->metric);  // copied: a Y plane's file is listed under two keys
            card.scored = std::max(card.scored.value_or(file->saved), file->saved);
            break;
        }
    }
}

// The Card's score and worst 1 % of each metric of `result` (not its planes).
std::vector<CardScore> card_scores(const ComparisonResult& result) {
    std::vector<CardScore> scores;
    for (const std::string& key : in_metric_order(result.metric_results.keys())) {
        if (is_plane(key)) {
            continue;
        }
        CardScore score{key, std::nullopt, std::nullopt};
        if (const std::optional<Json> summary = metric_summary(result, key)) {
            score.score = summary_number(summary->value("score", Json()));
            score.worst_1_percent = summary_number(summary->value("worst_1_percent", Json()));
        }
        scores.push_back(std::move(score));
    }
    return scores;
}

// The weak segments of `result` by the rules `segments`, counted in `card`.
void count_weak_segments(CardRow& card, const ComparisonResult& result, const SegmentRules& segments) {
    const SegmentRules rules = rules_for(segments, result);
    if (rules.conditions.empty()) {
        return;
    }
    const std::vector<WeakSegment> found = weak_segments(result, rules);
    card.weak_segments = static_cast<long long>(found.size());
    for (const WeakSegment& segment : found) {
        card.weak_frames += segment.frames();
    }
    for (const std::string& text : condition_texts(rules.conditions)) {
        card.weak_rules += (card.weak_rules.empty() ? "" : (rules.all ? " and " : " or ")) + text;
    }
}

// The Report Card's row of `comparison`, its scores loaded from `reads` as
// the rule picks them; `health` is its Health Report row.
CardRow card_row(const SavedComparison& comparison, LoadedComparison loaded, SavedScoreReads& reads,
                 const AuditOptions& options, const std::string& range, const HealthRow& health) {
    CardRow card;
    card.id = health.id;
    card.folder = comparison.folder;
    card.label = comparison.label;
    card.test = comparison.distorted;
    card.reference = comparison.source;
    card.range = range;
    const std::map<std::string, std::filesystem::path> chosen =
        saved_scores_by_rule(comparison, options.rule, reads, options.would_use);
    if (loaded) {
        ComparisonResult& result = loaded->first;
        add_saved_scores(result, comparison, chosen, reads, card);
        card.scores = card_scores(result);
        count_weak_segments(card, result, options.segments);
    }
    // Its metrics with a score the Card can show: one only of an older format, or that would be calculated
    // again, is missing as much as one never scored.
    for (const SavedScoreFile& file : comparison.scores) {
        const auto read = reads.find(file.file);
        if (read != reads.end() && read->second && !read->second->outdated) {
            add_once(card.keys, file.key);
        }
    }
    card.pixels = pixels_of(loaded);
    // A missing metric is scored over the frames the others were.
    card.reference_frames = health.compared_frames > 0 ? health.compared_frames : health.reference_frames;
    return card;
}

// Each Health Report row given the IDs of the others saved for the same two
// files.
void mark_duplicates(SavedAudit& audit) {
    std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> pairs;
    for (std::size_t i = 0; i < audit.health.size(); ++i) {
        pairs[{path_as_compared(audit.health[i].reference), path_as_compared(audit.health[i].test)}].push_back(i);
    }
    for (const auto& [pair, rows] : pairs) {
        for (const std::size_t row : rows) {
            for (const std::size_t other : rows) {
                if (other != row) {
                    audit.health[row].duplicates.push_back(audit.health[other].id);
                }
            }
        }
    }
}

}  // namespace

SavedAudit audit_saved(const std::vector<SavedComparison>& list, const AuditOptions& options,
                       const std::function<bool()>& stopped, const std::function<void(int, int)>& progress) {
    SavedAudit audit;
    const int total = static_cast<int>(list.size());
    for (const SavedComparison& comparison : list) {
        if (stopped && stopped()) {
            audit.stopped = true;
            break;
        }
        const nlohmann::json context =
            cache_parts::read_json(comparison.folder / "context.json").value_or(nlohmann::json());
        bool unread = false;  // as one not recorded
        const std::optional<cache_parts::SavedIdentity> identity =
            cache_parts::SavedIdentity::read_file(comparison.folder, unread);
        LoadedComparison loaded = cache_parts::comparison_of(context);
        const std::string range =
            range_text(context.is_object() ? context.value("recipe", nlohmann::json()) : nlohmann::json());
        SavedScoreReads reads;
        audit.health.push_back(health_row(comparison, context, identity, loaded, range, options, reads));
        audit.card.push_back(card_row(comparison, std::move(loaded), reads, options, range, audit.health.back()));
        if (progress) {
            progress(static_cast<int>(audit.health.size()), total);
        }
    }
    audit_gaps(audit, options);
    mark_duplicates(audit);  // the same two files saved more than once
    return audit;
}

void audit_gaps(SavedAudit& audit, const AuditOptions& options) {
    for (CardRow& card : audit.card) {
        card.missing.clear();
        for (const std::string& key : options.wanted) {
            if (std::find(card.keys.begin(), card.keys.end(), key) == card.keys.end()) {
                add_once(card.missing, key);
            }
        }
        card.fill = estimate(card.missing, options, card.pixels, card.reference_frames);
    }
}

AuditCounts audit_counts(const SavedAudit& audit) {
    AuditCounts counts;
    counts.comparisons = static_cast<int>(audit.health.size());
    for (const HealthRow& row : audit.health) {
        counts.older_format += row.older_format.empty() ? 0 : 1;
        counts.outdated += row.outdated.empty() ? 0 : 1;
        counts.stale += row.stale() ? 1 : 0;
        counts.lost += row.lost() ? 1 : 0;
        counts.duplicates += row.duplicates.empty() ? 0 : 1;
        counts.partial += row.partial.empty() ? 0 : 1;
    }
    for (const CardRow& row : audit.card) {
        counts.with_gaps += row.missing.empty() ? 0 : 1;
    }
    return counts;
}

namespace {

std::string file_text(AuditFile file) {
    return file == AuditFile::here ? "here" : file == AuditFile::stale ? "stale" : "gone";
}

std::string joined(const std::vector<std::string>& texts, const std::string& separator = ", ") {
    std::string text;
    for (const std::string& each : texts) {
        text += (text.empty() ? "" : separator) + each;
    }
    return text;
}

std::string metric_names(const std::vector<std::string>& keys) {
    std::vector<std::string> names;
    for (const std::string& key : keys) {
        const MetricDefinition* metric = find_metric(key);
        names.push_back(metric != nullptr ? std::string(metric->short_label) : key);
    }
    return joined(names);
}

std::vector<std::string> short_ids(const std::vector<std::string>& ids) {
    std::vector<std::string> shown;
    for (const std::string& id : ids) {
        shown.push_back(id.substr(0, 12));
    }
    return shown;
}

std::string name_of(const std::filesystem::path& path) { return platform::path_text(path.filename()); }

Json estimate_json(const AuditEstimate& estimate) {
    return Json{{"seconds", json_number(estimate.seconds)}, {"unknown", estimate.unknown}};
}

std::string score_text(const std::string& key, const std::optional<double>& value) {
    const MetricDefinition* metric = find_metric(key);
    if (!value) {
        return "";
    }
    return metric != nullptr ? metric->format_value(value) : format_general(*value);
}

// The metrics any row of the Card has scores of, in the metrics' order.
std::vector<std::string> card_keys(const SavedAudit& audit) {
    std::vector<std::string> keys;
    for (const CardRow& row : audit.card) {
        for (const CardScore& score : row.scores) {
            add_once(keys, score.key);
        }
    }
    return in_metric_order(keys);
}

}  // namespace

std::string estimate_text(const AuditEstimate& estimate) {
    if (estimate.nothing()) {
        return "";
    }
    if (!estimate.seconds) {
        return "unknown";
    }
    std::string text = format_hms(std::ceil(*estimate.seconds));  // a part of a second is not none
    if (!estimate.unknown.empty()) {
        text += " + unknown (" + metric_names(estimate.unknown) + ")";
    }
    return text;
}

std::vector<std::vector<std::string>> health_table(const SavedAudit& audit) {
    std::vector<std::vector<std::string>> rows{
        {"ID", "Test video", "Reference", "Saved (UTC)", "Size", "Format", "Older format", "Recalculated",
         "Reference file", "Test file", "Lost", "Duplicate of", "Scored by", "Implementation", "VMAF model",
         "Device", "Partial", "Time to rescore (estimate)"}};
    for (const HealthRow& row : audit.health) {
        std::vector<std::string> devices;
        for (const std::string& device : row.devices) {
            devices.push_back(device == "gpu" ? "GPU" : device == "cpu" ? "CPU" : device);
        }
        rows.push_back({row.id.substr(0, 12), name_of(row.test), name_of(row.reference), utc_text(row.saved),
                        file_size_text(row.bytes), std::to_string(row.format_version), metric_names(row.older_format),
                        metric_names(row.outdated), file_text(row.reference_file), file_text(row.test_file),
                        row.lost() ? "yes" : "", joined(short_ids(row.duplicates)), joined(row.builds, "; "),
                        joined(row.implementations, "; "), joined(row.models), joined(devices), row.partial,
                        estimate_text(row.rescore)});
    }
    return rows;
}

std::vector<std::vector<std::string>> card_table(const SavedAudit& audit) {
    const std::vector<std::string> keys = card_keys(audit);
    std::vector<std::string> heading{"ID", "Test video", "Reference", "Scored (UTC)"};
    for (const std::string& key : keys) {
        const MetricDefinition* metric = find_metric(key);
        heading.push_back(metric != nullptr ? std::string(metric->short_label) : key);
    }
    for (const char* text : {"VMAF worst 1%", "Weak segments", "Range", "Missing", "Time to fill (estimate)"}) {
        heading.emplace_back(text);
    }
    std::vector<std::vector<std::string>> rows{heading};
    for (const CardRow& row : audit.card) {
        std::vector<std::string> cells{row.id.substr(0, 12), name_of(row.test), name_of(row.reference),
                                       row.scored ? utc_text(*row.scored) : ""};
        std::string vmaf_worst;
        for (const std::string& key : keys) {
            const auto found = std::find_if(row.scores.begin(), row.scores.end(),
                                            [&key](const CardScore& score) { return score.key == key; });
            cells.push_back(found != row.scores.end() ? score_text(key, found->score) : "");
            if (key == "vmaf" && found != row.scores.end()) {
                vmaf_worst = score_text(key, found->worst_1_percent);
            }
        }
        cells.push_back(vmaf_worst);
        std::string weak;
        if (row.weak_segments) {
            weak = *row.weak_segments == 0 ? "none (" + row.weak_rules + ")"
                                           : std::to_string(*row.weak_segments) + ", " +
                                                 std::to_string(row.weak_frames) + " frames (" + row.weak_rules + ")";
        }
        cells.push_back(weak);
        cells.push_back(row.range);
        cells.push_back(metric_names(row.missing));
        cells.push_back(estimate_text(row.fill));
        rows.push_back(std::move(cells));
    }
    return rows;
}

Json saved_audit_json(const SavedAudit& audit, AuditReport report) {
    Json json = document_head(saved_audit_format);
    json["stopped"] = audit.stopped;
    json["estimates"] =
        "from this PC's past runs with its CPU and GPU as they are now (seconds); "
        "unknown: metrics not timed yet with them";
    if (report != AuditReport::card) {
        Json rows = Json::array();
        for (const HealthRow& row : audit.health) {
            rows.push_back(Json{
                {"id", row.id},
                {"label", row.label},
                {"test", platform::path_text(row.test)},
                {"reference", platform::path_text(row.reference)},
                {"saved_utc", utc_text(row.saved)},
                {"bytes", row.bytes},
                {"format_version", row.format_version},
                {"older_format", row.older_format},
                {"outdated", row.outdated},
                {"reference_file", file_text(row.reference_file)},
                {"test_file", file_text(row.test_file)},
                {"stale", row.stale()},
                {"lost", row.lost()},
                {"duplicates", row.duplicates},
                {"builds", row.builds},
                {"implementations", row.implementations},
                {"vmaf_models", row.models},
                {"devices", row.devices},
                {"compared_frames", row.compared_frames},
                {"reference_frames", row.reference_frames > 0 ? Json(row.reference_frames) : Json(nullptr)},
                {"partial", row.partial.empty() ? Json(nullptr) : Json(row.partial)},
                {"rescore", estimate_json(row.rescore)},
            });
        }
        json["health"] = std::move(rows);
    }
    if (report != AuditReport::health) {
        Json rows = Json::array();
        for (const CardRow& row : audit.card) {
            Json scores = Json::array();
            for (const CardScore& score : row.scores) {
                scores.push_back(Json{{"metric", score.key},
                                      {"score", json_number(score.score)},
                                      {"worst_1_percent", json_number(score.worst_1_percent)}});
            }
            rows.push_back(Json{
                {"id", row.id},
                {"label", row.label},
                {"test", platform::path_text(row.test)},
                {"reference", platform::path_text(row.reference)},
                {"scored_utc", row.scored ? Json(utc_text(*row.scored)) : Json(nullptr)},
                {"scores", std::move(scores)},
                {"weak_segments", row.weak_segments
                                      ? Json{{"rules", row.weak_rules},
                                             {"segments", *row.weak_segments},
                                             {"frames", row.weak_frames}}
                                      : Json(nullptr)},
                {"range", row.range.empty() ? Json(nullptr) : Json(row.range)},
                {"missing", row.missing},
                {"fill", estimate_json(row.fill)},
            });
        }
        json["card"] = std::move(rows);
    }
    return json;
}

namespace {

std::string csv_table(const std::vector<std::vector<std::string>>& rows) {
    std::string text;
    for (const std::vector<std::string>& row : rows) {
        text += csv_line(row);
    }
    return text;
}

}  // namespace

std::string saved_audit_csv(const SavedAudit& audit, AuditReport report) {
    const std::string csv = utf8_bom;
    if (report == AuditReport::health) {
        return csv + csv_table(health_table(audit));
    }
    if (report == AuditReport::card) {
        return csv + csv_table(card_table(audit));
    }
    return csv + "Health Report\r\n" + csv_table(health_table(audit)) + "\r\nReport Card\r\n" +
           csv_table(card_table(audit));
}

}  // namespace vml

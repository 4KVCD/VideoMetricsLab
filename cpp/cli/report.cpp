#include "report.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "arguments.h"
#include "common.h"
#include "path_arguments.h"
#include "stills.h"
#include "weak_report.h"
#include "vml/score_summary.h"
#include "vml/difference.h"
#include "vml/export_csv.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/results_document.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/text_table.h"
#include "vml/time_format.h"

namespace vml::cli {

// Explicit reports may be written after the generated files. Reserve their names
// using the same spelling of the parent folder as the generated candidates.
std::set<std::filesystem::path> Reporter::reserved_for(const std::filesystem::path& folder) const {
    std::set<std::filesystem::path> names;
    for (const auto& destination : destinations) {
        if (!destination || destination->empty() || *destination == "-") {
            continue;
        }
        const auto path = python_path(*destination);
        if (resolved(folder / path.filename()) == resolved(path)) {
            const std::string name = platform::name_as_compared(platform::path_text(path.filename()));
            names.insert(folder / platform::path_from_text(name));
        }
    }
    return names;
}

namespace {

using Json = nlohmann::ordered_json;

// Formats a video's core media properties on one line.
std::string media_text(const VideoInfo& info) {
    return std::to_string(info.width) + "x" + std::to_string(info.height) + ", " + format_fixed(info.fps, 3) +
           " fps, " + info.codec_name + ", " + info.pix_fmt + ", " + format_hms(info.duration);
}

const SequenceMetricResult* display_score(const TestVideo& video) {
    return video.result ? video.result->metric_results.sequence("cvvdp") : nullptr;
}

// Appends table rows for CVVDP on additional displays, writing notes and failure lines to `lines`.
void add_other_display_rows(const TestVideo& video, std::vector<std::vector<std::string>>& rows,
                            std::vector<std::string>& lines, TableStyle style) {
    const MetricDefinition& definition = metric_definition("cvvdp");
    for (const TestVideo& other : video.other_displays) {
        for (const std::string& note : other.notes_said) {
            lines.push_back("  note: CVVDP on " + python_string_repr(other.display) + ": " + note);
        }
        const auto* score = display_score(other);
        if (!score) {
            const std::string reason = !other.error.empty() ? other.error
                                       : !other.failures.empty() && !other.failures.front().second.empty()
                                           ? other.failures.front().second
                                           : "not calculated";
            lines.push_back("  CVVDP on " + python_string_repr(other.display) + " failed: " + reason);
            continue;
        }
        const auto label = std::string(definition.label) + " (" + other.display + ")";
        const auto value = definition.format_value(score->score);
        const auto on = ascii_upper(score->provenance.compute_backend);
        if (style == TableStyle::compact) {
            rows.push_back({label, value, other.from_cache ? "cached" : ""});
        } else if (style == TableStyle::detailed) {
            rows.push_back({label, value, with_thousands(other.result->compared_frame_count), "", "", "", "",
                            on + (other.from_cache ? " (cached)" : "")});
        } else {
            rows.push_back({label, value, "", "", "", "", on});
        }
    }
}

// Partial cache hits are recorded per metric in the run facts.
bool saved_score(const TestVideo& video, const std::string& key) {
    return video.from_cache || (video.facts && std::ranges::any_of(video.facts->metrics, [&](const auto& fact) {
        return fact.first == key && fact.second.status == metric_saved;
    }));
}

// Builds a JSON display entry for CVVDP on one display, including any error reason.
ResultsDisplay display_of(const TestVideo& target) {
    ResultsDisplay display{target.display, target.result ? &*target.result : nullptr};
    if (target.result) {
        display.from_saved_scores = saved_score(target, "cvvdp");
    }
    // Additional display entries run CVVDP alone, so they carry their own timing, output paths, and notes;
    // the primary display shares the main video entry.
    if (target.for_display_only) {
        display.own_run = true;
        display.facts = target.facts ? &*target.facts : nullptr;
        display.csv = target.csv_file;
        display.frames_json = target.frames_json_file;
        display.run_file = target.run_file;
        display.notes = target.notes;
        display.note_codes = target.note_codes;
    }
    const auto cvvdp = std::find_if(target.failures.begin(), target.failures.end(),
                                    [](const auto& failure) { return failure.first == "cvvdp"; });
    std::string reason = cvvdp != target.failures.end() ? cvvdp->second : "";
    std::string code = cvvdp != target.failures.end() ? target.failure_code("cvvdp") : "";
    const auto* score = display_score(target);
    if (reason.empty() && (!score || std::isnan(score->score))) {
        // Fall back to the overall run error or first metric failure when CVVDP itself has no recorded error.
        if (!target.error.empty()) {
            reason = target.error;
            code = target.error_code;
        } else if (!target.failures.empty()) {
            reason = target.failures.front().second;
            code = target.failure_code(target.failures.front().first);
        }
    }
    if (!reason.empty()) {
        display.error = reason;
        display.error_code = code.empty() ? std::string(calculation_failed_code) : code;
    }
    return display;
}

// Builds a JSON results entry for `video` compared against `reference`.
ResultsEntry entry_of(const TestVideo& video, const std::filesystem::path& reference, const Summaries& summaries,
                      bool cancelled) {
    ResultsEntry entry{video.path, reference, video.label(), video_status(video, cancelled)};
    entry.info = video.info ? &*video.info : nullptr;
    entry.bitrate = video.result ? video.result->distorted_bitrate : std::nullopt;
    entry.error = video.error;
    entry.error_code = video.error_code;
    entry.notes = video.notes;
    entry.note_codes = video.note_codes;
    entry.csv = video.csv_file;
    entry.frames_json = video.frames_json_file;
    entry.run_file = video.run_file;
    entry.segment_files = video.segment_files;
    if (!video.stills.empty()) {
        entry.stills = stills_json(video.stills);
    }
    entry.alignment = video.alignment;
    for (const auto& [key, reason] : video.failures) {
        entry.failures.push_back({key, reason, video.failure_code(key)});
    }
    entry.result = video.result ? &*video.result : nullptr;
    entry.from_saved_scores = video.from_cache;
    entry.summaries = &summaries;
    // Record the base video path for variant entries created by `--scale-to both` or `--film-grain both`.
    if (!video.variant.empty()) {
        entry.variant_of = video.path;
    }
    entry.cvvdp_display = video.display;
    if (!video.display.empty() || !video.other_displays.empty()) {
        entry.displays.push_back(display_of(video));
        for (const TestVideo& other : video.other_displays) {
            entry.displays.push_back(display_of(other));
        }
    }
    entry.facts = video.facts ? &*video.facts : nullptr;
    if (!video.checks.empty()) {
        entry.gate = gate_json(video.checks);
    }
    return entry;
}

// Appends a side-by-side summary table when two or more videos have results.
void add_summary(std::vector<std::string>& lines, const std::vector<TestVideo>& videos,
                 const std::vector<Summaries>& summaries) {
    std::vector<std::size_t> scored;
    for (std::size_t i = 0; i < videos.size(); ++i) {
        if (videos[i].result) {
            scored.push_back(i);
        }
    }
    if (scored.size() < 2) {
        return;
    }
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (std::any_of(scored.begin(), scored.end(), [&](std::size_t i) { return summaries[i].contains(key); })) {
            keys.push_back(key);
        }
    }
    if (keys.empty()) {
        return;
    }
    std::vector<std::vector<std::string>> rows{{"Video"}};
    for (const std::string& key : keys) {
        rows.front().emplace_back(metric_definition(key).label);
    }
    for (const std::size_t i : scored) {
        std::vector<std::string> cells{videos[i].name()};
        for (const std::string& key : keys) {
            const auto summary = summaries[i].find(key);
            cells.push_back(summary == summaries[i].end()
                                ? ""
                                : metric_definition(key).format_value(summary_number(summary->second.at("score"))));
        }
        rows.push_back(cells);
    }
    lines.emplace_back("");
    lines.emplace_back(std::find(keys.begin(), keys.end(), "cvvdp") != keys.end()
                           ? "Summary (mean scores; CVVDP is one score for the whole video)"
                           : "Summary (mean scores)");
    add_table(lines, rows, false);
}

// Appends the `--difference` table for metrics shared by both videos, plus a note for single-video metrics.
void add_difference(std::vector<std::string>& lines, const std::vector<TestVideo>& videos,
                    const std::vector<Summaries>& summaries, const Json& difference, bool cancelled) {
    lines.emplace_back("");
    lines.push_back("Difference: " + videos[0].name() + " minus " + videos[1].name() +
                    ", per frame (CVVDP per second)" + (cancelled ? ", of the scores finished" : ""));
    std::vector<std::vector<std::string>> rows{{"Metric", "Score", "Mean", "Min", "Max", "Paired"}};
    for (const auto& [key, entry] : difference.items()) {
        const MetricDefinition& definition = metric_definition(key);
        const auto show = [&definition, &entry](const char* field) {
            return definition.format_delta(summary_number(entry.at(field)));
        };
        rows.push_back({std::string(definition.label), show("score"), show("mean"), show("minimum"),
                        show("maximum"), with_thousands(entry.at("paired").get<long long>())});
    }
    if (rows.size() > 1) {
        add_table(lines, rows, false);
    }
    std::vector<std::string> one_only;
    for (std::size_t v = 0; v < 2; ++v) {
        for (const std::string& key : videos[v].metrics) {
            if (summaries[v].contains(key) && !difference.contains(key)) {
                one_only.push_back(std::string(metric_definition(key).label) + " (" + videos[v].name() + ")");
            }
        }
    }
    if (!one_only.empty()) {
        lines.push_back("  note: scored for one video only: " + join(one_only, ", "));
    }
}

// Computes per-frame or per-second score differences (`first - second`) for `key`, or empty if missing in either.
std::vector<double> paired_differences(const ComparisonResult& first, const ComparisonResult& second,
                                       const std::string& key) {
    if (const SequenceMetricResult* mine = first.metric_results.sequence(key)) {
        const SequenceMetricResult* other = second.metric_results.sequence(key);
        return other == nullptr ? std::vector<double>()
                                : second_difference(mine->time, mine->values, other->time, other->values);
    }
    const FrameMetricResult* mine = first.metric_results.frame(key);
    const FrameMetricResult* other = second.metric_results.frame(key);
    return mine == nullptr || other == nullptr
               ? std::vector<double>()
               : frame_difference(mine->frame, mine->values, other->frame, other->values);
}

}  // namespace

std::optional<Json> difference_metrics(const std::vector<TestVideo>& videos, const std::vector<Summaries>& summaries) {
    if (videos.size() != 2 || !videos[0].result || !videos[1].result) {
        return std::nullopt;
    }
    Json metrics = Json::object();
    for (const std::string& key : videos[0].metrics) {
        const auto ours = summaries[0].find(key);
        const auto theirs = summaries[1].find(key);
        if (ours == summaries[0].end() || theirs == summaries[1].end()) {
            continue;
        }
        const std::optional<double> first = summary_number(ours->second.at("score"));
        const std::optional<double> second = summary_number(theirs->second.at("score"));
        const std::optional<DifferenceSummary> points =
            summarize_difference(paired_differences(*videos[0].result, *videos[1].result, key));
        metrics[key] = Json{
            {"score", json_number(first && second ? std::optional(point_difference(*first, *second)) : std::nullopt)},
            {"mean", json_number(points ? std::optional(points->mean) : std::nullopt)},
            {"minimum", json_number(points ? std::optional(points->minimum) : std::nullopt)},
            {"maximum", json_number(points ? std::optional(points->maximum) : std::nullopt)},
            {"paired", points ? points->paired : 0},
        };
    }
    return metrics;
}

std::string TestVideo::name() const {
    if (variant.empty()) {
        return name_of(path);
    }
    return platform::path_text(path.stem()) + variant + platform::path_text(path.extension());
}

std::string TestVideo::label() const { return for_display_only ? name() + " (CVVDP on " + display + ")" : name(); }

std::string TestVideo::file_stem() const {
    return (file_name.empty() ? platform::path_text(path.stem()) : file_name) + variant;
}

std::vector<Summaries> summarize(const std::vector<TestVideo>& videos) {
    std::vector<Summaries> all;
    for (const TestVideo& video : videos) {
        Summaries& summaries = all.emplace_back();
        if (!video.result) {
            continue;
        }
        for (const std::string& key : video.metrics) {
            if (std::optional<Json> summary = metric_summary(*video.result, key)) {
                summaries.emplace(key, std::move(*summary));
            }
        }
    }
    return all;
}

std::string video_status(const TestVideo& video, bool cancelled) {
    std::size_t have = 0;
    for (const std::string& key : video.metrics) {
        if (video.result && video.result->has_metric(key)) {
            ++have;
        }
    }
    const bool others_scored =
        std::all_of(video.other_displays.begin(), video.other_displays.end(), [](const TestVideo& other) {
            return other.result && other.result->has_metric("cvvdp") && other.failures.empty();
        });
    return results_status(!video.metrics.empty() && have == video.metrics.size() && others_scored, have > 0,
                          !video.failures.empty() || !video.error.empty(), cancelled);
}

void Rankings::add(const VideoInfo& source, const std::vector<TestVideo>& videos,
                   const std::vector<Summaries>& summaries) {
    const auto reference = platform::path_text(source.path);
    const auto collect = [&](const TestVideo& video, const std::string& key, std::optional<double> score) {
        if (!video.result || !video.error.empty() || !score || std::isnan(*score)) return;
        if (std::ranges::any_of(video.failures, [&](const auto& failure) { return failure.first == key; })) return;
        auto& group = groups[{key, key == "cvvdp" ? video.display : ""}];
        group.push_back({reference, platform::path_text(video.path), video.name(), *score, saved_score(video, key)});
    };
    for (std::size_t i = 0; i < videos.size(); ++i) {
        for (const auto& [key, summary] : summaries[i]) {
            collect(videos[i], key, summary_number(summary.at("score")));
        }
        for (const auto& other : videos[i].other_displays) {
            if (const auto* score = display_score(other)) collect(other, "cvvdp", score->score);
        }
    }
}

void Rankings::append_to(std::string* text, Json* document) {
    if (document) (*document)["rankings"] = Json::array();
    if (text && groups.empty()) *text += "\nNo successful scores to rank.";
    for (auto& [identity, scores] : groups) {
        const auto& [key, display] = identity;
        const auto& metric = metric_definition(key);
        const bool higher = metric.direction == MetricDirection::higher_is_better;
        std::stable_sort(scores.begin(), scores.end(), [higher](const Score& a, const Score& b) {
            return higher ? a.value > b.value : a.value < b.value;
        });
        // Match the GUI's displayed precision. Equal scores share a place (1, 1, 3).
        const auto first = metric.format_value(scores.front().value);
        const auto last = metric.format_value(scores.back().value);
        std::vector<std::vector<std::string>> rows{{"Rank", "Score", "Result", "Video / reference"}};
        Json* entries = nullptr;
        if (document) {
            auto& group = document->at("rankings").emplace_back(Json{
                {"metric", key}, {"display", display}, {"higher_is_better", higher}, {"entries", Json::array()}});
            entries = &group.at("entries");
        }
        std::size_t place = 0;
        std::string previous;
        for (std::size_t i = 0; i < scores.size(); ++i) {
            const auto& item = scores[i];
            const auto shown = metric.format_value(item.value);
            if (i == 0 || shown != previous) place = i + 1;
            previous = shown;
            const bool best = shown == first;
            const bool worst = shown == last;
            if (entries) {
                entries->push_back({{"rank", place}, {"score", json_number(item.value)}, {"best", best},
                                    {"worst", worst}, {"cached", item.cached}, {"reference", item.reference},
                                    {"test", item.test}, {"label", item.label}});
            }
            if (text) {
                const auto mark = best && worst ? (scores.size() == 1 ? "only" : "all tied")
                                  : best ? "best" : worst ? "worst" : "";
                rows.push_back({std::to_string(place), shown, mark,
                                item.label + " / " + name_of(platform::path_from_text(item.reference)) +
                                    (item.cached ? " (cached)" : "")});
            }
        }
        if (text) {
            std::vector<std::string> lines{"Ranking: " + std::string(metric.label) +
                (display.empty() ? "" : " (" + display + ")") + (higher ? " (higher wins)" : " (lower wins)")};
            add_table(lines, rows, true);
            *text += "\n\n" + join(lines, "\n");
        }
    }
}

std::string results_table(const VideoInfo& source, const std::vector<TestVideo>& videos,
                          const std::vector<Summaries>& summaries, bool cancelled,
                          const std::optional<Json>& difference, TableStyle style) {
    const bool compact = style == TableStyle::compact;
    const bool detailed = style == TableStyle::detailed;
    std::vector<std::string> lines{"Reference: " + name_of(source.path) + (compact ? "" : " (" + media_text(source) + ")")};
    for (std::size_t v = 0; v < videos.size(); ++v) {
        const TestVideo& video = videos[v];
        lines.emplace_back("");
        const std::string status = video_status(video, cancelled);
        std::string head = video.name() + (!compact && video.info ? " (" + media_text(*video.info) + ")" : "");
        if (status != "ok") {
            head += " -- " + ascii_upper(status == "cancelled" ? std::string("canceled") : status);
        } else if (video.from_cache) {
            head += " -- saved scores";
        }
        lines.push_back(head);
        if (!video.error.empty()) {
            lines.push_back("  " + video.error);
        }
        for (const std::string& note : video.notes_said) {
            lines.push_back("  note: " + note);
        }
        for (const auto& [key, reason] : video.failures) {
            const MetricDefinition* definition = find_metric(key);
            lines.push_back("  " + (definition != nullptr ? std::string(definition->label) : "metrics") +
                            " failed: " + reason);
        }
        if (!video.result) {
            continue;
        }
        std::vector<std::vector<std::string>> rows;
        for (const std::string& key : video.metrics) {
            const auto found = summaries[v].find(key);
            if (found == summaries[v].end()) {
                continue;
            }
            const Json& summary = found->second;
            const MetricDefinition& definition = metric_definition(key);
            const auto show = [&definition, &summary](const char* field) {
                return definition.format_value(summary_number(summary.at(field)));
            };
            const std::string on = ascii_upper(summary.at("computed_on").get<std::string>()) +
                                   (detailed && saved_score(video, key) ? " (cached)" : "");
            if (compact || detailed) {
                const bool sequence = definition.kind == MetricKind::sequence;
                const auto label = std::string(definition.label) +
                                   (sequence && !video.display.empty() ? " (" + video.display + ")" : "");
                if (compact) {
                    rows.push_back({label, show("score"), saved_score(video, key) ? "cached" : ""});
                } else {
                    const auto count = with_thousands(summary.at("frames").get<long long>());
                    if (sequence) {
                        rows.push_back({label, show("score"), count, "", "", "", "", on});
                    } else {
                        rows.push_back({label, show("score"), count, show("median"), show("min"), show("max"),
                                        show("worst_1_percent"), on});
                    }
                }
                continue;
            }
            if (definition.kind != MetricKind::frame) {  // Sequence-level metric (one score for the whole video).
                // Label each CVVDP row with its display preset when multiple displays were scored.
                const std::string label = video.other_displays.empty()
                                              ? std::string(definition.label)
                                              : std::string(definition.label) + " (" + video.display + ")";
                rows.push_back({label, show("score"), "", "", "", "", on});
                continue;
            }
            rows.push_back({std::string(definition.label), show("score"), show("median"), show("min"), show("max"),
                            show("worst_1_percent") + " (" + summary.at("worst_is").get<std::string>() + ")", on});
        }
        add_other_display_rows(video, rows, lines, style);
        if (!rows.empty()) {
            if (compact) rows.insert(rows.begin(), {"Metric", "Score", ""});
            else if (detailed) rows.insert(rows.begin(), {"Metric", "Score", "Frames", "Median", "Min", "Max", "1% worst", "On"});
            else rows.insert(rows.begin(), {"Metric", "Mean", "Median", "Min", "Max", "1% worst", "On"});
            add_table(lines, rows, true);
            if (compact) continue;
            const long long compared = scored_frame_count(*video.result);
            lines.push_back("  " + with_thousands(compared) + (compared == 1 ? " frame compared" : " frames compared"));
        }
    }
    if (!compact) add_summary(lines, videos, summaries);
    if (difference) {
        add_difference(lines, videos, summaries, *difference, cancelled);
    }
    if (cancelled) {
        lines.emplace_back("");
        lines.emplace_back("Canceled: the scores finished before that are saved.");
    }
    return join(lines, "\n");
}

Json error_document(const std::optional<std::string>& reference, const std::string& error, const std::string& code,
                    const RunRecord* record) {
    Json document = results_head(false);
    if (reference) {
        document["reference"] = Json{{"path", *reference}};
    }
    document["error"] = error;
    document["error_code"] = code;
    document[reference ? "videos" : "batch"] = Json::array();
    if (record != nullptr) {
        add_run_record(document, *record);
    }
    return document;
}

namespace {

// Returns the reference video's bitrate statistics from the first test video result that populated them.
std::optional<BitrateStats> reference_bitrate(const std::vector<TestVideo>& videos) {
    for (const TestVideo& video : videos) {
        if (video.result && video.result->source_bitrate) {
            return video.result->source_bitrate;
        }
    }
    return std::nullopt;
}

}  // namespace

Json results_document(const VideoInfo& source, const std::vector<TestVideo>& videos,
                      const std::vector<Summaries>& summaries, bool cancelled, const std::optional<Json>& difference,
                      const RunRecord* record) {
    std::vector<ResultsEntry> entries;
    entries.reserve(videos.size());
    for (std::size_t v = 0; v < videos.size(); ++v) {
        // Include the reference path on every entry to match GUI exports (which can mix multiple references).
        entries.push_back(entry_of(videos[v], source.path, summaries[v], cancelled));
    }
    Json document = vml::results_document(&source, entries, cancelled, record, reference_bitrate(videos));
    if (difference) {
        document["difference"] = Json{{"first", platform::path_text(videos[0].path)},
                                      {"second", platform::path_text(videos[1].path)},
                                      {"metrics", *difference}};
    }
    return document;
}

namespace {

enum class VideoFile { csv, frames_json, run };

// Reserve names for primary and extra displays in one folder, in the order they are written.
bool write_video_files(std::vector<TestVideo>& videos, const std::filesystem::path& folder,
                       const Reporter& reporter, VideoFile kind) {
    const bool run = kind == VideoFile::run;
    const bool json = kind == VideoFile::frames_json;
    const std::string type = run ? "run" : json ? "per-frame JSON" : "CSV";
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        reporter.failed("The " + type + " folder could not be made: " + python_os_error(error, folder));
        return false;
    }
    const std::string suffix = run ? std::string(result_suffix) : json ? frames_json_suffix : ".csv";
    auto reserved = reporter.reserved_for(folder);
    bool written = true;
    const auto write = [&](TestVideo& video, const std::string& name) {
        if (!video.result) return;
        const auto path = unique_output_path(folder, name, suffix, reserved);
        try {
            if (run) {
                save_run(*video.result, path, name);
            } else if (json) {
                export_per_frame_json(*video.result, path);
            } else {
                export_csv(*video.result, path);
            }
        } catch (const std::exception& failure) {
            reporter.failed(video.label() + ": the " + (run ? "run file" : type) +
                            " could not be written (" + failure.what() + ")");
            written = false;
            return;
        }
        (run ? video.run_file : json ? video.frames_json_file : video.csv_file) = path;
        reporter.message(video.label() + (run ? ": its result in " : ": per-frame scores in ") +
                         platform::path_text(path));
        if (const auto note = name_taken_note(path, name, suffix)) reporter.failed(*note);
    };
    for (TestVideo& video : videos) {
        const std::string name = video.file_stem();
        write(video, name);
        for (TestVideo& other : video.other_displays) {
            write(other, name + "_" + other.display);
        }
    }
    return written;
}

}  // namespace

bool write_csvs(std::vector<TestVideo>& videos, const std::filesystem::path& folder,
                const Reporter& reporter, bool json) {
    return write_video_files(videos, folder, reporter, json ? VideoFile::frames_json : VideoFile::csv);
}

bool write_run_files(std::vector<TestVideo>& videos, const std::filesystem::path& folder, const Reporter& reporter) {
    return write_video_files(videos, folder, reporter, VideoFile::run);
}

bool write_score_summary(const std::vector<TestVideo>& videos, const std::filesystem::path& reference,
                         const std::filesystem::path& folder, const Settings& settings, const Reporter& reporter) {
    std::vector<ScoreSummaryEntry> entries;
    for (const TestVideo& video : videos) {
        if (video.result) {
            entries.push_back({video.label(), video.path, reference,
                               score_summary(*video.result, settings.cvvdp_presets_json, video.saved_times),
                               video.result->distorted_bitrate, video.result->source_bitrate});
        }
        for (const TestVideo& other : video.other_displays) {
            if (other.result) {
                entries.push_back({other.label(), other.path, reference,
                                   score_summary(*other.result, settings.cvvdp_presets_json),
                                   other.result->distorted_bitrate, other.result->source_bitrate});
            }
        }
    }
    if (entries.empty()) {
        return true;  // Nothing scored; nothing to write.
    }
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        reporter.failed("The score summary folder could not be made: " + python_os_error(error, folder));
        return false;
    }
    auto reserved = reporter.reserved_for(folder);
    const std::string name = platform::path_text(reference.stem());
    const std::filesystem::path json = unique_output_path(folder, name, ".score-summary.json", reserved);
    const std::filesystem::path csv = unique_output_path(folder, name, ".score-summary.csv", reserved);
    const std::vector<std::string>& columns = settings.saved_details_columns;
    bool written = true;
    if (const std::optional<std::string> failure = write_json_file(json, score_summary_json(entries, columns))) {
        reporter.failed("The score summary could not be written: " + *failure);
        written = false;
    }
    if (const std::optional<std::string> failure = write_bytes_file(csv, score_summary_csv(entries, columns))) {
        reporter.failed("The score summary could not be written: " + *failure);
        written = false;
    }
    if (written) {
        reporter.message("Score summary in " + platform::path_text(json) + " and " + platform::path_text(csv));
    }
    return written;
}

bool write_difference_csv(const std::vector<TestVideo>& videos, const std::filesystem::path& folder,
                          const Reporter& reporter) {
    if (videos.size() != 2 || !videos[0].result || !videos[1].result) {
        return true;  // Fewer than two scored videos; tables already explain which video failed.
    }
    // `write_csvs` has already created `folder` (or reported why it failed).
    auto reserved = reporter.reserved_for(folder);
    const std::filesystem::path path =
        unique_output_path(folder, difference_label(videos[0].file_stem(), videos[1].file_stem()), ".csv", reserved);
    const std::string names = videos[0].name() + " minus " + videos[1].name();
    try {
        export_difference_csv(*videos[0].result, *videos[1].result, path);
        reporter.message(names + ": per-frame difference in " + platform::path_text(path));
        return true;
    } catch (const std::exception& failure) {
        reporter.failed(names + ": the CSV could not be written (" + failure.what() + ")");
        return false;
    }
}

void ResultReport::write_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference,
                               bool difference) {
    // Keep trying later exports after a failure. Saved commands write CSV before the other score files.
    if (output.run_dir) {
        written = write_run_files(videos, python_path(*output.run_dir), reporter) && written;
    }
    if (output.csv && !read_from.empty()) {
        written = write_csvs(videos, python_path(*output.csv), reporter) && written;
    }
    if (output.frames_json) {
        written = write_csvs(videos, python_path(*output.frames_json), reporter, true) && written;
    }
    if (output.score_summary) {
        written = write_score_summary(videos, reference, python_path(*output.score_summary), settings, reporter) &&
                  written;
    }
    if (output.csv && read_from.empty()) {
        const auto folder = python_path(*output.csv);
        written = write_csvs(videos, folder, reporter) && written;
        if (difference) {
            written = write_difference_csv(videos, folder, reporter) && written;
        }
    }
    if (!rules.conditions.empty()) {
        for (TestVideo& video : videos) {
            if (video.result) {
                video.segment_evaluation = evaluate_segments(*video.result, rules);
            } else {
                video.segment_evaluation.emplace().coverage.left_out = rules.conditions;
            }
        }
    }
    if (!rules.conditions.empty() && output.segments_dir) {
        written = write_segment_files(videos, rules, python_path(*output.segments_dir), reporter) && written;
    }
    if (output.segments_report) {
        for (TestVideo& video : videos) segments.emplace_back(&video, reference);
    }
}

Json* ResultReport::add(const VideoInfo& source, std::vector<TestVideo>& videos,
                        const std::vector<Summaries>& summaries, bool cancelled,
                        const std::optional<Json>& difference, const RunRecord* record) {
    if (output.stills) {
        written = write_stills(videos, stills, output.stills_from.value_or(default_stills_from),
                               static_cast<std::size_t>(output.stills_count.value_or(default_still_count)), rules,
                               python_path(*output.stills), reporter) && written;
    }
    Json* entry = nullptr;
    if (output.json_path) {
        entry = batch ? &document["batch"].emplace_back() : &document;
        *entry = results_document(source, videos, summaries, cancelled, difference, record);
        if (!read_from.empty()) (*entry)["read_from"] = read_from;
    }
    const bool terminal = output.json_path != "-";
    if (terminal) {
        if (!tables.empty()) tables += "\n";
        tables += results_table(source, videos, summaries, cancelled, difference, style);
        if (output.worst) {
            tables += "\n" + worst_text(videos, static_cast<std::size_t>(*output.worst));
        }
    }
    if (!rules.conditions.empty()) {
        constexpr std::size_t shown_segments = 20;
        const auto text = segments_text(videos, rules, terminal ? std::optional{shown_segments} : std::nullopt, entry);
        if (terminal) tables += "\n" + text;
        if (!output.segments_report) {
            for (TestVideo& video : videos) video.segment_evaluation.reset();
        }
    }
    return entry;
}

bool ResultReport::finish() {
    if (output.segments_report) {
        written = write_segments_report(segments, rules, python_path(*output.segments_report),
                                        read_from.empty() ? "every test video" : "every video", reporter) && written;
        for (const auto& item : segments) item.first->segment_evaluation.reset();
    }
    if (output.json_path == "-") {
        return write_json_answer(*output.json_path, document) && written;
    }
    tables += "\n";
    written = print_results(tables) && written;
    if (output.json_path) {
        if (!write_json_answer(*output.json_path, document)) return false;
        reporter.message("Results as JSON in " + platform::path_text(python_path(*output.json_path)));
    }
    return written;
}

}  // namespace vml::cli

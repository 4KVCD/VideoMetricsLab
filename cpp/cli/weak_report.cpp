#include "weak_report.h"

#include <algorithm>
#include <exception>
#include <iterator>
#include <set>
#include <stdexcept>
#include <system_error>

#include "common.h"
#include "vml/export_csv.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/python_text.h"
#include "vml/temp_files.h"
#include "vml/text_table.h"
#include "vml/time_format.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// One metric's worst dips in `video`, as a table under the metric's name:
// the frame, its time, and every metric's score there, this one's first.
void add_worst_table(std::vector<std::string>& lines, const TestVideo& video, const std::string& key,
                     std::size_t count) {
    const ComparisonResult& result = *video.result;
    const std::optional<ScoreSamples> samples = score_samples(result.metric_results, key);
    if (!samples) {
        return;
    }
    const MetricDefinition& definition = metric_definition(key);
    std::vector<std::string> keys{key};
    for (const std::string& other : video.metrics) {
        if (other != key && score_samples(result.metric_results, other)) {
            keys.push_back(other);
        }
    }
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> header{"Frame", "Time"};
    for (const std::string& column : keys) {
        header.emplace_back(metric_definition(column).short_label);
    }
    rows.push_back(std::move(header));
    for (const WorstFrame& worst : worst_frames(*samples, definition.direction, count)) {
        std::vector<std::string> row{std::to_string(worst.frame), format_hms(worst.time, 3)};
        for (const std::string& column : keys) {
            row.push_back(metric_definition(column).format_value(
                score_at(*score_samples(result.metric_results, column), worst.frame)));
        }
        rows.push_back(std::move(row));
    }
    lines.push_back("");
    lines.push_back(std::string(definition.label) + (samples->per_second ? " (second by second)" : ""));
    if (rows.size() == 1) {
        lines.emplace_back("  no frame has a score");
        return;
    }
    add_table(lines, rows, false);
}

std::string joined(const std::vector<std::string>& lines) {
    std::string text;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        text += (i == 0 ? "" : "\n") + lines[i];
    }
    return text;
}

}  // namespace

SegmentRules segment_rules(const CompareArguments& arguments) {
    SegmentRules rules;
    rules.conditions = arguments.segments;
    rules.all = arguments.segments_all;
    rules.min_frames = arguments.segment_min_frames.value_or(rules.min_frames);
    rules.merge_frames = arguments.segment_merge_frames.value_or(rules.merge_frames);
    return rules;
}

std::string segments_source(const CompareArguments& arguments) {
    return arguments.segments_preset    ? "preset:" + *arguments.segments_preset
           : arguments.segments_profile ? "profile:" + *arguments.segments_profile
                                        : std::string("saved");
}

std::string starting_condition_note(const CompareArguments& arguments, const WeakCondition& condition) {
    return "note: --segments " + segments_source(arguments) + ": weak segments use " + condition.text() +
           ", Worst Frames' default: the profile has no condition on the metrics scored (a condition given after it "
           "takes its place)";
}

std::vector<std::string> take_saved_segments(CompareArguments& arguments, const Settings& settings,
                                             const std::vector<std::string>& asked,
                                             std::optional<WeakCondition>* fallback) {
    const std::string option = "--segments " + segments_source(arguments);
    std::optional<SegmentProfile> profile;
    if (arguments.segments_preset) {
        const SegmentPreset* preset = segment_preset(*arguments.segments_preset);
        if (preset == nullptr) {
            std::string keys;
            for (const SegmentPreset& known : segment_presets()) {
                keys += (keys.empty() ? "" : ", ") + std::string(known.key);
            }
            throw std::invalid_argument(option + ": no weak segment preset has that name; choose from: " + keys);
        }
        profile = SegmentProfile{std::string(preset->key), preset->rules};
    } else {
        profile = arguments.segments_profile ? segment_profile_named(settings, *arguments.segments_profile)
                                             : segment_profile_in_use(settings);
    }
    if (!profile) {
        std::string names;
        for (const SegmentProfile& other : segment_profiles(settings)) {
            names += (names.empty() ? "" : ", ") + (other.name.empty() ? std::string("Default") : other.name);
        }
        throw std::invalid_argument(option + ": no weak segment profile has that name; the app's: " + names);
    }
    const SegmentRules& saved = profile->rules;
    // The conditions given after it: those on a metric replace all the
    // profile's on it, in the first one's place, or are added after them.
    const std::vector<WeakCondition> given = arguments.segments;
    const auto given_on = [&given](const std::string& key) {
        return std::any_of(given.begin(), given.end(), [&key](const WeakCondition& c) { return c.key == key; });
    };
    std::vector<std::string> left_out;
    std::set<std::string> replaced;
    arguments.segments.clear();
    for (const WeakCondition& condition : saved.conditions) {
        if (given_on(condition.key)) {
            if (replaced.insert(condition.key).second) {
                std::copy_if(given.begin(), given.end(), std::back_inserter(arguments.segments),
                             [&condition](const WeakCondition& c) { return c.key == condition.key; });
            }
        } else if (std::find(asked.begin(), asked.end(), condition.key) != asked.end()) {
            arguments.segments.push_back(condition);
        } else {
            left_out.push_back(condition.text());
        }
    }
    for (const WeakCondition& condition : given) {
        if (std::none_of(saved.conditions.begin(), saved.conditions.end(),
                         [&condition](const WeakCondition& c) { return c.key == condition.key; })) {
            arguments.segments.push_back(condition);
        }
    }
    if (arguments.segments.empty() && given.empty() && !arguments.segments_preset) {
        // A profile with no condition on the metrics compared: the starting
        // condition on the metric shown, as the window's exports take it.
        if (const std::optional<WeakCondition> start =
                starting_condition_for(saved.conditions, asked, settings.graph_metric)) {
            arguments.segments.push_back(*start);
            if (fallback != nullptr) {
                *fallback = *start;
            }
        }
    }
    if (saved.conditions.empty() && given.empty() && arguments.segments.empty()) {
        throw std::invalid_argument(option + ": the profile has no conditions; set them in the app's Settings > "
                                    "Weak segments, or give them here (such as \"vmaf<90\")");
    }
    if (arguments.segments.empty() && given.empty()) {
        std::string texts;
        for (const std::string& text : left_out) {
            texts += (texts.empty() ? "" : ", ") + text;
        }
        throw std::invalid_argument(option + ": none of the " + (arguments.segments_preset ? "preset" : "profile") +
                                    "'s conditions (" + texts +
                                    ") is on a metric compared (-m)");
    }
    arguments.segments_all = !arguments.segments_any && (arguments.segments_all || saved.all);
    arguments.segment_min_frames = arguments.segment_min_frames.value_or(saved.min_frames);
    arguments.segment_merge_frames = arguments.segment_merge_frames.value_or(saved.merge_frames);
    return left_out;
}

std::optional<std::string> segments_refusal(const std::vector<WeakCondition>& conditions,
                                            const std::vector<std::string>& asked) {
    for (const WeakCondition& condition : conditions) {
        if (std::find(asked.begin(), asked.end(), condition.key) == asked.end()) {
            return "--segments: " + condition.key + " is not one of the metrics compared (-m)";
        }
    }
    return std::nullopt;
}

std::string worst_text(const std::vector<TestVideo>& videos, std::size_t count) {
    std::vector<std::string> lines;
    for (const TestVideo& video : videos) {
        if (!video.result) {
            continue;
        }
        lines.push_back("");
        lines.push_back(video.name() + ": each metric's " + std::to_string(count) +
                        " worst dips (a frame within 1 s of a worse one is part of its dip)");
        for (const std::string& key : video.metrics) {
            add_worst_table(lines, video, key, count);
        }
    }
    return joined(lines);
}

namespace {

// A video's segments' first line: how many, where which conditions hold, and their frames and time.
std::string segments_head(const TestVideo& video, const SegmentRules& rules, const std::vector<WeakSegment>& segments,
                          const Json& summary) {
    std::string conditions;
    for (const WeakCondition& condition : rules.conditions) {
        conditions += (conditions.empty() ? "" : rules.all ? " and " : " or ") + condition.text();
    }
    std::string head = video.name() + ": " + with_thousands(static_cast<long long>(segments.size())) +
                       (segments.size() == 1 ? " segment" : " segments") + " where " + conditions;
    if (!segments.empty()) {
        const long long frames = summary.at("weak_frames").get<long long>();
        head += ": " + with_thousands(frames) + (frames == 1 ? " frame, " : " frames, ") +
                format_fixed(summary.at("weak_seconds").get<double>(), 3) + " s";
        if (summary.at("weak_percent").is_number()) {
            head += ", " + format_fixed(summary.at("weak_percent").get<double>(), 1) + "% of the frames compared";
        }
    }
    return head;
}

// The legend under the head: each condition's frames and how many are in the segments, as the Worst Frames tab
// says them under its conditions; the conditions left out (`unscored`, said as `said_left_out`); and why frames
// that hold are in no segment.
void add_segments_legend(std::vector<std::string>& lines, const SegmentRules& rules, const Json& summary,
                         const std::vector<WeakCondition>& unscored, const std::string& said_left_out) {
    bool left_out = false;
    for (const Json& count : summary.at("condition_counts")) {
        const long long holds = count.at("holds").get<long long>();
        const long long in = count.at("in_segments").get<long long>();
        const std::string frames = with_thousands(holds) + (holds == 1 ? " frame" : " frames");
        lines.push_back("  " + count.at("condition").get<std::string>() + ": " +
                        (holds == 0    ? std::string("no frame")
                         : in == 0     ? frames + ", in no segment"
                         : in == holds ? frames + (holds == 1 ? ", in a segment" : ", all in segments")
                                       : frames + ", " + with_thousands(in) + " of them in segments"));
        left_out = left_out || in < holds;
    }
    if (!said_left_out.empty()) {
        lines.push_back("  " + said_left_out + ": left out, as it has no scores of " +
                        (unscored.size() == 1 ? "its metric" : "their metrics"));
    }
    if (left_out && rules.min_frames > 1) {
        lines.push_back("  Runs shorter than " + std::to_string(rules.min_frames) + " frames are left out.");
    }
    if (left_out && rules.all && rules.conditions.size() > 1) {
        lines.push_back("  A frame is weak only where every condition holds on it.");
    }
}

// The segments table's header: the frames and times, then each metric's end and mean, and with `weak_by` which
// conditions made each segment weak.
std::vector<std::string> segments_table_header(const SegmentRules& rules, const WeakSegment& first, bool weak_by) {
    std::vector<std::string> header{"First", "Last", "Frames", "Start", "End"};
    for (const SegmentMetric& metric : first.metrics) {
        // The end the metric's conditions look for (segment_end):
        // VMAF's lowest, or its highest for vmaf>98; Butteraugli's highest.
        const MetricDefinition& definition = metric_definition(metric.key);
        const std::string label(definition.short_label);
        header.push_back(label + (segment_end(rules, definition) == SegmentEnd::highest ? " max" : " min"));
        header.push_back(label + " mean");
    }
    if (weak_by) {
        header.emplace_back("Weak by");
    }
    return header;
}

std::vector<std::string> segment_row(const SegmentRules& rules, const WeakSegment& segment, bool weak_by) {
    std::vector<std::string> row{std::to_string(segment.first_frame), std::to_string(segment.last_frame),
                                 std::to_string(segment.frames()), format_hms(segment.start_time, 3),
                                 format_hms(segment.end_time, 3)};
    for (const SegmentMetric& metric : segment.metrics) {
        const MetricDefinition& definition = metric_definition(metric.key);
        row.push_back(definition.format_value(segment_end_value(metric, segment_end(rules, definition))));
        row.push_back(definition.format_value(metric.mean));
    }
    if (weak_by) {
        std::string held;
        for (std::size_t c = 0; c < rules.conditions.size() && c < segment.condition_frames.size(); ++c) {
            if (segment.condition_frames[c] > 0) {
                held += (held.empty() ? "" : ", ") + rules.conditions[c].text();
            }
        }
        row.push_back(held);
    }
    return row;
}

// One video's segments: by the conditions on metrics it has scores of, as its --segments-dir file and the JSON;
// the others are said left out. At most `shown` rows.
void add_video_segments(std::vector<std::string>& lines, const TestVideo& video, const SegmentRules& given,
                        std::size_t shown) {
    std::vector<WeakCondition> unscored;
    const SegmentRules rules = scored_rules(video.result->metric_results, given, &unscored);
    std::string said_left_out;
    for (const WeakCondition& condition : unscored) {
        said_left_out += (said_left_out.empty() ? "" : ", ") + condition.text();
    }
    lines.push_back("");
    if (rules.conditions.empty()) {
        lines.push_back(video.name() + ": no weak segments: it has no scores of the conditions' metrics (" +
                        said_left_out + ", left out)");
        return;
    }
    const std::vector<WeakSegment> segments = weak_segments(*video.result, rules);
    const Json summary = segments_summary_json(*video.result, rules, segments);
    lines.push_back(segments_head(video, rules, segments, summary));
    add_segments_legend(lines, rules, summary, unscored, said_left_out);
    if (segments.empty()) {
        return;
    }
    // With more than one condition, any of which makes a frame weak:
    // which of them made each segment weak (the tab's Weak by column).
    const bool weak_by = rules.conditions.size() > 1 && !rules.all;
    std::vector<std::vector<std::string>> rows{segments_table_header(rules, segments.front(), weak_by)};
    for (std::size_t i = 0; i < segments.size() && i < shown; ++i) {
        rows.push_back(segment_row(rules, segments[i], weak_by));
    }
    add_table(lines, rows, weak_by);
    if (segments.size() > shown) {
        lines.push_back("  ... and " + with_thousands(static_cast<long long>(segments.size() - shown)) +
                        " more (all in --segments-dir's files and the --json)");
    }
}

}  // namespace

std::string segments_text(const std::vector<TestVideo>& videos, const SegmentRules& given, std::size_t shown) {
    std::vector<std::string> lines;
    for (const TestVideo& video : videos) {
        if (video.result) {
            add_video_segments(lines, video, given, shown);
        }
    }
    return joined(lines);
}

void add_segments_json(Json& document, const std::vector<TestVideo>& videos, const SegmentRules& rules) {
    Json& entries = document.at("videos");
    for (std::size_t v = 0; v < videos.size() && v < entries.size(); ++v) {
        if (videos[v].result) {
            // As its --segments-dir file: by the conditions on metrics it
            // has scores of, the others in "left_out".
            std::vector<WeakCondition> left_out;
            const SegmentRules used = scored_rules(videos[v].result->metric_results, rules, &left_out);
            entries[v]["weak_segments"] = video_segments_json(*videos[v].result, weak_segments(*videos[v].result, used),
                                                              used, left_out);
        }
    }
}

bool write_segment_files(std::vector<TestVideo>& videos, const SegmentRules& rules,
                         const std::filesystem::path& folder,
                         const std::function<void(const std::string&)>& message,
                         const std::function<void(const std::string&)>& failed) {
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        failed("The segments folder could not be made: " + python_os_error(error, folder));
        return false;
    }
    bool written = true;
    std::set<std::filesystem::path> reserved;
    for (TestVideo& video : videos) {
        if (!video.result) {
            continue;
        }
        // As the window's exports make it: by the conditions on metrics it
        // has scores for, the rest said in the JSON.
        const VideoSegmentsFile file = video_segments_file(*video.result, rules, true, true);
        const std::string suffix = "." + file.suffix;
        const std::vector<std::filesystem::path> paths =
            unique_output_paths(folder, video.file_stem(), {suffix + ".json", suffix + ".csv"}, reserved);
        try {
            if (const std::optional<std::string> wrong = write_bytes_file(paths[0], file.json)) {
                throw std::runtime_error(*wrong);
            }
            write_file_whole(paths[1], file.csv);
        } catch (const std::exception& failure) {
            failed(video.name() + ": the segment files could not be written (" + failure.what() + ")");
            written = false;
            continue;
        }
        video.segment_files = paths;
        message(video.name() + ": its weak segments in " + platform::path_text(paths[0]) + " and .csv");
    }
    return written;
}

std::optional<std::string> write_segments_report(
    const std::vector<std::pair<const TestVideo*, std::filesystem::path>>& videos, const SegmentRules& rules,
    const std::filesystem::path& file) {
    std::vector<SegmentsReportVideo> report;
    for (const auto& [video, reference] : videos) {
        if (video->result) {
            report.push_back({video->name(), platform::path_text(video->path), platform::path_text(reference),
                              &*video->result});
        }
    }
    if (ascii_lower(platform::path_text(file.extension())) == ".csv") {
        try {
            write_file_whole(file, segments_report_csv(report, rules));
        } catch (const std::exception& failure) {
            return failure.what();
        }
        return std::nullopt;
    }
    return write_json_file(file, segments_report_json(report, rules));
}

}  // namespace vml::cli

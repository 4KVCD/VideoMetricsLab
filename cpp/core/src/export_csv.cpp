#include "vml/export_csv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "vml/append.h"
#include "vml/difference.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// Legacy columns come first in their fixed historical order.
constexpr std::array<std::string_view, 5> first_columns{"vmaf", "vmaf_neg", "psnr", "ssim", "xpsnr"};
// Omit HDR VMAF, in-app metrics, and per-plane metrics from CSV headers unless scored,
// so standard exports keep their historical columns.
bool scored_only_column(const MetricDefinition& metric) {
    return metric.scorer == MetricScorer::structural || metric.key == "vmaf_hdr" || scored_in_app(metric.key) || metric.is_plane();
}

template <std::size_t N>
bool is_one_of(const std::array<std::string_view, N>& keys, std::string_view key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// Returns frame metric keys in CSV column order for `scores`.
std::vector<std::string> column_keys(const MetricResultSet& scores) {
    std::vector<std::string> keys;
    for (const std::string_view first : first_columns) {
        keys.emplace_back(first);
    }
    for (const MetricDefinition& metric : metrics()) {
        if (metric.kind == MetricKind::frame && !is_one_of(first_columns, metric.key) &&
            (!scored_only_column(metric) || scores.frame(metric.key) != nullptr)) {
            keys.emplace_back(metric.key);
        }
    }
    return keys;
}

constexpr double blank = std::numeric_limits<double>::quiet_NaN();

// Aligned scores already have the right layout. Only scatter sparse samples
// or own calculated differences. Missing legacy columns take no row storage.
struct CsvColumn {
    std::span<const float> direct;
    std::vector<double> mapped;

    double operator[](std::size_t row) const {
        if (!direct.empty()) return direct[row];
        return mapped.empty() ? blank : mapped[row];
    }
};

// Tabular per-frame score layout for CSV/JSON export (NaN = blank cell).
struct CsvTable {
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<std::string> names;  // metric column names after frame, time_s
    std::vector<CsvColumn> values;  // Same order as names.
    std::optional<MetricResultSet> legacy;  // Own renamed v1 scores for the lifetime of direct views.

    std::size_t row_of(int frame) const {
        return static_cast<std::size_t>(std::lower_bound(frames.begin(), frames.end(), frame) - frames.begin());
    }
};

// The input result outlives formatting. Only legacy runs need a normalized copy.
CsvTable csv_table(const ComparisonResult& result, const MetricResultSet* subtract = nullptr) {
    CsvTable table;
    table.legacy = with_v1_in_its_column(result);
    const auto& metrics = table.legacy ? *table.legacy : result.metric_results;
    table.names = column_keys(metrics);
    const SequenceMetricResult* cvvdp = metrics.sequence("cvvdp");
    // Most metrics share a timeline. Append each distinct sequence only once.
    std::vector<const std::vector<int>*> timelines;
    const auto include = [&](const std::vector<int>& frames) {
        if (std::ranges::any_of(timelines, [&](const auto* seen) { return *seen == frames; })) return;
        timelines.push_back(&frames);
        append(table.frames, frames);
    };
    for (const std::string& key : table.names) {
        if (const auto* column = metrics.frame(key)) include(column->frame);
    }
    if (cvvdp && cvvdp->has_timeline()) include(cvvdp->frame);
    if (!std::ranges::is_sorted(table.frames)) std::ranges::sort(table.frames);
    table.frames.erase(std::unique(table.frames.begin(), table.frames.end()), table.frames.end());
    // Add a synthetic row 0 when only a whole-video CVVDP score is present.
    const bool score_alone = cvvdp != nullptr && table.frames.empty();
    if (score_alone) {
        table.frames.push_back(0);
    }

    table.times.assign(table.frames.size(), blank);
    if (score_alone) {
        table.times.front() = 0.0;
    }
    // Timestamps use the first known value, even in a difference column
    // with no matching metric. For duplicate frames the last score wins.
    std::size_t missing_times = score_alone ? 0 : table.frames.size();
    const auto rows = [&](const auto& samples, bool aligned, auto store) {
        for (std::size_t i = 0; i < samples.frame.size(); ++i) {
            const std::size_t row = aligned ? i : table.row_of(samples.frame[i]);
            if (missing_times && std::isnan(table.times[row]) && !std::isnan(samples.time[i])) {
                table.times[row] = samples.time[i];
                --missing_times;
            }
            store(row, i);
        }
    };
    table.values.reserve(table.names.size() + (cvvdp ? 2 : 0));
    for (const std::string& key : table.names) {
        auto& column = table.values.emplace_back();
        const auto* mine = metrics.frame(key);
        if (!mine) continue;
        const auto* other = subtract ? subtract->frame(key) : nullptr;
        const bool aligned = mine->frame == table.frames;
        std::vector<double> differences;
        if (other) differences = frame_difference(mine->frame, mine->values, other->frame, other->values);
        if (aligned || (subtract && !other)) {
            if (!subtract) column.direct = mine->values;
            else column.mapped = std::move(differences);
            if (missing_times) rows(*mine, aligned, [](auto, auto) {});
            continue;
        }
        column.mapped.assign(table.frames.size(), blank);
        rows(*mine, false, [&](std::size_t row, std::size_t i) {
            column.mapped[row] = other ? differences[i] : mine->values[i];
        });
    }
    if (cvvdp) {
        table.names.emplace_back("cvvdp_second_jod");
        table.names.emplace_back("cvvdp_video_jod");
        auto& seconds = table.values.emplace_back().mapped;
        seconds.assign(table.frames.size(), blank);
        auto& video = table.values.emplace_back().mapped;
        video.assign(table.frames.size(), blank);
        if (cvvdp->has_timeline()) {
            const auto* other = subtract ? subtract->sequence("cvvdp") : nullptr;
            std::vector<double> differences;
            if (other && other->has_timeline()) {
                differences = second_difference(cvvdp->time, cvvdp->values, other->time, other->values);
            }
            rows(*cvvdp, cvvdp->frame == table.frames, [&](std::size_t row, std::size_t i) {
                if (!subtract) {
                    seconds[row] = cvvdp->values[i];
                    video[row] = cvvdp->score;
                } else if (!differences.empty()) {
                    seconds[row] = differences[i];
                    video[row] = cvvdp->score - other->score;
                }
            });
        } else if (!subtract) {
            video.front() = cvvdp->score;
        }
    }
    return table;
}

// Formats CsvTable as CRLF-terminated CSV (all cells are numeric/identifiers, no quoting needed).
std::string csv_text(const CsvTable& table) {
    std::string text = "frame,time_s";
    for (const std::string& name : table.names) {
        text += "," + name;
    }
    text += "\r\n";
    for (std::size_t row = 0; row < table.frames.size(); ++row) {
        text += std::to_string(table.frames[row]) + "," + format_fixed(table.times[row], 6);
        for (const auto& column : table.values) {
            const double value = column[row];
            text += "," + (std::isnan(value) ? std::string() : python_repr(value));
        }
        text += "\r\n";
    }
    return text;
}

void write_csv_table(const CsvTable& table, const std::filesystem::path& path) {
    write_file_whole(path, [text = csv_text(table)](std::ostream& file) { file << text; });
}

}  // namespace

void export_csv(const ComparisonResult& result, const std::filesystem::path& path) {
    write_csv_table(csv_table(result), path);
}

namespace {

// Serializes CsvTable as per-frame JSON (one row array per line; NaN -> null, inf -> "inf").
std::string json_text(const CsvTable& table, const ComparisonResult& result) {
    using Json = nlohmann::ordered_json;
    Json columns = Json::array({"frame", "time_s"});
    for (const std::string& name : table.names) {
        columns.push_back(name);
    }
    Json head = document_head(frames_format);
    head.update(Json{{"reference", platform::path_text(result.source)},
                     {"test", platform::path_text(result.distorted)},
                     {"fps", result.fps},
                     {"columns", columns}});
    std::string text = python_json_dumps(head);
    text.resize(text.size() - 2);  // the closing "\n}"
    text += ",\n  \"rows\": [";
    for (std::size_t row = 0; row < table.frames.size(); ++row) {
        text += row == 0 ? "\n    [" : ",\n    [";
        text += std::to_string(table.frames[row]);
        text += ", " + python_json_dumps(std::round(table.times[row] * 1e6) / 1e6);
        for (const auto& column : table.values) {
            const double value = column[row];
            text += ", " + (std::isnan(value) ? std::string("null") : python_json_dumps(json_number(value)));
        }
        text += "]";
    }
    text += table.frames.empty() ? "]\n}\n" : "\n  ]\n}\n";
    return text;
}

}  // namespace

std::string per_frame_json(const ComparisonResult& result) {
    return json_text(csv_table(result), result);
}

PerFrameTexts per_frame_texts(const ComparisonResult& result, bool csv, bool json) {
    PerFrameTexts texts;
    if (!csv && !json) {
        return texts;
    }
    const CsvTable table = csv_table(result);
    if (csv) {
        texts.csv = csv_text(table);
    }
    if (json) {
        texts.json = json_text(table, result);
    }
    return texts;
}

void export_per_frame_json(const ComparisonResult& result, const std::filesystem::path& path) {
    write_file_whole(path, [text = per_frame_json(result)](std::ostream& file) { file << text; });
}

void export_difference_csv(const ComparisonResult& first, const ComparisonResult& second,
                           const std::filesystem::path& path) {
    const auto legacy = with_v1_in_its_column(second);
    write_csv_table(csv_table(first, legacy ? &*legacy : &second.metric_results), path);
}

}  // namespace vml

#include "vml/export_csv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "vml/append.h"
#include "vml/difference.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// The columns the export always had come first, in their old order, so a
// new metric never moves them.
constexpr std::array<std::string_view, 5> first_columns{"vmaf", "vmaf_neg", "psnr", "ssim", "xpsnr"};
// Whether only exports that have its scores get the column, so that every
// other export keeps the columns it always had: HDR VMAF scores PQ videos
// only, and the app's own metrics (scored_in_app) and the planes are off
// unless asked for.
bool scored_only_column(const MetricDefinition& metric) {
    return metric.key == "vmaf_hdr" || scored_in_app(metric.key) || metric.is_plane();
}

template <std::size_t N>
bool is_one_of(const std::array<std::string_view, N>& keys, std::string_view key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// The frame metrics in the CSV's order, for an export of `scores`.
std::vector<std::string> column_keys(const MetricResultSet& scores) {
    std::vector<std::string> keys;
    for (const std::string_view first : first_columns) {
        keys.emplace_back(first);
    }
    for (const MetricDefinition& metric : metrics()) {
        if (metric.kind == MetricKind::frame && !is_one_of(first_columns, metric.key) &&
            (!scored_only_column(metric) || scores.frame(std::string(metric.key)) != nullptr)) {
            keys.emplace_back(metric.key);
        }
    }
    return keys;
}

// A result's metrics as they are exported: an old result whose VMAF was
// scored with a bundled VMAF v1 model (from before VMAF v1 had a column of
// its own) has that VMAF in the vmaf_v1 column.
MetricResultSet portable_metric_results(const ComparisonResult& result) {
    const FrameMetricResult* vmaf = result.metric_results.frame("vmaf");
    const bool v1_choice = result.model_choice && is_builtin_model_choice(*result.model_choice);
    if (!v1_choice || vmaf == nullptr || result.metric_results.has("vmaf_v1")) {
        return result.metric_results;
    }
    MetricResultSet moved;
    for (const std::string& key : result.metric_results.keys()) {
        if (key == "vmaf") {
            FrameMetricResult renamed = *vmaf;
            renamed.key = "vmaf_v1";
            moved.add(renamed);
        } else if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            moved.add(*frame);
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            moved.add(*sequence);
        }
    }
    return moved;
}

// A result's scores as export_csv lays them out: every frame any metric
// scored, in order, with its time (the first column's that has the frame),
// and each column's cell on each row (NaN: blank).
struct CsvTable {
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<std::string> names;  // the columns after frame and time_s
    std::map<std::string, std::vector<double>> values;

    std::size_t row_of(int frame) const {
        return static_cast<std::size_t>(std::lower_bound(frames.begin(), frames.end(), frame) - frames.begin());
    }
};

constexpr double blank = std::numeric_limits<double>::quiet_NaN();

CsvTable csv_table(const MetricResultSet& metrics) {
    CsvTable table;
    const std::vector<std::string> keys = column_keys(metrics);
    const SequenceMetricResult* cvvdp = metrics.sequence("cvvdp");
    for (const std::string& key : keys) {
        if (const FrameMetricResult* column = metrics.frame(key)) {
            append(table.frames, column->frame);
        }
    }
    if (cvvdp != nullptr && cvvdp->has_timeline()) {
        append(table.frames, cvvdp->frame);
    }
    std::sort(table.frames.begin(), table.frames.end());
    table.frames.erase(std::unique(table.frames.begin(), table.frames.end()), table.frames.end());
    // A CVVDP score alone, with no per-second values: a row to hold it.
    const bool score_alone = cvvdp != nullptr && table.frames.empty();
    if (score_alone) {
        table.frames.push_back(0);
    }

    table.times.assign(table.frames.size(), blank);
    if (score_alone) {
        table.times.front() = 0.0;
    }
    table.names = keys;
    const auto fill = [&table](const std::vector<int>& at, const std::vector<double>& their_times,
                               const auto& their_values, std::vector<double>& column) {
        for (std::size_t i = 0; i < at.size(); ++i) {
            const std::size_t row = table.row_of(at[i]);
            column[row] = static_cast<double>(their_values[i]);
            if (std::isnan(table.times[row])) {
                table.times[row] = their_times[i];
            }
        }
    };
    for (const std::string& key : keys) {
        std::vector<double>& column = table.values[key] = std::vector<double>(table.frames.size(), blank);
        if (const FrameMetricResult* result_column = metrics.frame(key)) {
            fill(result_column->frame, result_column->time, result_column->values, column);
        }
    }
    if (cvvdp != nullptr) {
        // The JOD of the second starting at each row's frame, and the whole
        // video's JOD on the same rows.
        std::vector<double>& second = table.values["cvvdp_second_jod"] =
            std::vector<double>(table.frames.size(), blank);
        std::vector<double>& video = table.values["cvvdp_video_jod"] = std::vector<double>(table.frames.size(), blank);
        if (cvvdp->has_timeline()) {
            fill(cvvdp->frame, cvvdp->time, cvvdp->values, second);
            for (const int frame : cvvdp->frame) {
                video[table.row_of(frame)] = cvvdp->score;
            }
        } else {
            video.front() = cvvdp->score;  // no seconds to put it on: the first row
        }
        table.names.emplace_back("cvvdp_second_jod");
        table.names.emplace_back("cvvdp_video_jod");
    }
    return table;
}

// Python's csv.writer: comma-separated, rows ended with CR LF; none of
// these cells needs quotes.
std::string csv_text(const CsvTable& table) {
    std::string text = "frame,time_s";
    for (const std::string& name : table.names) {
        text += "," + name;
    }
    text += "\r\n";
    for (std::size_t row = 0; row < table.frames.size(); ++row) {
        text += std::to_string(table.frames[row]) + "," + format_fixed(table.times[row], 6);
        for (const std::string& name : table.names) {
            const double value = table.values.at(name)[row];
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
    write_csv_table(csv_table(portable_metric_results(result)), path);
}

namespace {

// export_csv's table as JSON (per_frame_json): its head, the videos the
// scores are of, the CSV's header as "columns", and each of its rows a list
// in "rows", one a line, a blank cell null. Numbers as Python writes them
// but an endless one, "inf" (json_number), the time rounded as the CSV
// writes it.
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
        for (const std::string& name : table.names) {
            const double value = table.values.at(name)[row];
            text += ", " + (std::isnan(value) ? std::string("null") : python_json_dumps(json_number(value)));
        }
        text += "]";
    }
    text += table.frames.empty() ? "]\n}\n" : "\n  ]\n}\n";
    return text;
}

}  // namespace

std::string per_frame_csv(const ComparisonResult& result) {
    return csv_text(csv_table(portable_metric_results(result)));
}

std::string per_frame_json(const ComparisonResult& result) {
    return json_text(csv_table(portable_metric_results(result)), result);
}

PerFrameTexts per_frame_texts(const ComparisonResult& result, bool csv, bool json) {
    PerFrameTexts texts;
    if (!csv && !json) {
        return texts;
    }
    const CsvTable table = csv_table(portable_metric_results(result));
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
    const MetricResultSet ours = portable_metric_results(first);
    const MetricResultSet theirs = portable_metric_results(second);
    CsvTable table = csv_table(ours);  // the first's rows, times and columns
    for (const std::string& key : column_keys(ours)) {
        std::vector<double>& column = table.values.at(key);
        std::fill(column.begin(), column.end(), blank);
        const FrameMetricResult* mine = ours.frame(key);
        const FrameMetricResult* other = theirs.frame(key);
        if (mine != nullptr && other != nullptr) {
            const std::vector<double> differences =
                frame_difference(mine->frame, mine->values, other->frame, other->values);
            for (std::size_t i = 0; i < differences.size(); ++i) {
                column[table.row_of(mine->frame[i])] = differences[i];
            }
        }
    }
    if (const SequenceMetricResult* mine = ours.sequence("cvvdp")) {
        std::vector<double>& seconds = table.values.at("cvvdp_second_jod");
        std::vector<double>& video = table.values.at("cvvdp_video_jod");
        std::fill(seconds.begin(), seconds.end(), blank);
        std::fill(video.begin(), video.end(), blank);
        const SequenceMetricResult* other = theirs.sequence("cvvdp");
        if (mine->has_timeline() && other != nullptr && other->has_timeline()) {
            const std::vector<double> differences =
                second_difference(mine->time, mine->values, other->time, other->values);
            for (std::size_t i = 0; i < differences.size(); ++i) {
                const std::size_t row = table.row_of(mine->frame[i]);
                seconds[row] = differences[i];
                video[row] = mine->score - other->score;
            }
        }
    }
    write_csv_table(table, path);
}

}  // namespace vml

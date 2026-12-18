#include "vml/rate_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/csv_rows.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/scored_part.h"

namespace vml {

namespace {

// Parses a required numeric CSV cell, throwing with line and column context on error.
double number_in(const std::string& cell, const std::string& column, std::size_t line) {
    const std::optional<double> value = python_float(cell);
    if (!value) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + column + " is not a number: " +
                                 python_string_repr(cell));
    }
    return *value;
}

// Parses one CSV row into a RateTable::Encode.
RateTable::Encode encode_of(const CsvRow& row, const std::vector<std::string>& columns) {
    check_csv_width(row, columns.size());
    RateTable::Encode encode;
    for (std::size_t index = 0; index < columns.size(); ++index) {
        const std::string& column = columns[index];
        const std::string cell(python_strip(row.fields[index]));
        if (column.empty()) {
            continue;  // skip unnamed columns
        }
        if (column == "sequence") {
            encode.sequence = cell;
        } else if (column == "kbps") {
            encode.kbps = number_in(cell, column, row.line);
        } else if (find_metric(column) != nullptr) {
            encode.scores[column] = cell.empty() ? std::nullopt : std::optional(number_in(cell, column, row.line));
        } else {
            encode.text[column] = cell;
        }
    }
    if (encode.sequence.empty()) {
        throw std::runtime_error("line " + std::to_string(row.line) + ": no sequence");
    }
    return encode;
}

}  // namespace

RateTable read_rate_table(std::string_view text, const std::string& name) {
    try {
        const std::vector<CsvRow> rows = csv_rows(text);
        if (rows.empty()) {
            throw std::runtime_error("it is empty");
        }
        RateTable table;
        const std::vector<std::string> header = csv_columns(rows.front(), {"sequence", "kbps"});
        table.columns = header;
        std::erase(table.columns, std::string());  // drop unnamed columns (also skipped in encode_of)
        for (const MetricDefinition& metric : metrics()) {
            if (std::ranges::count(table.columns, metric.key) > 0) {
                table.metric_keys.emplace_back(metric.key);
            }
        }
        for (std::size_t index = 1; index < rows.size(); ++index) {
            table.encodes.push_back(encode_of(rows[index], header));
        }
        return table;
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(name + ": " + error.what());
    }
}

namespace {

// Extracts a RateTable::Encode from one results-JSON video object, or nullopt if it
// lacks a usable score/bitrate pair (e.g. failed, resolution test, variant, or unrated range).
std::optional<RateTable::Encode> document_encode(const nlohmann::json& video, const std::string& stat) {
    if (!video.is_object()) {
        return std::nullopt;
    }
    const std::string status = video.value("status", std::string("ok"));
    if (status != "ok" && status != "partial") {
        return std::nullopt;  // skip failed or cancelled entries
    }
    // Exclude entries that would distort BD-rate curves:
    // - resolution tests (test video is the reference at reference bitrate)
    // - range runs without a per-range scored_bit_rate (bitrate would be the whole file's)
    // - variant rows (film-grain twin, "Test both" companion, extra CVVDP display)
    //   which share the primary row's bitrate.
    const auto marked = [&video](const char* key) {
        const auto found = video.find(key);
        return found != video.end() && !found->is_null();
    };
    const auto whole = video.find("whole_file");
    const bool whole_said = whole != video.end() && whole->is_boolean();
    // Range runs are eligible if they recorded their own scored_bit_rate (KI-31).
    const auto part_rate = video.find("scored_bit_rate");
    const bool part_rated = part_rate != video.end() && part_rate->is_number() && part_rate->get<double>() > 0;
    if (whole_said && *whole == false && !part_rated) {
        return std::nullopt;
    }
    if (marked("resolution_test") || marked("variant_of")) {
        return std::nullopt;
    }
    if (const auto settings = video.find("settings"); settings != video.end() && settings->is_object()) {
        // Legacy fallback when whole_file is absent: check settings.range.whole.
        if (const auto range = settings->find("range"); !whole_said && !part_rated && range != settings->end() &&
                                                         range->is_object() && !range->value("whole", true)) {
            return std::nullopt;
        }
        if (const auto scaling = settings->find("scaling");
            scaling != settings->end() && scaling->is_object() &&
            scaling->contains("resolution_test") && !scaling->at("resolution_test").is_null()) {
            return std::nullopt;
        }
    }
    const auto rate = part_rated ? part_rate : video.find("bit_rate");
    const auto reference = video.find("reference");
    if (rate == video.end() || !rate->is_number() || rate->get<double>() <= 0 || reference == video.end() ||
        !reference->is_string()) {
        return std::nullopt;
    }
    RateTable::Encode encode;
    encode.reference = reference->get<std::string>();
    encode.sequence = platform::path_text(platform::path_from_text(encode.reference).stem());
    encode.kbps = rate->get<double>() / 1000;
    if (!part_rated && video.value("bit_rate_of", nlohmann::json()) == "file") {
        const auto path = video.find("path");
        encode.whole_file_video = path != video.end() && path->is_string()
                                      ? platform::path_text(platform::path_from_text(path->get<std::string>()).filename())
                                      : encode.sequence;
    }
    if (const auto scores = video.find("metrics"); scores != video.end() && scores->is_object()) {
        for (const MetricDefinition& metric : metrics()) {
            const auto found = scores->find(std::string(metric.key));
            if (found == scores->end() || !found->is_object()) {
                continue;
            }
            const auto score = found->find(stat);
            if (score != found->end() && score->is_number()) {
                encode.scores[std::string(metric.key)] = score->get<double>();
            } else if (score != found->end() && score->is_string() && score->get<std::string>() == "inf") {
                encode.scores[std::string(metric.key)] = std::numeric_limits<double>::infinity();
            } else {
                encode.scores[std::string(metric.key)] = std::nullopt;
            }
        }
    }
    return encode;
}

// Builds a RateTable from JSON-derived encodes with columns: sequence, kbps, and present metrics.
RateTable table_of_encodes(std::vector<RateTable::Encode> encodes) {
    RateTable table;
    table.columns = {"sequence", "kbps"};
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (std::ranges::any_of(encodes, [&key](const RateTable::Encode& encode) { return encode.scores.contains(key); })) {
            table.metric_keys.push_back(key);
            table.columns.push_back(key);
        }
    }
    table.encodes = std::move(encodes);
    return table;
}

}  // namespace

RateTable read_rate_file(std::string_view text, const std::string& name, const std::string& stat) {
    std::string_view rest = text;
    if (rest.starts_with(utf8_bom)) {
        rest.remove_prefix(3);
    }
    const std::size_t first = rest.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos || rest[first] != '{') {
        if (stat != "score") {
            throw std::runtime_error(name + ": a CSV file has one score per metric, not its " + stat +
                                     ": give a results JSON file or run files");
        }
        return read_rate_table(text, name);
    }
    std::vector<RateTable::Encode> encodes;
    try {
        // Parse once (long run files can be megabytes of per-frame scores),
        // normalizing lone surrogates just like run_from_text().
        const nlohmann::json document = nlohmann::json::parse(python_json_readable(std::string(rest)));
        std::vector<const nlohmann::json*> documents;
        if (const auto batch = document.find("batch"); batch != document.end() && batch->is_array()) {
            for (const nlohmann::json& each : *batch) {
                documents.push_back(&each);  // unreadable references have no "videos" array and are skipped below
            }
        } else if (document.contains("videos")) {
            documents.push_back(&document);
        }
        if (!documents.empty()) {
            for (const nlohmann::json* each : documents) {
                const auto videos = each->find("videos");
                if (videos == each->end() || !videos->is_array()) {
                    continue;
                }
                for (const nlohmann::json& video : *videos) {
                    if (std::optional<RateTable::Encode> encode = document_encode(video, stat)) {
                        encodes.push_back(std::move(*encode));
                    }
                }
            }
        } else {
            // Single-video run file.
            const std::pair<ComparisonResult, std::string> run = run_from_json(document);
            if (const RateRefusal refusal = rate_refusal(run.first); refusal != RateRefusal::none) {
                // Report the same refusal reason as `compare --scores-csv` and the BD-rate tab.
                throw std::runtime_error(name + ": " + platform::path_text(run.first.distorted.filename()) +
                                         " not used: " + rate_refusal_reason(refusal));
            }
            if (std::optional<RateTable::Encode> encode = rate_encode(run.first)) {
                if (stat != "score") {
                    for (auto& [key, score] : encode->scores) {
                        const std::optional<nlohmann::ordered_json> summary = metric_summary(run.first, key);
                        score = summary && summary->contains(stat) ? summary_number(summary->at(stat)) : std::nullopt;
                    }
                }
                encodes.push_back(std::move(*encode));
            }
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(name + ": not JSON this app reads: " + error.what());
    } catch (const RunFileError& error) {
        throw std::runtime_error(name + ": " + error.what());
    }
    if (encodes.empty()) {
        throw std::runtime_error(name + ": no video with scores of the whole file and its bitrate");
    }
    return table_of_encodes(std::move(encodes));
}

std::string rate_table_csv(const RateTable& table) {
    const auto cell_of = [](const RateTable::Encode& encode, const std::string& column) {
        if (column == "sequence") {
            return encode.sequence;
        }
        if (column == "kbps") {
            return python_repr(encode.kbps);
        }
        if (const auto score = encode.scores.find(column); score != encode.scores.end()) {
            return score->second ? python_repr(*score->second) : std::string();
        }
        const auto cell = encode.text.find(column);
        return cell != encode.text.end() ? cell->second : std::string();
    };
    // Omit UTF-8 BOM: this CSV is consumed by scripts and `bdrate`, where a BOM
    // corrupts the first header column name.
    std::string text = csv_line(table.columns);
    for (const RateTable::Encode& encode : table.encodes) {
        std::vector<std::string> cells;
        for (const std::string& column : table.columns) {
            cells.push_back(cell_of(encode, column));
        }
        text += csv_line(cells);
    }
    return text;
}

std::optional<RateTable::Encode> rate_encode(const ComparisonResult& result) {
    const long long bits_per_second = rate_of_scores(result);
    if (bits_per_second <= 0) {
        return std::nullopt;
    }
    RateTable::Encode encode;
    encode.sequence = platform::path_text(result.source.stem());
    encode.reference = platform::path_text(result.source);
    encode.kbps = static_cast<double>(bits_per_second) / 1000;
    // Per-range bitrates are computed from video packets only, so skip whole-file warning.
    if (result.distorted_info.bit_rate_whole_file && !scored_test_frames(result)) {
        encode.whole_file_video = platform::path_text(result.distorted.filename());
    }
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (const FrameMetricResult* frames = result.metric_results.frame(key)) {
            encode.scores[key] = frames->aggregate();
        } else if (const SequenceMetricResult* whole = result.metric_results.sequence(key)) {
            encode.scores[key] = whole->score;
        }
    }
    return encode;
}

std::vector<std::string> whole_file_rate_warnings(const RateTable& table) {
    std::vector<std::string> warnings;
    for (const RateTable::Encode& encode : table.encodes) {
        if (!encode.whole_file_video.empty()) {
            warnings.push_back(encode.whole_file_video + ": its bitrate is the whole file's, soundtrack included");
        }
    }
    return warnings;
}

}  // namespace vml

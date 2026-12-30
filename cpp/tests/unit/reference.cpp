#include "reference.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "vml/platform/system.h"

namespace vml::test {

namespace {

using Json = nlohmann::json;

// A lookup column uses list indices for small sets and names for filter chains.
// All other cells are literal values.
Json expand_rows(Json& table) {
    const auto columns = table.at("$columns").get<std::vector<std::string>>();
    const Json& lookup = table.at("lookup");
    const bool command = lookup.contains("inputs");
    // Expand in place to keep both the order of a list and the keys of a named set of rows.
    Json& rows = table.at("rows");
    if (!rows.is_array() && !rows.is_object()) throw std::runtime_error("invalid reference rows");
    for (Json& row : rows) {
        if (!row.is_array() || row.size() != columns.size()) throw std::runtime_error("wrong reference row width");
        Json item = Json::object();
        for (std::size_t i = 0; i < columns.size(); ++i) {
            const auto& key = columns[i];
            if (item.contains(key)) throw std::runtime_error("repeated reference column: " + key);
            const auto values = lookup.find(key);
            if (values == lookup.end()) {
                item[key] = std::move(row[i]);
            } else if (values->is_object()) {
                item[key] = values->at(row[i].get_ref<const std::string&>());
            } else {
                if (!row[i].is_number_unsigned()) throw std::runtime_error("bad reference index for " + key);
                item[key] = values->at(row[i].get<std::size_t>());
            }
        }
        // Many FFmpeg commands share the same arguments either side of the graph.
        if (command) {
            auto& args = item.at("inputs");
            // Playback uses a single graph. Scoring shares literal filter chains across cases.
            if (item.contains("video_filters")) {
                auto& graph = item.at("video_filters").get_ref<std::string&>();
                graph += ';';
                graph += item.at("metric_filters").get_ref<const std::string&>();
                args.push_back(std::move(graph));
                item.erase("video_filters");
                item.erase("metric_filters");
            } else {
                args.push_back(std::move(item.at("graph")));
            }
            const auto& outputs = item.at("outputs");
            args.insert(args.end(), outputs.begin(), outputs.end());
            item["command"] = std::move(args);
            for (const char* part : {"inputs", "graph", "outputs"}) item.erase(part);
        }
        row = std::move(item);
    }
    return std::move(rows);
}

VideoInfo video_from(const nlohmann::json& data) {
    VideoInfo info;
    info.path = platform::path_from_text(data.at("path").get<std::string>());
    info.width = data.at("width");
    info.height = data.at("height");
    info.fps = test::reference_number(data.at("fps"));
    info.duration = test::reference_number(data.at("duration"));
    info.nb_frames = data.at("nb_frames");
    info.codec_name = data.at("codec_name");
    info.sar = data.at("sar");
    info.pix_fmt = data.at("pix_fmt");
    info.bit_rate = data.at("bit_rate");
    info.bit_rate_whole_file = data.at("bit_rate_whole_file");
    info.nominal_fps = test::reference_number(data.at("nominal_fps"));
    info.average_fps = test::reference_number(data.at("average_fps"));
    info.color_range = data.at("color_range");
    info.color_space = data.at("color_space");
    info.color_transfer = data.at("color_transfer");
    info.color_primaries = data.at("color_primaries");
    info.chroma_location = data.at("chroma_location");
    return info;
}

}  // namespace

static const Json& checked_array(const Json& items, const char* section, std::size_t count) {
    if (!items.is_array() || items.size() != count) {
        throw std::runtime_error(std::string(section) + ": expected an array of " + std::to_string(count) +
                                 " rows, got " + items.type_name() + " of size " + std::to_string(items.size()));
    }
    return items;
}

const Json& rows(const Json& reference, const char* section, std::size_t count) {
    return checked_array(reference.at(section), section, count);
}

Json detail::load_rows(const char* file, std::size_t count) {
    auto data = load_reference(file);
    checked_array(data, file, count);
    return data;
}

std::optional<std::string> optional_text(const Json& value) {
    return value.is_null() ? std::nullopt : std::optional(value.get<std::string>());
}

nlohmann::json load_reference(std::string_view file_name) {
    const std::string path = std::string(VML_REFERENCE_DIR) + "/" + std::string(file_name);
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot open " + path);
    }
    Json reference = Json::parse(file);
    for (auto& section : reference) {
        if (section.contains("$columns")) section = expand_rows(section);
    }
    return reference;
}

double reference_number(const Json& text) {
    const auto& token = text.get_ref<const std::string&>();
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(token.c_str(), &end);
    // A valid subnormal may also set ERANGE. Reject a nonzero literal rounded all the way to zero.
    if (token.empty() || end != token.c_str() + token.size() || (errno == ERANGE && value == 0) ||
        (!std::isfinite(value) && token != "inf" && token != "-inf" && token != "nan")) {
        throw std::invalid_argument("Invalid reference number: " + text.dump());
    }
    return value;
}

std::optional<double> optional_number(const Json& text) {
    if (text.is_null()) return std::nullopt;
    return reference_number(text);
}

template<class T>
static std::vector<T> numbers_from(const Json& list) {
    const auto& items = list.get_ref<const Json::array_t&>();
    std::vector<T> values;
    values.reserve(items.size());
    for (const auto& item : items) values.push_back(static_cast<T>(reference_number(item)));
    return values;
}

std::vector<double> reference_numbers(const Json& list) { return numbers_from<double>(list); }

std::vector<float> floats_from(const Json& list) { return numbers_from<float>(list); }

bool same_number(double expected, double actual) {
    if (std::isnan(expected) || std::isnan(actual)) {
        return std::isnan(expected) && std::isnan(actual);
    }
    if (expected == actual) {
        return true;
    }
#ifdef _WIN32
    return false;
#else
    if (std::isinf(expected) || std::isinf(actual)) {
        return false;
    }
    return std::abs(expected - actual) <= 1e-12 * std::max(std::abs(expected), std::abs(actual));
#endif
}

MetricProvenance provenance_from(const nlohmann::json& data) {
    MetricProvenance provenance{data.at("implementation"), data.at("implementation_version"),
                                data.at("compute_backend"), data.at("implementation_compatibility_id"), {}};
    for (auto item = data.at("parameters").begin(); item != data.at("parameters").end(); ++item) {
        provenance.parameters[item.key()] = item.value().dump();
    }
    return provenance;
}

ScaleDirection reference_direction(const Json& value) {
    if (value == "source_to_distorted") return ScaleDirection::source_to_distorted;
    if (value == "distorted_to_source") return ScaleDirection::distorted_to_source;
    throw std::runtime_error("Unknown reference scale_direction: " + value.dump());
}

std::optional<CropBox> crop_from(const nlohmann::json& data) {
    if (data.is_null()) {
        return std::nullopt;
    }
    const auto fits = [](const Json& value) {
        if (value.is_number_unsigned()) return std::in_range<int>(value.get<Json::number_unsigned_t>());
        return value.is_number_integer() && std::in_range<int>(value.get<Json::number_integer_t>());
    };
    if (!data.is_array() || data.size() != 4 || !std::ranges::all_of(data, fits)) {
        throw std::runtime_error("Expected four integers in reference crop box: " + data.dump());
    }
    return CropBox{data[0], data[1], data[2], data[3]};
}

ComparisonResult result_from(const nlohmann::json& data) {
    ComparisonResult result;
    result.source = platform::path_from_text(data.at("source").get<std::string>());
    result.distorted = platform::path_from_text(data.at("distorted").get<std::string>());
    result.fps = test::reference_number(data.at("fps"));
    result.model = data.at("model");
    result.source_crop = crop_from(data.at("source_crop"));
    result.distorted_crop = crop_from(data.at("distorted_crop"));
    result.source_info = video_from(data.at("source_info"));
    result.distorted_info = video_from(data.at("distorted_info"));
    result.scale_direction = reference_direction(data.at("scale_direction"));
    result.scale_algorithm = data.at("scale_algorithm");
    result.compared_frame_count = data.at("compared_frame_count");
    result.model_choice = optional_text(data.at("model_choice"));
    result.model_v1 = data.at("model_v1");
    result.model_choice_v1 = optional_text(data.at("model_choice_v1"));
    if (const nlohmann::json& target = data.at("resample_target"); !target.is_null()) {
        result.resample_target = ResampleTarget{target.at("width"), target.at("label")};
    }
    for (const nlohmann::json& metric : data.at("metrics")) {
        const std::string key = metric.at("key");
        if (metric.at("kind") == "sequence") {
            SequenceMetricResult sequence{key, test::reference_number(metric.at("score")),
                                          provenance_from(metric.at("provenance")), {}, {}, {}};
            if (metric.contains("values")) {
                sequence.frame = metric.at("frame").get<std::vector<int>>();
                sequence.time = test::reference_numbers(metric.at("time"));
                sequence.values = floats_from(metric.at("values"));
            }
            result.metric_results.add(sequence);
        } else {
            result.metric_results.add(FrameMetricResult{key, metric.at("frame").get<std::vector<int>>(),
                                                        test::reference_numbers(metric.at("time")),
                                                        floats_from(metric.at("values")),
                                                        provenance_from(metric.at("provenance"))});
        }
    }
    return result;
}

}  // namespace vml::test

#include "vml/vmaf_v1_model_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/platform/this_process.h"
#include "vml/python_text.h"

namespace vml {

using namespace v1_parts;

namespace v1_parts {

// Formats a JSON option value as expected by libvmaf's option parser.
std::string option_text(const Options& value) {
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_number_float()) {
        return python_repr(value.get<double>());
    }
    return value.dump();
}

// Parses a JSON option value as a double (matching Python's float()).
double option_number(const Options& value) {
    if (value.is_boolean()) {
        return value.get<bool>() ? 1.0 : 0.0;
    }
    if (value.is_number()) {
        return value.get<double>();
    }
    if (value.is_string()) {
        if (const std::optional<double> number = python_float(value.get<std::string>())) {
            return *number;
        }
    }
    throw VmafV1Error("the model's option " + value.dump() + " is not a number");
}

// Returns options[key] if present, otherwise `fallback`.
Options option_or(const Options& options, const char* key, const Options& fallback) {
    return options.contains(key) ? options.at(key) : fallback;
}

// Reads a VMAF v1 model's four feature option dicts; throws VmafV1Error if it is not a v1 model.
ModelOptions model_options(const std::filesystem::path& model) {
    const std::string name = platform::path_text(model.filename());
    ModelOptions options;
    try {
        std::ifstream file(model, std::ios::binary);
        if (!file) {
            throw std::runtime_error("it cannot be read");
        }
        const nlohmann::ordered_json data = nlohmann::ordered_json::parse(file);
        const nlohmann::ordered_json& names = data.at("model_dict").at("feature_names");
        const nlohmann::ordered_json& settings = data.at("model_dict").at("feature_opts_dicts");
        if (names.size() != settings.size()) {
            throw std::runtime_error("it has " + std::to_string(names.size()) + " features and " +
                                     std::to_string(settings.size()) + " sets of options");
        }
        for (std::size_t i = 0; i < names.size(); ++i) {
            options[names[i].get<std::string>()] = settings[i];
        }
    } catch (const std::exception& error) {
        throw VmafV1Error(name + " is not a VMAF model file: " + error.what());
    }
    const std::set<std::string> wanted{v1_adm3, v1_motion3, v1_cambi, v1_speed};
    std::set<std::string> found;
    for (const auto& [feature, settings] : options) {
        found.insert(feature);
    }
    if (found != wanted) {
        throw VmafV1Error(name + " is not a VMAF v1 model");
    }
    return options;
}

// SpEED needs five 16-sample blocks after rounding the scaled chroma size.
// Keep the extractor's rounding order even at fractional scale factors.
static std::optional<int> minimum_speed_dimension(const Options& speed) {
    if (speed.contains("ps") && speed.contains("speed_prescale")) return std::nullopt;
    double scale;
    try {
        scale = option_number(option_or(speed, "speed_prescale", option_or(speed, "ps", 1.0)));
    } catch (const VmafV1Error&) {
        return std::nullopt;
    }
    if (!std::isfinite(scale) || scale <= 0) return std::nullopt;
    const auto fits = [scale](int chroma) { return chroma * scale + 0.5 >= 80; };
    // A custom model can specify a scale so small that no int-sized picture fits.
    int low = 1;
    int high = std::numeric_limits<int>::max() / 2;
    if (!fits(high)) return std::nullopt;
    while (low < high) {
        const int mid = low + (high - low) / 2;
        if (fits(mid)) high = mid;
        else low = mid + 1;
    }
    return 2 * low;
}

bool speed_too_small(const Options& speed, int width, int height) {
    const auto least = minimum_speed_dimension(speed);
    return !least || std::min(width, height) < *least;
}

}  // namespace v1_parts

namespace {

bool environment_set(const char* name) { return !platform::environment_variable(name).value_or("").empty(); }

}  // namespace

namespace v1_parts {

// Packs CAMBI model options into vv_v1_cambi's 9-element array, or returns nullopt if any
// option isn't supported on GPU (e.g., full_ref, heatmaps, enc_/src_ sizes, non-2 max_log_contrast).
std::optional<std::array<double, 9>> cambi_gpu_options(const Options& options) {
    // Defaults matching libvmaf's cambi.c.
    static const Options defaults{{"cambi_high_res_speedup", 0},  {"cambi_vis_lum_threshold", 0.0},
                                  {"cambi_max_val", 1000.0},      {"topk", 0.6},
                                  {"cambi_topk", 0.6},            {"window_size", 65},
                                  {"tvi_threshold", 0.019},       {"max_log_contrast", 2},
                                  {"eotf", "bt1886"},             {"cambi_eotf", "bt1886"}};
    Options o = defaults;
    for (const auto& [key, value] : options.items()) {
        if (!defaults.contains(key)) {
            return std::nullopt;
        }
        o[key] = value;
    }
    // Match cambi.c precedence: non-default `topk` beats `cambi_topk`; non-default `cambi_eotf` beats `eotf`.
    const double topk =
        option_number(o["topk"]) != 0.6 ? option_number(o["topk"]) : option_number(o["cambi_topk"]);
    const std::string eotf =
        option_text(o["cambi_eotf"]) != "bt1886" ? option_text(o["cambi_eotf"]) : option_text(o["eotf"]);
    if ((eotf != "bt1886" && eotf != "pq") || static_cast<long long>(option_number(o["max_log_contrast"])) != 2) {
        return std::nullopt;
    }
    const double test_flags = (environment_set("VMAF_FAST_TEST_CAMBI_POOL_ON_CPU") ? 1.0 : 0.0) +
                              (environment_set("VMAF_FAST_TEST_CAMBI_BRUTE_FORCE") ? 2.0 : 0.0);
    return std::array<double, 9>{option_number(o["cambi_high_res_speedup"]),
                                 option_number(o["cambi_vis_lum_threshold"]),
                                 option_number(o["cambi_max_val"]),
                                 topk,
                                 option_number(o["window_size"]),
                                 option_number(o["tvi_threshold"]),
                                 option_number(o["max_log_contrast"]),
                                 eotf == "bt1886" ? 0.0 : 1.0,
                                 test_flags};
}

// Packs SpEED model options into vv_v1_speed's 7-element array, or returns nullopt on unsupported options.
std::optional<std::array<double, 7>> speed_gpu_options(const Options& options) {
    // Defaults and short aliases matching libvmaf's speed.c.
    static const Options defaults{{"speed_kernelscale", 1.0}, {"speed_prescale", 1.0},
                                  {"speed_prescale_method", "nearest"}, {"speed_sigma_nn", 0.29},
                                  {"speed_nn_floor", 0.0}, {"speed_weight_var_mode", 0},
                                  {"speed_max_val", 1000.0}};
    static const std::map<std::string, std::string, std::less<>> aliases{
        {"ks", "speed_kernelscale"}, {"ps", "speed_prescale"}, {"psm", "speed_prescale_method"},
        {"snn", "speed_sigma_nn"},   {"nnf", "speed_nn_floor"}, {"wvm", "speed_weight_var_mode"},
        {"mxv", "speed_max_val"}};
    Options named = Options::object();
    for (const auto& [key, value] : options.items()) {
        const auto alias = aliases.find(key);
        named[alias == aliases.end() ? key : alias->second] = value;
    }
    if (named.size() != options.size()) {
        return std::nullopt;  // Reject duplicate option given under both full and alias names.
    }
    Options o = defaults;
    for (const auto& [key, value] : named.items()) {
        if (!defaults.contains(key)) {
            return std::nullopt;
        }
        o[key] = value;
    }
    // Parse via text to match libvmaf's string-based option parser.
    const auto number = [&o](const char* key) {
        const std::optional<double> parsed = python_float(option_text(o[key]));
        if (!parsed) {
            throw VmafV1Error(std::string("the model's ") + key + " is not a number");
        }
        return *parsed;
    };
    return std::array<double, 7>{number("speed_kernelscale"),
                                 number("speed_prescale"),
                                 option_text(o["speed_prescale_method"]) == "bilinear" ? 1.0 : 0.0,
                                 number("speed_sigma_nn"),
                                 number("speed_nn_floor"),
                                 std::trunc(number("speed_weight_var_mode")),
                                 number("speed_max_val")};
}

}  // namespace v1_parts

std::optional<std::array<double, 9>> cambi_gpu_values(const std::vector<std::pair<std::string, std::string>>& options) {
    Options given = Options::object();
    for (const auto& [key, value] : options) {
        given[key] = value;
    }
    return cambi_gpu_options(given);
}

std::optional<std::string> vmaf_v1_size_refusal(const std::string& model, int width, int height) {
    const std::optional<std::string_view> file = model_file_of(model);
    if (!file) {
        return std::nullopt;
    }
    Options speed;
    try {
        speed = model_options(platform::path_from_text(*file)).at(v1_speed);
    } catch (const VmafV1Error&) {
        return std::nullopt;  // Not a VMAF v1 model; reported later when loading the model.
    }
    const auto least = minimum_speed_dimension(speed);
    if (!least) return "VMAF v1 cannot score with this model's invalid SpEED prescale";
    if (std::min(width, height) >= *least) return std::nullopt;
    return "VMAF v1 cannot score a " + std::to_string(width) + "x" + std::to_string(height) +
           " picture: with this model its SpEED feature needs at least " + std::to_string(*least) +
           " pixels in width and height";
}

}  // namespace vml

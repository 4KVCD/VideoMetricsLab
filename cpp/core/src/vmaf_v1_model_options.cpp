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

// An option's value as libvmaf's option parser reads it (the Python app's
// _text): Python's str() of it, with true and false as libvmaf takes them.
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

// A number among the options, as Python's float() reads it.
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

// An option's value, or `fallback` when the model does not set it.
Options option_or(const Options& options, const char* key, const Options& fallback) {
    return options.contains(key) ? options.at(key) : fallback;
}

// A model's four features and their options. Throws VmafV1Error unless they
// are VMAF v1's.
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

// Whether SpEED has no block to score at this size, with SpEED's options:
// SpEED works on the chroma planes, scaled by the model's speed_prescale and
// then down by 16, in blocks of 5. On a video too small for one block,
// libvmaf reports the problem and then reads past its buffers, on the CPU
// as well as here, so such a video is refused.
bool speed_too_small(const Options& speed, int width, int height) {
    const double prescale = option_number(option_or(speed, "speed_prescale", 1.0));
    const auto blocks = [prescale](int size) {
        return static_cast<long long>(static_cast<double>(size / 2) * prescale + 0.5) >> 4;
    };
    return std::min(blocks(width), blocks(height)) < 5;
}

}  // namespace v1_parts

namespace {

bool environment_set(const char* name) { return !platform::environment_variable(name).value_or("").empty(); }

}  // namespace

namespace v1_parts {

// vv_v1_cambi's nine numbers for the model's CAMBI options, or nothing when
// the model sets an option the GPU does not support (full_ref, heatmaps,
// the enc_* and src_* sizes, another max_log_contrast or EOTF): libvmaf
// then calculates CAMBI.
std::optional<std::array<double, 9>> cambi_gpu_options(const Options& options) {
    // cambi.c's defaults.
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
    // As cambi.c chooses: topk if it is not the default, else cambi_topk;
    // and cambi_eotf if it is not the default, else eotf.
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

// vv_v1_speed's seven numbers for the model's SpEED options, or nothing when
// the model sets an option the GPU does not support: libvmaf then
// calculates SpEED.
std::optional<std::array<double, 7>> speed_gpu_options(const Options& options) {
    // speed.c's defaults, and the short names libvmaf also accepts.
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
        return std::nullopt;  // a setting given under both of its names
    }
    Options o = defaults;
    for (const auto& [key, value] : named.items()) {
        if (!defaults.contains(key)) {
            return std::nullopt;
        }
        o[key] = value;
    }
    // As libvmaf parses the option's text.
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
        return std::nullopt;  // not a VMAF v1 model: the run reports that where it loads it
    }
    if (!speed_too_small(speed, width, height)) {
        return std::nullopt;
    }
    // The smallest width and height with a block, as speed_too_small counts them (an even size: 4:2:0).
    int least = 2;
    while (speed_too_small(speed, least, least)) {
        least += 2;
    }
    return "VMAF v1 cannot score a " + std::to_string(width) + "x" + std::to_string(height) +
           " picture: with this model its SpEED feature needs at least " + std::to_string(least) +
           " pixels in width and height";
}

}  // namespace vml

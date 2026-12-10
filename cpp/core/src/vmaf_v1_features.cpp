#include "vml/vmaf_v1_features.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_scorer.h"
#include "vml/platform/paths.h"
#include "vml/temp_files.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_check.h"
#include "vml/vmaf_v1_model_options.h"

namespace vml {

using namespace v1_parts;

namespace {

// The features libvmaf's CPU extractors calculate when the GPU does not:
// each with its extractor, and the start of the name libvmaf gives its
// score.
struct CpuExtractor {
    const char* feature;
    const char* extractor;
    const char* prefix;
};
constexpr std::array<CpuExtractor, 2> cpu_extractors{{{v1_cambi, "cambi", "cambi"},
                                                      {v1_speed, "speed_chroma", "speed_chroma_uv"}}};
// The features the GPU always calculates, with the start of their names.
constexpr std::array<std::pair<const char*, const char*>, 2> gpu_features{
    {{v1_adm3, "integer_adm3"}, {v1_motion3, "integer_motion3"}}};

}  // namespace

namespace v1_parts {

// Starts libvmaf's CPU extractors, with the model's options, for the
// features the GPU does not calculate (`on_gpu`).
void use_cpu_features(const Libvmaf& library, VmafContext* context, const ModelOptions& options,
                      const std::set<std::string>& on_gpu) {
    for (const CpuExtractor& wanted : cpu_extractors) {
        if (on_gpu.contains(wanted.feature)) {
            continue;
        }
        VmafFeatureDictionary* dictionary = nullptr;
        for (const auto& [key, value] : options.at(wanted.feature).items()) {
            if (library.feature_dictionary_set(&dictionary, key.c_str(), option_text(value).c_str()) != 0) {
                library.feature_dictionary_free(&dictionary);
                throw LibvmafError("Setting " + key + " failed");
            }
        }
        // libvmaf takes the dictionary.
        check_libvmaf(library.use_feature(context, wanted.extractor, dictionary),
                      std::string("Starting ") + wanted.extractor);
    }
}

}  // namespace v1_parts

namespace {

// Scores three small grey frame pairs with a context: 8-bit, untagged, or,
// with `target` (a model's conversion target), pictures already in it,
// which libvmaf takes as they are (an untagged picture it would refuse to
// convert).
void score_probe_pictures(const Libvmaf& library, VmafContext* context,
                          const std::optional<VmafPictureConvertTarget>& target) {
    const VmafPixelFormat format = target ? target->pix_fmt : VMAF_PIX_FMT_YUV420P;
    const unsigned bits = target ? target->bpc : 8;
    const unsigned width = target ? target->w : v1_probe_width;
    const unsigned height = target ? target->h : v1_probe_height;
    for (unsigned index = 0; index < 3; ++index) {
        std::array<VmafPicture, 2> pictures{};
        for (std::size_t made = 0; made < pictures.size(); ++made) {
            VmafPicture& picture = pictures[made];
            if (const int error = library.picture_alloc(&picture, format, bits, width, height); error != 0) {
                for (std::size_t given = 0; given < made; ++given) {
                    library.picture_unref(&pictures[given]);
                }
                check_libvmaf(error, "Allocating a picture");
            }
            if (target) {
                picture.color = target->color;
            }
            for (int plane = 0; plane < 3; ++plane) {
                // A grey of 100 + index in 8 bits (the chroma's middle beyond 8 bits).
                const unsigned value = bits == 8     ? 100 + index
                                       : plane == 0 ? (100 + index) << (bits - 8)
                                                    : 1u << (bits - 1);
                for (unsigned row = 0; row < picture.h[plane]; ++row) {
                    auto* line = static_cast<std::uint8_t*>(picture.data[plane]) +
                                 static_cast<std::size_t>(row) * picture.stride[plane];
                    if (bits == 8) {
                        std::memset(line, static_cast<int>(value), picture.w[plane]);
                    } else {
                        std::fill_n(reinterpret_cast<std::uint16_t*>(line), picture.w[plane],
                                    static_cast<std::uint16_t>(value));
                    }
                }
            }
        }
        check_libvmaf(library.read_pictures(context, &pictures[0], &pictures[1], index), "Scoring a probe frame");
    }
    check_libvmaf(library.read_pictures(context, nullptr, nullptr, 0), "Finishing the probe");
}

// The names of the features a context has scores for. libvmaf has no call
// that lists them, so they are read from its JSON output.
std::vector<std::string> output_names(const Libvmaf& library, VmafContext* context) {
    // Made first, so that its short name can be found (libvmaf_path).
    const TempFile listing = TempFile::make<LibvmafError>(std::filesystem::temp_directory_path(), "vml-vmaf-v1-",
                                                          ".json", "A file for libvmaf's feature list could not be made.");
    const std::filesystem::path& file = listing.path();
    check_libvmaf(library.write_output(context, libvmaf_path(file).c_str(), VMAF_OUTPUT_FORMAT_JSON),
                  "Listing features");
    std::ifstream written(file, std::ios::binary);
    const nlohmann::json output = nlohmann::json::parse(written);
    std::vector<std::string> names;
    for (const auto& [name, value] : output.at("frames").back().at("metrics").items()) {
        names.push_back(name);
    }
    return names;
}

// What libvmaf converts the probe's pictures to with `model`: nothing, or,
// for a model with a conversion target (HDR VMAF's), that target at the size
// it gives the probe's.
std::optional<VmafPictureConvertTarget> probe_target(const std::filesystem::path& model) {
    bool converts = false;
    try {
        std::ifstream file(model, std::ios::binary);
        converts = nlohmann::json::parse(file).at("model_dict").contains("conversion_target");
    } catch (const std::exception&) {
        return std::nullopt;  // model_options says what is wrong with the file
    }
    if (!converts) {
        return std::nullopt;
    }
    return hdr_targets(v1_probe_width, v1_probe_height, v1_probe_width, v1_probe_height, hdr_model_target(model))[0];
}

}  // namespace

namespace v1_parts {

// libvmaf builds both names from the options, so they are found by running
// it on three small frames, once per model.
const FeatureNames& feature_names(const std::filesystem::path& model) {
    static std::mutex mutex;
    static std::map<std::string, FeatureNames> found;
    std::error_code error;
    const std::string key =
        platform::path_text(std::filesystem::weakly_canonical(std::filesystem::absolute(model, error), error));
    {
        const std::lock_guard lock(mutex);
        if (const auto known = found.find(key); known != found.end()) {
            return known->second;
        }
    }
    const Libvmaf& library = libvmaf();
    const ModelOptions options = model_options(model);
    const std::optional<VmafPictureConvertTarget> target = probe_target(model);
    FeatureNames names;
    for (const bool with_model : {true, false}) {
        std::vector<std::string> listed;
        {
            LibvmafHandles handles(library);
            handles.start(0, 1);
            if (with_model) {
                handles.load_model(model);
                check_libvmaf(library.use_features_from_model(handles.context, handles.model), "Setting up the model");
            } else {
                use_cpu_features(library, handles.context, options, {});
            }
            // Without the model, no conversion: the 8-bit pictures.
            score_probe_pictures(library, handles.context, with_model ? target : std::nullopt);
            listed = output_names(library, handles.context);
        }
        std::vector<std::pair<const char*, const char*>> wanted;
        if (with_model) {
            wanted.assign(gpu_features.begin(), gpu_features.end());
        }
        for (const CpuExtractor& extractor : cpu_extractors) {
            wanted.emplace_back(extractor.feature, extractor.prefix);
        }
        std::map<std::string, std::string>& named = with_model ? names.model : names.cpu;
        for (const auto& [feature, prefix] : wanted) {
            const std::string start(prefix);
            std::vector<std::string> matches;
            for (const std::string& name : listed) {
                if (name == start || name.starts_with(start + "_")) {
                    matches.push_back(name);
                }
            }
            if (matches.size() != 1) {
                std::string shown;
                for (const std::string& name : matches.empty() ? listed : matches) {
                    shown += (shown.empty() ? "" : ", ") + name;
                }
                throw VmafV1Error(std::string("libvmaf names ") + feature +
                                  " in a way this build does not know: " + shown);
            }
            named[feature] = matches.front();
        }
    }
    const std::lock_guard lock(mutex);
    return found.emplace(key, std::move(names)).first->second;
}

}  // namespace v1_parts

std::vector<double> predict_v1(const std::filesystem::path& model, const V1Features& features) {
    std::vector<FeatureValues> given;
    for (const auto& [feature, name] : feature_names(model).model) {
        const auto values = features.values.find(feature);
        if (values == features.values.end()) {
            throw VmafV1Error("no values of " + feature);
        }
        given.emplace_back(name, values->second);
    }
    return predict_model_file_scores(model, features.frames, given);
}

V1Reference v1_cpu_reference(const std::filesystem::path& model, int width, int height, int bit_depth,
                             const std::vector<std::vector<std::uint8_t>>& reference,
                             const std::vector<std::vector<std::uint8_t>>& distorted, int n_subsample, int threads) {
    if (reference.size() != distorted.size()) {
        throw std::invalid_argument("as many reference frames as distorted ones are needed");
    }
    const Libvmaf& library = libvmaf();
    const FeatureNames& names = feature_names(model);
    LibvmafHandles handles(library);
    handles.start(threads, n_subsample);
    handles.load_model(model);
    check_libvmaf(library.use_features_from_model(handles.context, handles.model), "Setting up the model");
    const VmafPictureConfiguration pool{
        {static_cast<unsigned>(width), static_cast<unsigned>(height), static_cast<unsigned>(bit_depth),
         VMAF_PIX_FMT_YUV420P},
        static_cast<unsigned>(2 * (std::max(1, threads) + 2))};
    check_libvmaf(library.preallocate_pictures(handles.context, pool), "Allocating pictures");
    const PackedFrame packed(width, height, bit_depth);
    const std::size_t sample = bytes_per_sample(bit_depth);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        std::array<VmafPicture, 2> pictures{};
        const std::array<const std::vector<std::uint8_t>*, 2> frames{&reference[index], &distorted[index]};
        std::size_t taken = 0;
        try {
            for (; taken < 2; ++taken) {
                check_libvmaf(library.fetch_preallocated_picture(handles.context, &pictures[taken]),
                              "Taking a picture");
            }
            for (std::size_t i = 0; i < 2; ++i) {
                fill_picture(pictures[i], packed.planes(frames[i]->data()), sample, {0, 1, 2});
            }
        } catch (...) {
            // A picture taken and never handed over keeps vmaf_close waiting for it.
            for (std::size_t given = 0; given < taken; ++given) {
                library.picture_unref(&pictures[given]);
            }
            throw;
        }
        check_libvmaf(library.read_pictures(handles.context, &pictures[0], &pictures[1], static_cast<unsigned>(index)),
                      "Scoring frame " + std::to_string(index));
    }
    check_libvmaf(library.read_pictures(handles.context, nullptr, nullptr, 0), "Finishing");
    V1Reference result;
    for (std::size_t frame = 0; frame < reference.size(); frame += static_cast<std::size_t>(std::max(1, n_subsample))) {
        result.features.frames.push_back(static_cast<unsigned>(frame));
    }
    for (const auto& [feature, name] : names.model) {
        std::vector<double>& column = result.features.values[feature];
        for (const unsigned frame : result.features.frames) {
            double value = 0;
            check_libvmaf(library.feature_score_at_index(handles.context, name.c_str(), &value, frame),
                          "Reading frame " + std::to_string(frame));
            column.push_back(value);
        }
    }
    for (const unsigned frame : result.features.frames) {
        double value = 0;
        check_libvmaf(library.score_at_index(handles.context, handles.model, &value, frame),
                      "Predicting frame " + std::to_string(frame));
        result.scores.push_back(to_6_decimals(value));
    }
    return result;
}

}  // namespace vml

#include "vml/libvmaf.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <functional>
#include <optional>
#include <memory>

#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"

#include "vml/app_log.h"

namespace vml {

namespace {

// RAII guard for a libvmaf context and model handle.
struct ContextAndModel {
    const Libvmaf& library;
    VmafContext* context = nullptr;
    VmafModel* model = nullptr;

    ~ContextAndModel() {
        if (model != nullptr) {
            library.model_destroy(model);
        }
        if (context != nullptr) {
            library.close(context);
        }
    }
};

// Predicts per-frame VMAF scores from imported `features` using the model loaded by `load`.
std::vector<double> predict(const std::function<int(VmafModel**, VmafModelConfig*)>& load,
                            const std::string& model_name, const std::vector<unsigned>& frames,
                            const std::vector<FeatureValues>& features) {
    for (const auto& [name, values] : features) {
        if (values.size() != frames.size()) {
            throw std::invalid_argument(name + " has " + std::to_string(values.size()) + " values for " +
                                        std::to_string(frames.size()) + " frames");
        }
    }
    const Libvmaf& library = libvmaf();
    ContextAndModel handles{library};
    const VmafConfiguration configuration{VMAF_LOG_LEVEL_ERROR, 0, 1, 0, 0};
    // vmaf_init() frees the context on error but leaves the out-pointer non-null; only store it on success.
    VmafContext* context = nullptr;
    check_libvmaf(library.init(&context, configuration), "Starting libvmaf");
    handles.context = context;
    // model_load() may allocate and leave `handles.model` non-null even on failure, so RAII must destroy it.
    VmafModelConfig model_config{"vmaf", 0};
    check_libvmaf(load(&handles.model, &model_config), "Loading the " + model_name + " model");
    // Avoid formatting error strings on the hot per-frame path.
    const auto check_frame = [](int error, const char* what, unsigned frame) {
        if (error != 0) {
            check_libvmaf(error, what + std::to_string(frame));
        }
    };
    for (const auto& [name, values] : features) {
        for (std::size_t i = 0; i < frames.size(); ++i) {
            check_frame(library.import_feature_score(handles.context, name.c_str(), values[i], frames[i]),
                        "Giving libvmaf frame ", frames[i]);
        }
    }
    std::vector<double> scores;
    scores.reserve(frames.size());
    for (const unsigned frame : frames) {
        double score = 0.0;
        check_frame(library.score_at_index(handles.context, handles.model, &score, frame), "Predicting frame ",
                    frame);
        if (scores.empty()) {
            app_log::Logger("vml.benchmark").info("First VMAF prediction available");
        }
        scores.push_back(to_6_decimals(score));
    }
    return scores;
}

}  // namespace

void check_libvmaf(int error, const std::string& what) {
    if (error != 0) {
        throw LibvmafError(what + " failed (libvmaf error " + std::to_string(error) + ")");
    }
}

double to_6_decimals(double value) { return python_round(value, 6); }

PooledPair::PooledPair(const Libvmaf& library, VmafContext* context, Fetch fetch)
    : library_(library), context_(context) {
    check_libvmaf(fetch(context_, &reference), "Taking a picture");
    if (const int error = fetch(context_, &distorted); error != 0) {
        library_.picture_unref(&reference);  // Release `reference` since ~PooledPair() will not run if ctor throws.
        check_libvmaf(error, "Taking a picture");
    }
}

PooledPair::~PooledPair() {
    if (held_) {
        library_.picture_unref(&reference);
        library_.picture_unref(&distorted);
    }
}

void PooledPair::share_with(VmafContext* other, unsigned index) {
    // libvmaf takes ownership on submission. Give both contexts independent
    // picture handles, with one shared lifetime for the underlying pool slot.
    const auto share = [&](VmafPicture& original) {
        using Owner = std::shared_ptr<VmafPicture>;
        auto owner = Owner(new VmafPicture{}, [lib = &library_](VmafPicture* p) {
            lib->picture_unref(p);
            delete p;
        });
        *owner = original;
        original = {};
        const auto wrap = [&](VmafPicture& destination) {
            auto cookie = std::make_unique<Owner>(owner);
            VmafPictureWrapped view{};
            view.pix_fmt = owner->pix_fmt;
            view.bpc = owner->bpc;
            view.w = owner->w[0];
            view.h = owner->h[0];
            for (int i = 0; i < 3; ++i) {
                view.data[i] = owner->data[i];
                view.stride[i] = owner->stride[i];
            }
            view.cookie = cookie.get();
            view.release_picture = [](VmafPicture*, void* data) {
                delete static_cast<Owner*>(data);
                return 0;
            };
            VmafPicture wrapped{};
            check_libvmaf(library_.picture_wrap(&wrapped, view), "Sharing picture");
            destination = wrapped;
            cookie.release();
        };
        wrap(original);
        VmafPicture second{};
        wrap(second);
        return second;
    };
    VmafPicture ref = share(reference);
    VmafPicture dist{};
    try {
        dist = share(distorted);
    } catch (...) {
        library_.picture_unref(&ref);
        throw;
    }
    check_libvmaf(library_.read_pictures(other, &ref, &dist, index), "Scoring shared pictures");
}

void PooledPair::score(unsigned index) {
    held_ = false;  // Clear before the call: vmaf_read_pictures() consumes both refs even on failure.
    if (const int error = library_.read_pictures(context_, &reference, &distorted, index); error != 0) {
        check_libvmaf(error, "Scoring frame " + std::to_string(index));  // Format message only on error.
    }
}

LibvmafHandles::~LibvmafHandles() {
    if (model != nullptr) {
        library.model_destroy(model);
    }
    if (context != nullptr) {
        library.close(context);
    }
}

void LibvmafHandles::start(int threads, int n_subsample) {
    const VmafConfiguration configuration{VMAF_LOG_LEVEL_ERROR, static_cast<unsigned>(std::max(0, threads)),
                                          static_cast<unsigned>(std::max(1, n_subsample)), 0, 0};
    // vmaf_init() frees the context on error but leaves the out-pointer non-null; only store it on success.
    VmafContext* made = nullptr;
    check_libvmaf(library.init(&made, configuration), "Starting libvmaf");
    context = made;
}

void LibvmafHandles::load_model(const std::filesystem::path& file) {
    VmafModelConfig config{"vmaf", 0};
    const std::string path = libvmaf_path(file);
    check_libvmaf(library.model_load_from_path(&model, &config, path.c_str()), "Loading the model");
}

void LibvmafHandles::load(std::string_view value) { model = load_vmaf_model(library, value, "vmaf"); }

VmafModel* load_vmaf_model(const Libvmaf& library, std::string_view model, const std::string& name) {
    constexpr std::string_view version_prefix = "version=";
    VmafModelConfig config{name.c_str(), 0};
    VmafModel* loaded = nullptr;
    int error = 0;
    if (const std::optional<std::string_view> file = model_file_of(model)) {
        const std::string path = libvmaf_path(platform::path_from_text(std::string(*file)));
        error = library.model_load_from_path(&loaded, &config, path.c_str());
    } else if (model.starts_with(version_prefix)) {
        const std::string version(model.substr(version_prefix.size()));
        error = library.model_load(&loaded, &config, version.c_str());
    } else {
        throw LibvmafError("libvmaf cannot read the model " + std::string(model));
    }
    if (error != 0) {
        if (loaded != nullptr) {
            library.model_destroy(loaded);  // model_load may leave a handle allocated on error.
        }
        check_libvmaf(error, "Loading the model " + std::string(model));
    }
    return loaded;
}

Libvmaf::Libvmaf(const std::filesystem::path& path)
    : library(path),
      version(library.function<decltype(version)>("vmaf_version")),
      init(library.function<decltype(init)>("vmaf_init")),
      close(library.function<decltype(close)>("vmaf_close")),
      model_load(library.function<decltype(model_load)>("vmaf_model_load")),
      model_destroy(library.function<decltype(model_destroy)>("vmaf_model_destroy")),
      import_feature_score(library.function<decltype(import_feature_score)>("vmaf_import_feature_score")),
      score_at_index(library.function<decltype(score_at_index)>("vmaf_score_at_index")),
      use_feature(library.function<decltype(use_feature)>("vmaf_use_feature")),
      feature_dictionary_set(library.function<decltype(feature_dictionary_set)>("vmaf_feature_dictionary_set")),
      feature_dictionary_free(library.function<decltype(feature_dictionary_free)>("vmaf_feature_dictionary_free")),
      preallocate_pictures(library.function<decltype(preallocate_pictures)>("vmaf_preallocate_pictures")),
      fetch_preallocated_picture(
          library.function<decltype(fetch_preallocated_picture)>("vmaf_fetch_preallocated_picture")),
      picture_unref(library.function<decltype(picture_unref)>("vmaf_picture_unref")),
      picture_wrap(library.function<decltype(picture_wrap)>("vmaf_picture_wrap")),
      read_pictures(library.function<decltype(read_pictures)>("vmaf_read_pictures")),
      feature_score_at_index(library.function<decltype(feature_score_at_index)>("vmaf_feature_score_at_index")),
      model_load_from_path(library.function<decltype(model_load_from_path)>("vmaf_model_load_from_path")),
      use_features_from_model(library.function<decltype(use_features_from_model)>("vmaf_use_features_from_model")),
      write_output(library.function<decltype(write_output)>("vmaf_write_output")),
      picture_alloc(library.function<decltype(picture_alloc)>("vmaf_picture_alloc")),
      set_helper_threads(library.function<decltype(set_helper_threads)>("vmaf_set_helper_threads")) {
    // ABI check: VmafPicture gained its color field alongside vmaf_picture_convert (Netflix/vmaf 0497a0f2).
    // Reject older DLLs whose VmafPicture struct layout would mismatch our headers.
    if (library.find("vmaf_picture_convert") == nullptr) {
        throw LibvmafError(platform::path_text(path) +
                           " is older than the libvmaf-fast VideoMetricsLab was built with (it has no "
                           "vmaf_picture_convert)");
    }
    picture_convert_context_init =
        library.function<decltype(picture_convert_context_init)>("vmaf_picture_convert_context_init");
    picture_convert = library.function<decltype(picture_convert)>("vmaf_picture_convert");
    picture_convert_context_close =
        library.function<decltype(picture_convert_context_close)>("vmaf_picture_convert_context_close");
    picture_convert_gpu_plan =
        reinterpret_cast<decltype(picture_convert_gpu_plan)>(library.find("vmaf_picture_convert_gpu_plan"));
    picture_convert_gpu_plan_free =
        reinterpret_cast<decltype(picture_convert_gpu_plan_free)>(library.find("vmaf_picture_convert_gpu_plan_free"));
    cuda_state_init = reinterpret_cast<decltype(cuda_state_init)>(library.find("vmaf_cuda_state_init"));
    cuda_import_state = reinterpret_cast<decltype(cuda_import_state)>(library.find("vmaf_cuda_import_state"));
    cuda_preallocate_pictures =
        reinterpret_cast<decltype(cuda_preallocate_pictures)>(library.find("vmaf_cuda_preallocate_pictures"));
    cuda_fetch_preallocated_picture = reinterpret_cast<decltype(cuda_fetch_preallocated_picture)>(
        library.find("vmaf_cuda_fetch_preallocated_picture"));
}

std::filesystem::path libvmaf_folder() { return resource_folder() / "tools" / "libvmaf"; }

const Libvmaf& libvmaf() {
    try {
        static const Libvmaf loaded(libvmaf_folder() / platform::shared_library_name("libvmaf"));
        return loaded;
    } catch (const platform::LibraryError& error) {
        throw LibvmafError(error.what());
    }
}

std::string libvmaf_fast_version() {
    static const std::string version = [] {
        try {
            std::ifstream record(libvmaf_folder() / "libvmaf-fast.json", std::ios::binary);
            const nlohmann::json data = nlohmann::json::parse(record);
            const nlohmann::json& named = data.at("version");
            return named.is_string() ? named.get<std::string>() : named.dump();
        } catch (const std::exception&) {
            return std::string("unknown");
        }
    }();
    return version;
}

std::vector<double> predict_scores(const std::string& version, const std::vector<unsigned>& frames,
                                   const std::vector<FeatureValues>& features) {
    const Libvmaf& library = libvmaf();
    return predict(
        [&](VmafModel** model, VmafModelConfig* config) { return library.model_load(model, config, version.c_str()); },
        version, frames, features);
}

std::vector<double> predict_model_file_scores(const std::filesystem::path& model, const std::vector<unsigned>& frames,
                                              const std::vector<FeatureValues>& features) {
    const Libvmaf& library = libvmaf();
    const std::string path = libvmaf_path(model);
    return predict(
        [&](VmafModel** loaded, VmafModelConfig* config) {
            return library.model_load_from_path(loaded, config, path.c_str());
        },
        platform::path_text(model.filename()), frames, features);
}

std::string libvmaf_path(const std::filesystem::path& file) {
    if (std::optional<std::string> path = platform::fopen_path(file)) {
        return *path;
    }
    throw LibvmafError("libvmaf cannot open " + platform::path_text(file) +
                       ": its name has letters outside this PC's code page");
}

}  // namespace vml

#include "vml/model_select.h"

#include <array>
#include <stdexcept>
#include <utility>

#include "vml/platform/system.h"
#include "vml/translatable.h"

namespace vml {

namespace {

// Minimum dimensions treated as 4K for Auto model selection.
constexpr int uhd_width_threshold = 3840;
constexpr int uhd_height_threshold = 2160;

// Bundled model descriptor: stable ID (persisted instead of install-dependent paths), metric key, relative file, and UI label.
struct BuiltinModel {
    std::string_view id;
    std::string_view metric;
    std::string_view file;
    const char* name;
};

// Bundled VMAF v1 and HDR VMAF models in UI dropdown order.
constexpr std::array<BuiltinModel, 16> builtin_models{{
    {"vmaf_v1_3d0h", "vmaf_v1", "vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json", N_("VMAF v1 (1080p / 3H)")},
    {"vmaf_v1_5d0h", "vmaf_v1", "vmaf_v1.0.16/vmaf_v1.0.16_5d0h.json", N_("VMAF v1 (1080p phone / 5H)")},
    {"vmaf_v1_1d5h_2160", "vmaf_v1", "vmaf_v1.0.16/vmaf_v1.0.16_1d5h_2160.json", N_("VMAF v1 (4K / 1.5H)")},
    {"vmaf_v1_3d0h_2160", "vmaf_v1", "vmaf_v1.0.16/vmaf_v1.0.16_3d0h_2160.json", N_("VMAF v1 (4K / 3H, up to 110)")},
    {"vmaf_v1_hfr_3d0h", "vmaf_v1", "vmaf_v1.0.16_hfr/vmaf_v1.0.16_hfr_3d0h.json", N_("VMAF v1 HFR (1080p / 3H)")},
    {"vmaf_v1_hfr_5d0h", "vmaf_v1", "vmaf_v1.0.16_hfr/vmaf_v1.0.16_hfr_5d0h.json",
     N_("VMAF v1 HFR (1080p phone / 5H)")},
    {"vmaf_v1_hfr_1d5h_2160", "vmaf_v1", "vmaf_v1.0.16_hfr/vmaf_v1.0.16_hfr_1d5h_2160.json",
     N_("VMAF v1 HFR (4K / 1.5H)")},
    {"vmaf_v1_hfr_3d0h_2160", "vmaf_v1", "vmaf_v1.0.16_hfr/vmaf_v1.0.16_hfr_3d0h_2160.json",
     N_("VMAF v1 HFR (4K / 3H, up to 110)")},
    {"hdr_vmaf_3d0h", "vmaf_hdr", "hdr_vmaf_v1.1.8/hdr_vmaf_v1.1.8_3d0h.json", N_("HDR VMAF (1080p / 3H)")},
    {"hdr_vmaf_5d0h", "vmaf_hdr", "hdr_vmaf_v1.1.8/hdr_vmaf_v1.1.8_5d0h.json", N_("HDR VMAF (1080p phone / 5H)")},
    {"hdr_vmaf_1d5h_2160", "vmaf_hdr", "hdr_vmaf_v1.1.8/hdr_vmaf_v1.1.8_1d5h_2160.json", N_("HDR VMAF (4K / 1.5H)")},
    {"hdr_vmaf_3d0h_2160", "vmaf_hdr", "hdr_vmaf_v1.1.8/hdr_vmaf_v1.1.8_3d0h_2160.json",
     N_("HDR VMAF (4K / 3H, up to 110)")},
    {"hdr_vmaf_hfr_3d0h", "vmaf_hdr", "hdr_vmaf_v1.1.8_hfr/hdr_vmaf_v1.1.8_hfr_3d0h.json",
     N_("HDR VMAF HFR (1080p / 3H)")},
    {"hdr_vmaf_hfr_5d0h", "vmaf_hdr", "hdr_vmaf_v1.1.8_hfr/hdr_vmaf_v1.1.8_hfr_5d0h.json",
     N_("HDR VMAF HFR (1080p phone / 5H)")},
    {"hdr_vmaf_hfr_1d5h_2160", "vmaf_hdr", "hdr_vmaf_v1.1.8_hfr/hdr_vmaf_v1.1.8_hfr_1d5h_2160.json",
     N_("HDR VMAF HFR (4K / 1.5H)")},
    {"hdr_vmaf_hfr_3d0h_2160", "vmaf_hdr", "hdr_vmaf_v1.1.8_hfr/hdr_vmaf_v1.1.8_hfr_3d0h_2160.json",
     N_("HDR VMAF HFR (4K / 3H, up to 110)")},
}};

constexpr std::string_view builtin_prefix = "__builtin:";

const BuiltinModel* builtin_model(std::string_view model_id) {
    for (const BuiltinModel& model : builtin_models) {
        if (model.id == model_id) {
            return &model;
        }
    }
    return nullptr;
}

const std::string_view* model_file(std::string_view model_id) {
    const BuiltinModel* model = builtin_model(model_id);
    return model != nullptr ? &model->file : nullptr;
}

bool is_uhd(int width, int height) { return width >= uhd_width_threshold || height >= uhd_height_threshold; }

// Prefix identifying a file-based model= option.
constexpr std::string_view model_file_prefix = "path=";

// Expected resource directory for a packaged build (may not exist in dev builds).
const std::filesystem::path& packaged_place() {
#ifdef __APPLE__
    static const std::filesystem::path place =
        platform::executable_path().parent_path().parent_path() / "Resources" / "resources";
#else
    static const std::filesystem::path place = platform::executable_path().parent_path() / "resources";
#endif
    return place;
}

}  // namespace

std::optional<std::filesystem::path> packaged_resource_folder() {
    std::error_code error;
    if (std::filesystem::is_directory(packaged_place() / "models", error)) {
        return packaged_place();
    }
    return std::nullopt;
}

std::optional<std::filesystem::path> repository_resource_folder(std::filesystem::path folder) {
    while (folder.is_absolute()) {  // Avoid searching relative to the current working directory.
        std::error_code error;
        // Require both markers so a broken install does not pick up an unrelated "resources" folder.
        if (std::filesystem::is_regular_file(folder / "cpp" / "CMakeLists.txt", error) &&
            std::filesystem::is_directory(folder / "resources" / "models", error)) {
            return folder / "resources";
        }
        std::filesystem::path parent = folder.parent_path();
        if (parent == folder) {  // Reached filesystem root.
            break;
        }
        folder = std::move(parent);
    }
    return std::nullopt;
}

std::filesystem::path resource_folder() {
    // Ignore empty VML_RESOURCES (e.g. unset via PowerShell 7 SetEnvironmentVariable($name, $null)).
    if (const std::optional<std::string> named = platform::environment_variable("VML_RESOURCES");
        named && !named->empty()) {
        return platform::path_from_text(*named).make_preferred();
    }
    if (const std::optional<std::filesystem::path> packaged = packaged_resource_folder()) {
        return *packaged;
    }
    static const std::optional<std::filesystem::path> repository =
        repository_resource_folder(platform::executable_path().parent_path());
    return repository ? *repository : packaged_place();  // Fall back to packaged path for missing-file error messages.
}

bool is_builtin_model_choice(std::string_view choice) {
    return choice.starts_with(builtin_prefix) && model_file(choice.substr(builtin_prefix.size())) != nullptr;
}

std::filesystem::path builtin_model_path(std::string_view model_id) {
    const std::string_view* file = model_file(model_id);
    if (file == nullptr) {
        throw std::invalid_argument("Unknown built-in VMAF model: " + std::string(model_id));
    }
    // Normalize path separators to the host OS convention (backslashes on Windows).
    const std::filesystem::path path = (resource_folder() / "models" / platform::path_from_text(*file)).make_preferred();
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        throw std::runtime_error("Built-in VMAF model is missing: " + platform::path_text(path));
    }
    return path;
}

std::string builtin_choice(std::string_view model_id) {
    if (model_file(model_id) == nullptr) {
        throw std::invalid_argument("Unknown built-in VMAF model: " + std::string(model_id));
    }
    return std::string(builtin_prefix) + std::string(model_id);
}

namespace {

// Builds dropdown choices for `metric`: Auto followed by each bundled model.
std::vector<ModelChoice> choices_of(std::string_view metric) {
    std::vector<ModelChoice> made{
        {N_("Auto (analysis resolution)"), std::string(auto_model_choice), std::string(auto_word)}};
    for (const BuiltinModel& model : builtin_models) {
        if (model.metric == metric) {
            made.push_back({model.name, builtin_choice(model.id), std::string(model.id)});
        }
    }
    return made;
}

// Resolves a bundled model choice (or `automatic` for Auto) to "path=<file>"; throws std::invalid_argument if invalid.
std::string resolve_builtin(const std::string& choice, std::string_view metric, std::string_view kind,
                            const std::string& automatic) {
    const std::string& chosen = choice == auto_model_choice ? automatic : choice;
    const BuiltinModel* model =
        is_builtin_model_choice(chosen) ? builtin_model(std::string_view(chosen).substr(builtin_prefix.size())) : nullptr;
    if (model == nullptr || model->metric != metric) {
        throw std::invalid_argument("Not " + std::string(kind) + " model: " + chosen);
    }
    return model_option_for_file(platform::path_text(builtin_model_path(model->id)));
}

}  // namespace

const std::vector<ModelChoice>& vmaf_model_choices() {
    static const std::vector<ModelChoice> choices{
        {N_("Auto (analysis resolution)"), std::string(auto_model_choice), std::string(auto_word)},
        {N_("VMAF v0.6.1 (standard viewing)"), std::string(default_model), "standard"},
        {N_("VMAF 4K v0.6.1 (4K / large-screen viewing)"), std::string(uhd_model), "4k"},
        {N_("Custom model file..."), std::string(custom_model_choice)},
    };
    return choices;
}

const ModelChoice* vmaf_model_named(std::string_view word) {
    const std::vector<ModelChoice>& choices = vmaf_model_choices();
    const auto found = std::ranges::find_if(
        choices, [word](const ModelChoice& choice) { return !choice.word.empty() && choice.word == word; });
    return found == choices.end() ? nullptr : &*found;
}

const std::vector<ModelChoice>& v1_model_choices() {
    static const std::vector<ModelChoice> choices = choices_of("vmaf_v1");
    return choices;
}

const std::vector<ModelChoice>& hdr_model_choices() {
    static const std::vector<ModelChoice> choices = choices_of("vmaf_hdr");
    return choices;
}

std::string model_for_resolution(int width, int height) {
    return std::string(is_uhd(width, height) ? uhd_model : default_model);
}

std::string model_option_for_file(std::string_view file) { return std::string(model_file_prefix) + std::string(file); }

std::optional<std::string_view> model_file_of(std::string_view model) {
    if (!model.starts_with(model_file_prefix)) {
        return std::nullopt;
    }
    return model.substr(model_file_prefix.size());
}

std::string model_shown(std::string_view model) {
    const std::optional<std::string_view> file = model_file_of(model);
    if (!file) {
        return std::string(model);
    }
    // Accept both '/' and '\\' so paths saved on Windows still normalize on other platforms.
    const std::string_view name = file->substr(file->find_last_of("/\\") + 1);
    for (const BuiltinModel& builtin : builtin_models) {
        const std::string_view bundled = builtin.file.substr(builtin.file.find_last_of('/') + 1);
        if (name == bundled && name.ends_with(".json")) {
            return "version=" + std::string(name.substr(0, name.size() - std::string_view(".json").size()));
        }
    }
    return std::string(model);
}

std::string resolve_model(const VmafOptions& options, int width, int height) {
    if (options.model_choice == custom_model_choice) {
        if (options.custom_model_path.empty()) {
            throw std::invalid_argument("No custom model file selected.");
        }
        return model_option_for_file(options.custom_model_path);
    }
    if (is_builtin_model_choice(options.model_choice)) {
        const std::string_view id = std::string_view(options.model_choice).substr(builtin_prefix.size());
        return model_option_for_file(platform::path_text(builtin_model_path(id)));
    }
    if (options.model_choice == auto_model_choice) {
        return model_for_resolution(width, height);
    }
    return options.model_choice;
}

std::string v1_model_for_resolution(int width, int height) {
    // Match v0.6.1 Auto viewing conditions: 1.5H at 4K, 3H below 4K.
    return builtin_choice(is_uhd(width, height) ? "vmaf_v1_1d5h_2160" : "vmaf_v1_3d0h");
}

std::string resolve_v1_model(const VmafOptions& options, int width, int height) {
    return resolve_builtin(options.model_choice_v1, "vmaf_v1", "a VMAF v1", v1_model_for_resolution(width, height));
}

std::string hdr_model_for_resolution(int width, int height) {
    // Match VMAF v1 Auto viewing conditions: 1.5H at 4K, 3H below 4K.
    return builtin_choice(is_uhd(width, height) ? "hdr_vmaf_1d5h_2160" : "hdr_vmaf_3d0h");
}

std::string resolve_hdr_model(const VmafOptions& options, int width, int height) {
    return resolve_builtin(options.model_choice_hdr, "vmaf_hdr", "an HDR VMAF", hdr_model_for_resolution(width, height));
}

}  // namespace vml

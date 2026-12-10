// Turning a comparison's VMAF model choice into the FFmpeg model= value it
// means, choosing the 4K model for "Auto" at 4K; and the VMAF model files
// the app ships. A port of vmaf_app/core/model_select.py and
// builtin_models.py.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/options.h"

namespace vml {

inline constexpr std::string_view default_model = "version=vmaf_v0.6.1";
inline constexpr std::string_view uhd_model = "version=vmaf_4k_v0.6.1";

// A packaged build's resources folder, when the program runs from one: the
// "resources" folder beside its programs (scripts/build_release.ps1), or on
// macOS the app bundle's Contents/Resources/resources, the programs being in
// Contents/MacOS (scripts/build_release_macos.sh).
std::optional<std::filesystem::path> packaged_resource_folder();

// The folder the app's own files are in (the VMAF models, the bundled tools):
// the folder the VML_RESOURCES environment variable names, unless it is
// empty; else a packaged build's (packaged_resource_folder); else, for a
// development build, that of the repository the program is in
// (repository_resource_folder). A program copied out of both needs VML_RESOURCES.
std::filesystem::path resource_folder();

// The resources folder of the repository `folder` is in: of the first folder,
// from `folder` upwards, that has both cpp/CMakeLists.txt and resources/models.
std::optional<std::filesystem::path> repository_resource_folder(std::filesystem::path folder);

// Whether a model choice names a bundled model ("__builtin:<id>").
bool is_builtin_model_choice(std::string_view choice);
// The bundled model's file. Throws std::invalid_argument for an unknown id,
// and std::runtime_error when the file is missing (an installation error,
// not a reason to fall back to another model).
std::filesystem::path builtin_model_path(std::string_view model_id);
// The model choice that names a bundled model.
std::string builtin_choice(std::string_view model_id);

// A VMAF model one can choose: its name in the window's dropdown (English,
// shown translated), the choice a video saves (VmafOptions' model_choice or
// model_choice_v1), and the command line's word for it (--model-v1).
struct ModelChoice {
    const char* name;
    std::string choice;
    std::string word{};
};

// The command line's word for Auto.
inline constexpr std::string_view auto_word = "auto";

// The VMAF v0.6.1 column's models, in the window's dropdown order: Auto, the
// standard and the 4K model (--model's words auto, standard and 4k), and a
// model file (no word: --model takes its path).
const std::vector<ModelChoice>& vmaf_model_choices();
// The model of --model's word; nothing for any other text (a file's path).
const ModelChoice* vmaf_model_named(std::string_view word);

// The VMAF v1 column's models: Auto, then each bundled model (its word its
// id), in the window's dropdown order.
const std::vector<ModelChoice>& v1_model_choices();
// The HDR VMAF column's models, the same way.
const std::vector<ModelChoice>& hdr_model_choices();

// The model "Auto" picks for frames compared at this size.
std::string model_for_resolution(int width, int height);

// The model= value that names a model file: "path=<file>". (One that names
// a version of a model libvmaf has built in is "version=<name>".)
std::string model_option_for_file(std::string_view file);
// The file a model= value names, or nothing for a value that names none.
std::optional<std::string_view> model_file_of(std::string_view model);
// A model= value as the window shows it: a bundled model's file (VMAF v1's,
// "path=<file>") as the version it is, "version=vmaf_v1.0.16_3d0h", as
// libvmaf's own models are named; any other value as it is. The path is
// the install's, and says nothing the version doesn't.
std::string model_shown(std::string_view model);

// The FFmpeg model= value for the options' model choice, at the size the
// two videos are compared at. Throws std::invalid_argument for a custom
// model with no file.
std::string resolve_model(const VmafOptions& options, int width, int height);

// The bundled VMAF v1 model "Auto" picks for frames compared at this size,
// and the model= value of the options' VMAF v1 choice ("path=<file>").
std::string v1_model_for_resolution(int width, int height);
std::string resolve_v1_model(const VmafOptions& options, int width, int height);

// The same for HDR VMAF: its bundled models (hdr_vmaf_v1.1.8) and the
// options' HDR VMAF choice.
std::string hdr_model_for_resolution(int width, int height);
std::string resolve_hdr_model(const VmafOptions& options, int width, int height);

}  // namespace vml

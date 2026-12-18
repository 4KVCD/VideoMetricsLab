// VMAF model resolution (including Auto 4K selection) and bundled model file discovery.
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

// Returns the resources folder for a packaged build (beside the executable,
// or Contents/Resources/resources inside a macOS .app bundle), or std::nullopt.
std::optional<std::filesystem::path> packaged_resource_folder();

// Resolves the app's resources directory: VML_RESOURCES env var if set, else
// packaged_resource_folder(), else repository_resource_folder() for dev builds.
std::filesystem::path resource_folder();

// Walks up from `folder` to find the first directory containing both
// `cpp/CMakeLists.txt` and `resources/models`, returning its `resources` path.
std::optional<std::filesystem::path> repository_resource_folder(std::filesystem::path folder);

// Returns true if `choice` names a bundled model (`__builtin:<id>`).
bool is_builtin_model_choice(std::string_view choice);
// Resolves the file path for bundled model `model_id` (throws
// std::invalid_argument for unknown ID, std::runtime_error if missing on disk).
std::filesystem::path builtin_model_path(std::string_view model_id);
// Formats a bundled model ID as a `__builtin:<id>` choice string.
std::string builtin_choice(std::string_view model_id);

// Selectable VMAF model entry: untranslated UI label, saved option choice,
// and CLI keyword (empty for custom file paths).
struct ModelChoice {
    const char* name;
    std::string choice;
    std::string word{};
};

// CLI keyword for Auto model selection.
inline constexpr std::string_view auto_word = "auto";

// VMAF v0.6.1 dropdown choices (Auto, standard, 4K, custom file) and CLI lookup.
const std::vector<ModelChoice>& vmaf_model_choices();
const ModelChoice* vmaf_model_named(std::string_view word);

// Bundled VMAF v1 and HDR VMAF dropdown choices (Auto, then bundled models).
const std::vector<ModelChoice>& v1_model_choices();
const std::vector<ModelChoice>& hdr_model_choices();

// Returns the Auto VMAF v0.6.1 model for `width` x `height` (4K vs standard).
std::string model_for_resolution(int width, int height);

// Formats a model file path as `path=<file>` for libvmaf.
std::string model_option_for_file(std::string_view file);
// Extracts `<file>` from a `path=<file>` model spec, or std::nullopt.
std::optional<std::string_view> model_file_of(std::string_view model);
// Formats a `model=` spec for UI display, showing bundled model file paths as
// `version=<id>` (e.g., `version=vmaf_v1.0.16_3d0h`).
std::string model_shown(std::string_view model);

// Resolves `options` to a concrete `model=` string at `width` x `height`.
// Throws std::invalid_argument if custom model is selected with an empty path.
std::string resolve_model(const VmafOptions& options, int width, int height);

// Resolution-based Auto selection and full resolution for VMAF v1 models (`path=<file>`).
std::string v1_model_for_resolution(int width, int height);
std::string resolve_v1_model(const VmafOptions& options, int width, int height);

// Resolution-based Auto selection and full resolution for HDR VMAF models.
std::string hdr_model_for_resolution(int width, int height);
std::string resolve_hdr_model(const VmafOptions& options, int width, int height);

}  // namespace vml

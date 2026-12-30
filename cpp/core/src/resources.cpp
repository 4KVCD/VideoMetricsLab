#include "vml/resources.h"

#include <string>
#include <system_error>
#include <utility>

#include "vml/platform/paths.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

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

std::filesystem::path ffmpeg_library_folder() { return resource_folder() / "tools" / "ffmpeg"; }

std::filesystem::path dav1d_library_path() {
#ifdef __APPLE__
    return ffmpeg_library_folder() / "libdav1d.dylib";  // scripts/build_dav1d_macos.sh
#else
    return ffmpeg_library_folder() / "dav1d.dll";
#endif
}

std::filesystem::path splot_library_path() {
#ifdef __APPLE__
    return ffmpeg_library_folder() / "libsplot.dylib";  // scripts/build_splot_macos.sh
#else
    static const bool v3 = platform::cpu_runs_x86_64_v3();
    return ffmpeg_library_folder() / (v3 ? "splot.dll" : "splot-x86-64-v2.dll");
#endif
}

std::filesystem::path libvmaf_folder() { return resource_folder() / "tools" / "libvmaf"; }

std::filesystem::path libvmaf_library_path() {
    return libvmaf_folder() / platform::shared_library_name("libvmaf");
}

}  // namespace vml

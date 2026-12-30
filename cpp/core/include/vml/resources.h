// Paths shared by the application, workers and media loaders. Resolving a
// path does not load a library or guarantee that a component is installed.
#pragma once

#include <filesystem>
#include <optional>

namespace vml {

// Returns the resources folder for a packaged build (beside the executable,
// or Contents/Resources/resources inside a macOS .app bundle), or std::nullopt.
std::optional<std::filesystem::path> packaged_resource_folder();

// Resolves the app's resources directory: VML_RESOURCES env var if set, else
// packaged_resource_folder(), else repository_resource_folder() for dev builds.
std::filesystem::path resource_folder();

// Walks up from `folder` to find the first directory containing both
// `cpp/CMakeLists.txt` and `resources/models`, returning its `resources` path.
std::optional<std::filesystem::path> repository_resource_folder(std::filesystem::path folder);

// Libraries shared by in-process decoding, packet reading and Video Compare.
// FFmpeg executables have their own search order in ffmpeg_tools.cpp.
std::filesystem::path ffmpeg_library_folder();

// Path to bundled dav1d library for software AV1 decoding and playback.
std::filesystem::path dav1d_library_path();

// Path to bundled splot library for AV2 decoding (beside dav1d). On Windows,
// uses x86-64-v3 (AVX2/FMA/BMI2) when supported, else splot-x86-64-v2.dll.
std::filesystem::path splot_library_path();

// Directory containing the bundled libvmaf library and build metadata.
std::filesystem::path libvmaf_folder();

std::filesystem::path libvmaf_library_path();

}  // namespace vml

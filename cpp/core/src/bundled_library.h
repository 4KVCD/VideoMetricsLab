// Loading of the decoder libraries that come with the app and are used through a table of calls: dav1d and splot.
// Private to vml_core.
#pragma once

#include <filesystem>
#include <string>
#include <system_error>

#include "vml/platform/library.h"

namespace vml {

// Opens `path` and binds the calls of `loaded` (a Dav1dLibrary or SplotLibrary). Where that fails, or
// `right_version(calls)` is false, only `loaded.problem` is set.
template <class Library, class RightVersion>
void load_bundled(Library& loaded, const std::string& name, const std::filesystem::path& path,
                  RightVersion right_version) {
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(path, ignored)) {
        loaded.problem = name + " is not bundled";
        return;
    }
    try {
        const platform::DynamicLibrary& library = loaded.library.emplace(path);
        if (const char* missing = loaded.calls.bind([&](const char* call) { return library.find(call); })) {
            loaded.problem = name + " has no " + missing;
        } else if (!right_version(loaded.calls)) {
            loaded.problem = name + " is not the version VideoMetricsLab was made for";
        }
    } catch (const platform::LibraryError& error) {
        loaded.problem = name + " could not be loaded: " + error.what();
    }
    if (!loaded.problem.empty()) {
        loaded.calls = {};
        loaded.library.reset();
    }
}

}  // namespace vml

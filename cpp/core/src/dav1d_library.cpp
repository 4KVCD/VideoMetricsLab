#include "vml/dav1d_library.h"

#include <filesystem>
#include <mutex>

#include "vml/gpu_frames.h"

namespace vml {

namespace {

void load(Dav1dLibrary& dav1d) {
    const std::filesystem::path path = dav1d_library_path();
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(path, ignored)) {
        dav1d.problem = "dav1d is not bundled";
        return;
    }
    try {
        const platform::DynamicLibrary& loaded = dav1d.library.emplace(path);
        if (const char* missing = dav1d.calls.bind([&](const char* name) { return loaded.find(name); })) {
            dav1d.problem = std::string("dav1d has no ") + missing;
        } else if (dav1d.calls.version_api() >> 16 != kDav1dApiMajor) {
            dav1d.problem = "dav1d is not the version VideoMetricsLab was made for";
        }
    } catch (const platform::LibraryError& error) {
        dav1d.problem = std::string("dav1d could not be loaded: ") + error.what();
    }
    if (!dav1d.problem.empty()) {
        dav1d.calls = {};
        dav1d.library.reset();
    }
}

}  // namespace

const Dav1dLibrary& dav1d_library() {
    static std::once_flag loaded;
    static Dav1dLibrary dav1d;
    std::call_once(loaded, [] { load(dav1d); });
    return dav1d;
}

}  // namespace vml

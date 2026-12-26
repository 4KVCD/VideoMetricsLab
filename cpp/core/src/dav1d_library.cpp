#include "vml/dav1d_library.h"

#include <mutex>

#include "bundled_library.h"
#include "vml/gpu_frames.h"

namespace vml {

const Dav1dLibrary& dav1d_library() {
    static std::once_flag loaded;
    static Dav1dLibrary dav1d;
    std::call_once(loaded, [] {
        load_bundled(dav1d, "dav1d", dav1d_library_path(),
                     [](const Dav1dCalls& calls) { return calls.version_api() >> 16 == kDav1dApiMajor; });
    });
    return dav1d;
}

}  // namespace vml

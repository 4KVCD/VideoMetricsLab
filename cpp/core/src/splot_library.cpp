#include "vml/splot_library.h"

#include <cstring>
#include <mutex>

#include "bundled_library.h"
#include "vml/gpu_frames.h"

namespace vml {

const SplotLibrary& splot_library() {
    static std::once_flag loaded;
    static SplotLibrary splot;
    std::call_once(loaded, [] {
        load_bundled(splot, "splot", splot_library_path(),
                     [](const SplotCalls& calls) { return std::strcmp(calls.version(), kSplotVersion) == 0; });
    });
    return splot;
}

SplotSettings splot_settings(const SplotCalls& calls, bool apply_grain) {
    SplotSettings settings{};
    calls.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frames_in_flight = 0;
    settings.skip_film_grain = apply_grain ? 0 : 1;
    return settings;
}

}  // namespace vml

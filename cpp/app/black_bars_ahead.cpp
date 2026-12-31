#include "black_bars_ahead.h"

#include <exception>
#include <optional>
#include <system_error>

#include "vml/black_bars.h"

namespace vml::app {

void BlackBarsAhead::detect(const std::string& ffmpeg, const std::vector<VideoInfo>& videos,
                            const std::string& scale_algorithm) {
    for (const VideoInfo& info : videos) {
        if (info.scaled_to || black_bars::has_kept_answer(info) || !started_.insert(info.path).second) {
            continue;
        }
        try {
            tasks_.run(pool_, TaskPool::When::later,
                       [ffmpeg, info, scale_algorithm](const BackgroundTasks::Post&, const CancelToken& cancel) {
                           try {
                               black_bars::detect(ffmpeg, info, cancel, std::nullopt, scale_algorithm);  // Result cached for the run
                           } catch (const std::exception&) {
                               // Logged by detect_crop; the scoring run will retry and report any failure.
                           }
                       });
        } catch (const std::system_error&) {
            // Speculative only. Allow the next request to retry this file.
            started_.erase(info.path);
        }
    }
}

}  // namespace vml::app

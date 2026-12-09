#include "black_bars_ahead.h"

#include <exception>
#include <optional>

#include "vml/crop_detect.h"

namespace vml::app {

void BlackBarsAhead::detect(const std::string& ffmpeg, const std::vector<VideoInfo>& videos,
                            const std::string& scale_algorithm) {
    for (const VideoInfo& info : videos) {
        if (info.scaled_to || kept_crop_answer(info) || !started_.insert(info.path).second) {
            continue;
        }
        tasks_.run(pool_, TaskPool::When::later,
                   [ffmpeg, info, scale_algorithm](const BackgroundTasks::Post&, const CancelToken& cancel) {
                       try {
                           detect_crop(ffmpeg, info, cancel, std::nullopt, scale_algorithm);  // kept for the run
                       } catch (const std::exception&) {
                           // (logged by detect_crop; the run detects it again and says why it failed)
                       }
                   });
    }
}

}  // namespace vml::app

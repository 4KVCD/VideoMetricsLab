#pragma once

// Speculatively runs black-bar crop detection in the background once videos are loaded, so
// subsequent scoring runs can reuse the cached result (detect_crop) instead of waiting.

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "background_tasks.h"
#include "vml/task_pool.h"
#include "vml/video.h"

namespace vml::app {

class BlackBarsAhead {
public:
    // Queues background crop detection (one video at a time) for any video not yet started or
    // cached. Videos with mid-stream size changes are skipped since their crop isn't cached.
    void detect(const std::string& ffmpeg, const std::vector<VideoInfo>& videos, const std::string& scale_algorithm);

    // Cancels all in-flight detections (e.g. on window close).
    void cancel() { tasks_.cancel_all(); }

    bool busy() const { return tasks_.busy(); }

private:
    TaskPool pool_{1};
    std::set<std::filesystem::path> started_;
    // Declared last so it cancels queued tasks before `pool_` tears down.
    BackgroundTasks tasks_;
};

}  // namespace vml::app

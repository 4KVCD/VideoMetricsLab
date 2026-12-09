#pragma once

// Black bars detected ahead of a run, as soon as the videos are known: a
// run finds the answer kept (detect_crop), or waits for the detection under
// way rather than making its own. The window decides which videos a run
// would detect (MainWindow::detect_bars_ahead); this starts their
// detections in the background, each video once.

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
    // Starts the detection of each of `videos` not started before and with no
    // answer kept, one video at a time (each decodes several previews at
    // once), with the FFmpeg at `ffmpeg` and `scale_algorithm`. A video whose
    // size changes keeps no answer, so it is left to its run.
    void detect(const std::string& ffmpeg, const std::vector<VideoInfo>& videos, const std::string& scale_algorithm);

    // Stops every detection started (the window closing).
    void cancel() { tasks_.cancel_all(); }

    // Whether a detection is still under way.
    bool busy() const { return tasks_.busy(); }

private:
    TaskPool pool_{1};
    std::set<std::filesystem::path> started_;  // the files a detection was started for
    // Last, so that it goes first: its detections cancelled before the pool
    // they run on goes, so that one still queued never starts.
    BackgroundTasks tasks_;
};

}  // namespace vml::app

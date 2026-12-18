#pragma once

// Process-wide application Session shared by the GUI and CLI. Created once in
// main() after GPU selection (process_start.h); isolated GPU worker processes
// do not create one.

#include <atomic>
#include <filesystem>
#include <string>

#include "vml/metric_cache.h"
#include "vml/task_pool.h"
#include "vml/video_reader.h"
#include "vml/write_queue.h"

namespace vml {

// Saved-results cache folder and read/write permissions (CLI `--no-cache`
// clears both; `--no-save` clears `save`).
struct SavedScoresUse {
    std::filesystem::path folder;
    bool read = true;
    bool save = true;
};

class Session {
public:
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Points the black-bar cache store (crop_detect.h) at `use.folder` with the
    // requested read/save mode. Call again whenever the cache folder changes.
    void use_saved_scores(const SavedScoresUse& use);

    // Configures FFmpeg/ffprobe for stream fingerprinting (file_fingerprint.h)
    // and invalidates cached GPU decoder capability probes.
    void use_tools(const std::string& ffmpeg, const std::string& ffprobe);

    // Toggles remux recognition (Settings / CLI `--test-remuxes`). When off,
    // uninstalls the stream fingerprinter so files match by file identity only
    // and no negative lookup results are cached.
    void recognise_test_remuxes(bool on);
    bool recognises_test_remuxes() const { return recognise_test_remuxes_.load(); }

    // Serialized file writer for cache saves, run files, and exports. Thread-safe.
    WriteQueue& writes() { return writes_; }

    // Shared media probing pool (video_reader.h). Thread-safe.
    VideoReader& videos() { return videos_; }

    // Background worker pool for GUI tasks (app/background_tasks.h): urgent
    // frame extraction runs as `now`, while long reads (black bars, bitrates,
    // cache lookups) run as `later` (capped at `most_later_work`) so interactive
    // frame stepping never stalls behind multi-minute reads. Thread-safe.
    TaskPool& work() { return work_; }
    static constexpr std::size_t work_threads = 16;  // Mostly I/O-bound waiting on ffprobe/FFmpeg.
    static constexpr std::size_t most_later_work = 12;

private:
    // Called on the main/UI thread; only `recognise_test_remuxes_` is read cross-thread.
    void install_stream_fingerprinter();

    StreamFingerprinter stream_reader_;  // Configured by use_tools().
    std::atomic<bool> recognise_test_remuxes_ = false;
    VideoReader videos_;
    WriteQueue writes_;                             // Destroyed after `work_` so queued tasks can submit writes.
    TaskPool work_{work_threads, most_later_work};  // Destroyed first.
};

}  // namespace vml

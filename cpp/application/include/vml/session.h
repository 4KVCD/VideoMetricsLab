#pragma once

// The application layer's Session: what the window and the command line
// share for the life of their process, set up the same way by both. One
// per process, made by each program's main once the GPU is chosen
// (process_start.h) and handed to the code that needs it; an isolated GPU
// task makes none.

#include <atomic>
#include <filesystem>
#include <string>

#include "vml/metric_cache.h"
#include "vml/task_pool.h"
#include "vml/video_reader.h"
#include "vml/write_queue.h"

namespace vml {

// The saved scores' folder and what may be done with it: read (the window
// always; the command line unless --no-cache) and saved (unless --no-save
// or --no-cache).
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

    // The black bars found are kept with the saved scores in `use.folder`
    // (crop_detect.h's store): read and written, read only (!use.save), or
    // neither (!use.read). Called again when the folder may have changed.
    void use_saved_scores(const SavedScoresUse& use);

    // The tools the saved scores read videos with, to know a moved or
    // remuxed reference and (while recognise_test_remuxes is on) a remuxed
    // test video by their streams (file_fingerprint.h). Called again when
    // the tools are found again; the GPU decoders' remembered answers
    // (DecodingCapabilities::remembered) are then asked again too.
    void use_tools(const std::string& ffmpeg, const std::string& ffprobe);

    // Settings' "Recognize scored test videos even after they're remuxed" (the command line's
    // --test-remuxes). Off: no stream fingerprinter is installed, so test
    // videos are known by their files only, and nothing is remembered of a
    // file looked up meanwhile (a reader that answered nothing would have
    // its nothing kept until a restart).
    void recognise_test_remuxes(bool on);
    // The setting as last given, for any thread.
    bool recognises_test_remuxes() const { return recognise_test_remuxes_.load(); }

    // The process's file writes (write_queue.h): saved scores, a saved run,
    // exports. Any thread.
    WriteQueue& writes() { return writes_; }

    // The process's video reads (video_reader.h). Any thread.
    VideoReader& videos() { return videos_; }

    // The window's other requests, off its thread (app/background_tasks.h):
    // a frame drawn or saved `now`; black bars, bitrate reads and saved-score
    // lookups `later`, at most most_later_work of them at once, so a frame
    // step never waits behind long reads. Its own pool, not the video
    // reads': a lookup reading a whole stream can take minutes. Any thread.
    TaskPool& work() { return work_; }
    static constexpr std::size_t work_threads = 16;  // the tasks mostly wait on ffprobe and FFmpeg
    static constexpr std::size_t most_later_work = 12;

private:
    // use_tools and recognise_test_remuxes are called on one thread (the
    // window's, or the command line's main); only the flag is read on others.
    void install_stream_fingerprinter();

    StreamFingerprinter stream_reader_;  // with the tools of use_tools; none before
    std::atomic<bool> recognise_test_remuxes_ = false;
    VideoReader videos_;
    WriteQueue writes_;                             // ended before the services above: its writes read them
    TaskPool work_{work_threads, most_later_work};  // ended first: its tasks may queue writes
};

}  // namespace vml

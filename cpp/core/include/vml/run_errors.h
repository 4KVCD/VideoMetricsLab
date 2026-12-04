// Which errors a run's parts hand on as they are rather than answer
// themselves (another route, a retry, a failure of one metric).
#pragma once

#include <exception>

namespace vml {

// Whether `error` ends the run, or its pass, whatever route scores it: the
// user's Cancel (Cancelled); a test video whose size changed partway
// (VideoSizeChanged), for which run_vmaf and run_perceptual_task make the
// run again with the video scaled first; and a video with film grain the
// app's decoder cannot give the pictures of (FilmGrainRefusal), final
// because every route decodes it with that same decoder (grain_feed.h); and
// a pass whose metrics did not fit in memory (MemoryShort), which the run
// scores in halves instead.
// The parts that try another route or report a metric as failed hand these
// on first, as they are.
bool ends_the_run(const std::exception& error);

// Why a video's run failed as a whole, where the error that failed it says so by its type: the
// command line gives each its own code (cli/codes.h), and every other failure is `other`.
enum class FailureCause {
    other,
    // A video's pictures end long before its stated length (ComparisonCutShortError, VmafCutShortError):
    // a fault of the file.
    cut_short,
    // The app's decoder, the only route left for the video's pictures, began decoding them and failed
    // (FilmGrainRefusal::decode_failed).
    decode_failed,
};

// The cause of the error `error` holds (a task's, std::current_exception).
FailureCause failure_cause(const std::exception_ptr& error);

// Whether the error `error` holds is an `Error` (or one derived from it), for
// an error a thread kept to hand on (std::current_exception).
template <class Error>
bool holds(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const Error&) {
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace vml

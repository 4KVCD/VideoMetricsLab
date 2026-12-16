// The errors of a run that failed, and which errors its parts hand on as they are
// rather than answer themselves (another route, a retry, a failure of one metric).
#pragma once

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace vml {

// A run failed. stderr_tail() is the end of FFmpeg's error output, when
// there is one.
class VmafRunError : public std::runtime_error {
public:
    explicit VmafRunError(const std::string& message, std::string stderr_tail = "")
        : std::runtime_error(message), stderr_tail_(std::move(stderr_tail)) {}
    const std::string& stderr_tail() const { return stderr_tail_; }

private:
    std::string stderr_tail_;
};

// A video's pictures end long before its stated length (short_of_its_videos): a fault of the file, as
// perceptual.h's ComparisonCutShortError is on the perceptual metrics' route.
class VmafCutShortError : public VmafRunError {
public:
    using VmafRunError::VmafRunError;
};

// The GPU's video decoder failed partway through a pass, or gave wrong pictures (distrust_failed_decoder): run_vmaf
// and run_resample_test make the whole task again with the videos decoded on the CPU (rescored_on_cpu_if_distrusted).
// Not a VmafRunError, which a run read from a seek would answer by reading from the start on the GPU
// (again_from_start_if_seeked).
class GpuDecodingWrong : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Whether `error` ends the run, or its pass, whatever route scores it: the
// user's Cancel (Cancelled); a test video whose size changed partway
// (VideoSizeChanged), for which run_vmaf and run_perceptual_task make the
// run again with the video scaled first; and a video with film grain the
// app's decoder cannot give the pictures of (FilmGrainRefusal), final
// because every route decodes it with that same decoder (grain_feed.h); a
// pass whose metrics did not fit in memory (MemoryShort), which the run
// scores in halves instead; a GPU's decoder found wrong (GpuDecodingWrong); and
// a video that ends early (ComparisonCutShortError), as short on every route.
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

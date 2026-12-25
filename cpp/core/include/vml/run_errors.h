// Run-level exception types and classification of terminal errors that bypass
// route fallbacks.
#pragma once

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace vml {

// Thrown when an FFmpeg/VMAF scoring run fails; stderr_tail() holds trailing stderr.
class VmafRunError : public std::runtime_error {
public:
    explicit VmafRunError(const std::string& message, std::string stderr_tail = "")
        : std::runtime_error(message), stderr_tail_(std::move(stderr_tail)) {}
    const std::string& stderr_tail() const { return stderr_tail_; }

private:
    std::string stderr_tail_;
};

// Thrown when decoded frames fall well short of stated video duration
// (VMAF-route equivalent of direct_metrics.h's ComparisonCutShortError).
class VmafCutShortError : public VmafRunError {
public:
    using VmafRunError::VmafRunError;
};

// Thrown when GPU video decoding fails or produces corrupted frames so the
// enclosing task retries on CPU (kept distinct from VmafRunError so seek retry
// does not intercept it).
class GpuDecodingWrong : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Returns true for control-flow/terminal exceptions that fallback handlers
// must propagate unchanged: Cancelled, VideoSizeChanged, FilmGrainRefusal,
// MemoryShort, GpuDecodingWrong, and ComparisonCutShortError.
bool ends_the_run(const std::exception& error);

// Machine-readable cause of a whole-video failure (mapped to CLI error codes).
enum class FailureCause {
    other,
    // Video ended well before its stated duration (file truncation/damage).
    cut_short,
    // Required in-app decoder started and failed mid-stream (FilmGrainRefusal::decode_failed).
    decode_failed,
};

// Extracts FailureCause from a captured exception_ptr.
FailureCause failure_cause(const std::exception_ptr& error);

// Returns true if `error` holds an exception of type `Error` (or a subclass).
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

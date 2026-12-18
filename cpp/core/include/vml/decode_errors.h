// Exceptions for in-app video decoding failures: rejected before the first
// frame, or failed mid-stream. Callers fall back to another in-app decoder or FFmpeg.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace vml {

// Thrown when an in-app decoder cannot open or accept the video.
// backend() names the refusing backend when another in-app decoder can be
// tried (e.g., vvdec-vulkan refusing falls back to CPU VVdeC).
class GpuDecodeUnavailableError : public std::runtime_error {
public:
    explicit GpuDecodeUnavailableError(const std::string& message, std::string backend = "")
        : std::runtime_error(message), backend_(std::move(backend)) {}
    const std::string& backend() const { return backend_; }

private:
    std::string backend_;
};

// Failure classification from GpuFrameStream::next():
// - other: unspecified decode error.
// - file_unsuited: decoder cannot handle this file (FAILURE_FILE_UNSUITED).
// - timestamps_repeat: repeated packet timestamps broke picture matching (PictureChecks).
enum class DecodeFailure { other, file_unsuited, timestamps_repeat };

// Thrown when an in-app decoder fails after producing frames; callers retry
// via FFmpeg or CPU. When gpu_decoder() is true, the failure came from a GPU
// decoder or its picture integrity checks (reordering, missing/extra frames),
// so GPU decoding is distrusted for the rest of the run.
class GpuDecodeFailedError : public std::runtime_error {
public:
    explicit GpuDecodeFailedError(const std::string& message, std::string backend = "", bool gpu_decoder = false,
                                  DecodeFailure kind = DecodeFailure::other)
        : std::runtime_error(message), backend_(std::move(backend)), gpu_decoder_(gpu_decoder), kind_(kind) {}
    const std::string& backend() const { return backend_; }
    bool gpu_decoder() const { return gpu_decoder_; }
    DecodeFailure kind() const { return kind_; }

private:
    std::string backend_;
    bool gpu_decoder_;
    DecodeFailure kind_;
};

}  // namespace vml

// How decoding a video in the app fails: refused before its first picture, or
// failed after it. FFmpeg, or another of the app's decoders, then decodes it.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace vml {

// This video cannot be decoded here, so FFmpeg decodes it. backend() names the decoder that refused where the caller
// has another of its own to try (vvdec-vulkan's refusal: the app's VVdeC on the CPU).
class GpuDecodeUnavailableError : public std::runtime_error {
public:
    explicit GpuDecodeUnavailableError(const std::string& message, std::string backend = "")
        : std::runtime_error(message), backend_(std::move(backend)) {}
    const std::string& backend() const { return backend_; }

private:
    std::string backend_;
};

// What a decoding's failure says of the video, where it says something (GpuFrameStream::next): nothing
// (`other`); it is one this decoder does not take (FAILURE_FILE_UNSUITED); or its packets repeat timestamps, so
// that no decoder of the app's can match its pictures to them (PictureChecks).
enum class DecodeFailure { other, file_unsuited, timestamps_repeat };

// Decoding failed after it had started; the caller decodes the video again
// through FFmpeg. backend() names the decoder, where it is known.
// gpu_decoder(): a GPU's decoder failed, or its pictures failed the checks
// (out of order, too many or too few), rather than the reading of the file:
// the GPU's video decoding is not to be trusted again in this run
// (distrust_gpu_decoding).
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

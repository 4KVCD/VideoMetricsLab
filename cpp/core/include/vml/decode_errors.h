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

// Decoding failed after it had started; the caller decodes the video again
// through FFmpeg. backend() names the decoder, where it is known.
// gpu_decoder(): a GPU's decoder failed, or its pictures failed the checks
// (out of order, too many or too few), rather than the reading of the file:
// the GPU's video decoding is not to be trusted again in this run
// (distrust_gpu_decoding).
class GpuDecodeFailedError : public std::runtime_error {
public:
    explicit GpuDecodeFailedError(const std::string& message, std::string backend = "", bool gpu_decoder = false)
        : std::runtime_error(message), backend_(std::move(backend)), gpu_decoder_(gpu_decoder) {}
    const std::string& backend() const { return backend_; }
    bool gpu_decoder() const { return gpu_decoder_; }

private:
    std::string backend_;
    bool gpu_decoder_;
};

}  // namespace vml

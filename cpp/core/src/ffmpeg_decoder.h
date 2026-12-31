#pragma once

#include <optional>
#include <string>
#include <vector>

namespace vml {

// The command and its filter graph must agree on where the decoded frames
// live. An empty output format means FFmpeg already delivers host frames.
struct FfmpegDecoder {
    std::string method;
    std::string output_format;
    std::string device_name = {};

    bool hardware_frames() const { return !output_format.empty(); }
    std::vector<std::string> arguments() const;
};

// With several filter graphs, prefer one download before branching if the
// decoder supports it. Resolving the format alone never opens a GPU.
FfmpegDecoder ffmpeg_decoder(const std::optional<std::string>& route, bool several_graphs = false);

// Bind the FFmpeg decoder and the derived Vulkan filter device to one named
// CUDA context. Keeping these options together prevents conflicting devices.
struct CudaPreview {
    std::vector<std::string> devices;
    std::vector<std::string> input;
};
std::optional<CudaPreview> cuda_preview(std::optional<int> device);

}  // namespace vml

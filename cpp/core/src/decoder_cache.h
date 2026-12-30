// Private to the decoder probes. An invalidation never waits for a running FFmpeg process.
#pragma once

#include <nlohmann/json.hpp>

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "vml/decoder_capabilities.h"
#include "vml/hardware_decoding.h"

namespace vml {

namespace platform {
struct ProcessOutput;
}

DecoderProfile read_decoder_profile(const nlohmann::json& reply);
void read_hwaccels(DecodingCapabilities& capabilities, const platform::ProcessOutput& output);

class DecoderCache {
public:
    using Probe = std::function<DecodingCapabilities(const std::string&)>;
    DecoderSnapshot lookup(const std::string& ffmpeg, const Probe& probe);
    void clear();

private:
    struct Entry {
        std::once_flag probe;
        DecoderSnapshot result;
    };
    std::mutex mutex_;
    std::map<std::string, std::shared_ptr<Entry>> entries_;
};

}  // namespace vml

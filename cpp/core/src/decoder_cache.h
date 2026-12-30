// Private to the decoder probes. An invalidation never waits for a running FFmpeg process.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>

#include "vml/decoder_capabilities.h"
#include "vml/hardware_decoding.h"

namespace vml {

class DecoderCache {
public:
    using Probe = std::function<DecodingCapabilities(const std::string&)>;
    DecoderSnapshot lookup(const std::string& ffmpeg, const Probe& probe);
    void clear();

private:
    std::mutex probing_;
    std::mutex mutex_;
    std::map<std::string, DecoderSnapshot> snapshots_;
    std::uint64_t generation_ = 0;
};

}  // namespace vml

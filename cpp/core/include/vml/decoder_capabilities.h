// Probe data for the decoder planner. Callers that only hold a snapshot
// or ask for a plan do not need the per-device details.
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// Facts about one decoder route, independent of FFmpeg's method name.
// An unqueried codec list is different from a device reporting no codecs.
struct DecoderProfile {
    std::optional<std::set<std::string>> codecs;
    std::set<std::string> other_chroma;  // Supported 4:2:2 / 4:4:4 "<codec> <pix_fmt>" pairs.
    std::optional<bool> h264_10bit;      // Also distinguishes RTX 50 from older H.264 decoders.
};

// The same codec can have different decoding support at 8 and 10 bits.
struct VaapiDevice {
    GpuVendor vendor;
    std::string node;
    std::set<std::pair<std::string, int>> formats;
};

// Probed hardware decoding capabilities for this machine and FFmpeg build.
struct DecodingCapabilities {
    std::set<std::string> hwaccels;
    // False when FFmpeg did not return a complete hardware listing.
    bool hwaccels_said = true;
    std::vector<GpuVendor> vendors;
    std::map<std::string, DecoderProfile, std::less<>> profiles;
    const DecoderProfile& profile(std::string_view route) const;

    // ProRes profiles have separate hardware probes.
    bool videotoolbox_prores_4444 = false;
    bool videotoolbox_prores_xq = false;
    // True if FFmpeg's Vulkan compute decoder supports ProRes 422 on this GPU.
    bool vulkan_prores = false;
    std::vector<VaapiDevice> vaapi = {};
};

#ifdef VML_HAVE_VAAPI
void probe_vaapi(DecodingCapabilities& facts);
#endif

}  // namespace vml

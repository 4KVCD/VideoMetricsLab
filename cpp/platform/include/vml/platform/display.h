// Display HDR capability and state queries.
#pragma once

#include <optional>
#include <string>

namespace vml::platform {

// HDR capabilities and active settings for a monitor; fields remain std::nullopt
// when the OS or driver does not report them.
struct DisplayHdrInfo {
    std::string device_name;
    std::optional<bool> hdr_supported;
    std::optional<bool> hdr_enabled;
    std::optional<int> bits_per_color_channel;
    // Windows SDR content brightness slider value in nits (when HDR is active).
    std::optional<double> sdr_white_nits;
    bool operator==(const DisplayHdrInfo&) const = default;
};

// Queries the HDR state of the monitor nearest `window` (HWND on Windows).
// Read-only (never alters display settings). Returns empty optional fields on
// non-Windows platforms or if the driver does not report advanced color info.
DisplayHdrInfo query_display_hdr(void* window);

// Builds a DisplayHdrInfo from macOS's NSScreen
// maximumPotentialExtendedDynamicRangeColorComponentValue (EDR headroom as a
// multiple of SDR white). Headroom > 1.0 indicates HDR/EDR is active (XDR
// panel, HDR external display, or SDR panel with brightness headroom); <= 1.0
// means HDR is off (support unknown); non-positive/NaN leaves fields unknown.
// sdr_white_nits stays unset because macOS renders SDR at reference white.
DisplayHdrInfo display_hdr_from_edr(double potential_headroom, std::string device_name);

}  // namespace vml::platform

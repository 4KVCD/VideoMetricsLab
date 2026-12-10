// The displays' HDR state.
#pragma once

#include <optional>
#include <string>

namespace vml::platform {

// The HDR state of a monitor, with nothing for what Windows does not say.
struct DisplayHdrInfo {
    std::string device_name;
    std::optional<bool> hdr_supported;
    std::optional<bool> hdr_enabled;
    std::optional<int> bits_per_color_channel;
    // Windows' SDR content brightness: the white SDR is shown at while HDR
    // is on.
    std::optional<double> sdr_white_nits;
    bool operator==(const DisplayHdrInfo&) const = default;
};

// The HDR state of the monitor nearest `window` (a native window handle),
// as Windows' display configuration says it (the Python app's
// display_hdr.py); all unknown elsewhere, or when a driver does not say.
// Only read: nothing about the display is changed.
DisplayHdrInfo query_display_hdr(void* window);

// A macOS display's HDR state from its NSScreen's
// maximumPotentialExtendedDynamicRangeColorComponentValue: the EDR headroom,
// in multiples of SDR white. macOS shows PQ through EDR on any display that
// has headroom (an XDR panel, an external display with HDR on, and SDR panels
// with brightness to spare), mapping it into that headroom as its own players
// do: above 1, HDR is on; 1 or less, off (whether the display could show HDR
// is not known then); anything else, unknown. SDR white is not known: macOS
// keeps SDR at its reference white.
DisplayHdrInfo display_hdr_from_edr(double potential_headroom, std::string device_name);

}  // namespace vml::platform

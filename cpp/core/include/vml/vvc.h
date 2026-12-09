// VVC's NAL units (H.266 7.3.1.2 and Table 5): the types the app reads a
// stream by, and a unit's type and layer from the two bytes of its header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace vml {

// VVC's NAL unit types that LeadingPictures tells apart (H.266 Table 5), and
// the last type of a picture's slice.
namespace vvc_unit {
constexpr int radl = 2, rasl = 3, cra = 9, gdr = 10, last_picture = 11;
// A unit's type and layer, from its two header bytes.
constexpr int type_of(std::uint8_t second) { return second >> 3; }
constexpr int layer_of(std::uint8_t first) { return first & 0x3f; }
}  // namespace vvc_unit

// The type of a VVC packet's picture: its first slice on the base layer.
inline std::optional<int> vvc_picture(const std::vector<std::uint8_t>& packet) {
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        const int type = vvc_unit::type_of(packet[at + 4]);
        if (type <= vvc_unit::last_picture && vvc_unit::layer_of(packet[at + 3]) == 0) {
            return type;
        }
        at += 2;
    }
    return std::nullopt;
}

}  // namespace vml

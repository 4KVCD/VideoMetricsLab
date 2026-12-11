// A stream that starts at a CRA picture is marked for AMF's decoder as starting there (native/amd/hevc_start.h).
#include "amd/hevc_start.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

using Packet = std::vector<std::uint8_t>;

// Each unit's header byte holds its type at bits 1 to 6.
constexpr std::uint8_t header(int type) { return static_cast<std::uint8_t>(type << 1); }

bool marked(Packet& packet) { return hevc_start::mark_cra_as_bla(packet.data(), packet.size()); }

TEST(HevcStart, EverySliceOfACraPictureIsMarked) {
    // A parameter set, two slices (after a start code of four bytes and one of three) and an SEI message. The first
    // slice holds the CRA type's byte where no unit starts.
    Packet packet = {0, 0, 0, 1, header(32), 1, 7, 0, 0, 0, 1, header(21), 1, header(21), 9,
                     0, 0, 1, header(21), 1, 5, 0, 0, 1, header(40), 1, 6};
    Packet expected = packet;
    expected[11] = expected[18] = header(16);
    EXPECT_TRUE(marked(packet));
    EXPECT_EQ(packet, expected);
}

// Packets with parameter sets alone may come first; a CRA picture later on keeps its type, and so its leading pictures.
TEST(HevcStart, MarksOnlyTheFirstPicture) {
    const Packet parameters = {0, 0, 0, 1, header(32), 1, 7, 0, 0, 1, header(33), 1, 2};
    const Packet cra = {0, 0, 1, header(21), 1, 5, 0, 0, 1, header(62), 1, 6};  // (62: Dolby Vision's metadata)
    Packet marked_cra = cra;
    marked_cra[3] = header(16);
    hevc_start::StreamStart start;
    const auto given = [&](Packet packet) {
        start.mark(packet.data(), packet.size());
        return packet;
    };
    EXPECT_EQ(given(parameters), parameters);
    EXPECT_EQ(given(cra), marked_cra);
    EXPECT_EQ(given(cra), cra);
}

TEST(HevcStart, KeepsTheHeadersOtherBits) {
    Packet packet = {0, 0, 1, static_cast<std::uint8_t>(header(21) | 1), 0x0a, 3};
    EXPECT_TRUE(marked(packet));
    EXPECT_EQ(packet, (Packet{0, 0, 1, static_cast<std::uint8_t>(header(16) | 1), 0x0a, 3}));
}

TEST(HevcStart, LeavesOtherPictures) {
    for (const int type : {0, 1, 16, 18, 19, 20}) {
        Packet packet = {0, 0, 1, header(type), 1, 3, 0, 0, 1, header(type), 1, 3};
        const Packet before = packet;
        EXPECT_TRUE(marked(packet)) << type;
        EXPECT_EQ(packet, before) << type;
    }
}

TEST(HevcStart, SaysWhereThereIsNoPicture) {
    for (Packet packet : {Packet{}, Packet{0, 0, 1}, Packet{0, 0, 0, 1, header(32), 1, 7, 0, 0, 1, header(39), 1, 2},
                          Packet{header(21), 1, 0, 1, header(21), 1}}) {
        const Packet before = packet;
        EXPECT_FALSE(marked(packet));
        EXPECT_EQ(packet, before);
    }
}

}  // namespace

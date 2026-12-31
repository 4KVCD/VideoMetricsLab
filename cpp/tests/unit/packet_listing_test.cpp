// Packet listings read in this process are printed as ffprobe prints them.
#include "vml/packet_listing.h"

#include <gtest/gtest.h>

#include <string>

#include "vml/bitrate.h"
#include "vml/frame_sync.h"

namespace vml {
namespace {

// The app's -read_intervals as ffprobe's parse_read_interval and
// av_parse_time keep them (decimals past the sixth dropped); anything the
// app does not write is left to ffprobe.
TEST(PacketListing, ReadsTheAppsIntervalsAsFfprobeDoes) {
    PacketListing listing;
    listing.entries = {"pts"};
    listing.read_intervals = "%+#32";
    std::optional<PacketQuery> query = packet_query(listing);
    ASSERT_TRUE(query);
    EXPECT_EQ(query->has_start, 0);
    EXPECT_EQ(query->end_is_offset + query->end_is_packets, 2);
    EXPECT_EQ(query->end, 32);

    listing.read_intervals = "12.3456789%15";
    query = packet_query(listing);
    ASSERT_TRUE(query);
    EXPECT_EQ(query->start, 12'345'678);
    EXPECT_EQ(query->end_is_offset, 0);
    EXPECT_EQ(query->end, 15'000'000);

    for (const char* refused : {"53", "1:02%+5", "-1%+5", "%+5s", "%"}) {
        listing.read_intervals = refused;
        EXPECT_FALSE(packet_query(listing)) << refused;
    }
    listing.read_intervals.clear();
    listing.entries = {"pts", "side_data"};
    EXPECT_FALSE(packet_query(listing));
}

// Text FFmpeg does not take as seconds ("", ".5") is refused, and a sign, which would otherwise be lost before the
// decimals of "-0.25".
TEST(PacketListing, SecondsAreReadToTheMicrosecondOrRefused) {
    EXPECT_EQ(microseconds_of("2.042"), 2'042'000);
    EXPECT_EQ(microseconds_of("1.9999999"), 1'999'999);
    EXPECT_EQ(microseconds_of("5."), 5'000'000);
    EXPECT_EQ(microseconds_of("0.000000001"), 0);
    for (const char* refused : {"", ".", ".5", "-0.25", "-0", "+1", "1.2.3", "1.5s", "1:02", " 1",
                                "9223372036855", "inf"}) {
        EXPECT_EQ(microseconds_of(refused), std::nullopt) << refused;
    }
}

// A packet's line, entries in show_packet's order whatever the command's
// (print_time's seconds with 6 decimals; N/A for no time, a duration of 0
// and an unknown place; K, D and C flags; a separator for side data), read
// by PacketList as ffprobe's.
TEST(PacketListing, PrintsAPacketAsFfprobeDoes) {
    PacketListing listing;
    listing.entries = {"size", "stream_index", "pos"};
    std::string line;
    PacketFacts packet{no_timestamp, -42, 0, -1, 7, packet_flag_key | packet_flag_discard, 3, 1, 1000, 1};
    EXPECT_EQ(PacketFormatter(listing).format(packet, line), "3,7,N/A,");

    listing.entries = {"pts_time", "dts_time", "duration_time", "size", "pos", "flags"};
    listing.compact = true;
    const PacketFormatter compact(listing);
    EXPECT_EQ(compact.format(packet, line),
              "pts_time=N/A|dts_time=-0.042000|duration_time=N/A|size=7|pos=N/A|flags=KD_|");
    packet = {2002, 1001, 1001, 4096, 900, packet_flag_key, 0, 1, 24000};
    EXPECT_EQ(compact.format(packet, line),
              "pts_time=0.083417|dts_time=0.041708|duration_time=0.041708|size=900|pos=4096|flags=K__");
    PacketList packets(24.0);
    packets.add(line);
    EXPECT_EQ(packets.finish("v.mkv").times.front(), 0.083417);
}

}  // namespace
}  // namespace vml

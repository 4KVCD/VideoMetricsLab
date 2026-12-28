#ifdef _WIN32  // Uses the repository's pinned packet parser. No decoder.
#include <gtest/gtest.h>

#include <fstream>
#include <string_view>

#include "ffprobe_parts.h"
#include "packet_reader.h"
#include "vml/temp_files.h"

namespace vml {
namespace {

TEST(ElementaryPackets, CountAndPrefixAgreeWithSequentialDeliveryAndSyntheticTicks) {
    using namespace std::literals;
    // Four one-macroblock intra units. Baseline profile, POC type 2,
    // alternating IDR ids. Each delimiter belongs to the following picture.
    constexpr auto aud = "\0\0\0\1\x09\xf0"sv;
    constexpr auto config = "\0\0\0\1\x67\x42\xc0\x0a\xda\x79\0\0\0\1\x68\xce\x3c\x80"sv;
    constexpr auto even = "\0\0\1\x65\xb8\x4a\x27\x80"sv;
    constexpr auto odd = "\0\0\1\x65\xb8\x22\x89\xe0"sv;
    std::array<std::string, 4> packets;
    for (std::size_t i = 0; i < packets.size(); ++i) {
        packets[i] = aud;
        if (i == 0) packets[i] += config;
        packets[i] += i % 2 == 0 ? even : odd;
    }
    auto root = TempFolder::make<std::runtime_error>("raw-clock-", "Packet clock");
    VideoInfo video;
    video.path = root.path() / "units.h264";
    video.codec_name = video.format_name = "h264";
    video.fps = 25;
    video.timed_raw = true;
    {
        std::ofstream out(video.path, std::ios::binary);
        for (const auto& packet : packets) out << packet;
        out.close();
        ASSERT_TRUE(out);
    }
    const auto facts = ffprobe_parts::raw_facts(video, "25", true, {}, true);
    ASSERT_TRUE(facts);
    EXPECT_EQ(facts->packets, 4);
    EXPECT_EQ(facts->prefix, packets[0] + packets[1] + packets[2]);
    EXPECT_EQ(ffprobe_parts::raw_start(video, {}), facts->prefix);

    auto reader = frames_parts::direct_packets(video, std::nullopt);
    ASSERT_TRUE(reader);
    reader->start();
    EXPECT_EQ(reader->wait_time_base({}), (Rational{1, 25}));
    std::vector<std::uint8_t> storage;
    long long pts = -1;
    int flags = 0;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(reader->next(storage, pts, flags));
        EXPECT_EQ(pts, i);
        EXPECT_NE(flags & frames_parts::key_flag, 0);
        const auto data = reader->payload(storage);
        EXPECT_EQ(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()), packets[i]);
    }
    EXPECT_FALSE(reader->next(storage, pts, flags));
    reader->finish();
}
}  // namespace
}  // namespace vml
#endif

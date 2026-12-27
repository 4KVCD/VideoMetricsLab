#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "display_order.h"
#include "packet_reader.h"
#include "splot_api.h"
#include "test_scopes.h"
#include "vml/av2_probe.h"
#include "vml/av2_stream.h"
#include "vml/keyframe_previews.h"
#include "vml/platform/system.h"

using namespace vml;
using Bytes = std::vector<std::uint8_t>;

namespace {

// An OBU: its size (one LEB128 byte: the header and payload), its header
// (the type in bits 6-2), its payload.
Bytes obu(av2::ObuType type, Bytes payload = {}) {
    Bytes bytes{static_cast<std::uint8_t>(payload.size() + 1), static_cast<std::uint8_t>(static_cast<int>(type) << 2)};
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    return bytes;
}

Bytes joined(std::initializer_list<Bytes> parts) {
    Bytes all;
    for (const Bytes& part : parts) {
        all.insert(all.end(), part.begin(), part.end());
    }
    return all;
}

void append_le(Bytes& bytes, std::uint64_t value, int count) {
    for (int i = 0; i < count; i++) {
        bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
}

// An IVF file of `frames` at 1/50 s, 64x48, each frame's time 3 ticks apart.
Bytes ivf(const std::vector<Bytes>& frames) {
    Bytes file{'D', 'K', 'I', 'F', 0, 0, 32, 0, 'A', 'V', '0', '2'};
    append_le(file, 64, 2);
    append_le(file, 48, 2);
    append_le(file, 50, 4);  // the time base's denominator, then its numerator
    append_le(file, 1, 4);
    append_le(file, frames.size(), 4);
    append_le(file, 0, 4);
    long long pts = 0;
    for (const Bytes& frame : frames) {
        append_le(file, frame.size(), 4);
        append_le(file, static_cast<std::uint64_t>(pts), 8);
        file.insert(file.end(), frame.begin(), frame.end());
        pts += 3;
    }
    return file;
}

void write(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
}

void expect_next(av2::Reader& reader, const Bytes& expected) {
    const auto unit = reader.next();
    ASSERT_TRUE(unit);
    EXPECT_EQ(unit->data, expected);
}

// EBML stores both ID and size big-endian. The high marker bit selects
// the size field's width. A live segment sets all remaining bits to one.
enum class Size { one = 1, two = 2, eight = 8, unknown = 0 };

Bytes element(std::uint32_t id, const Bytes& contents, Size size = Size::one) {
    Bytes bytes;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (id >> shift) {
            bytes.push_back(static_cast<std::uint8_t>(id >> shift));
        }
    }
    const int width = size == Size::unknown ? 8 : static_cast<int>(size);
    const auto marker = std::uint64_t{1} << (7 * width);
    const auto length = size == Size::unknown ? marker - 1 : contents.size();
    for (int i = width - 1; i >= 0; --i) {
        bytes.push_back(static_cast<std::uint8_t>((marker | length) >> (8 * i)));
    }
    bytes.insert(bytes.end(), contents.begin(), contents.end());
    return bytes;
}

Bytes text(const std::string& value) { return Bytes(value.begin(), value.end()); }

// A block of track `track` (one byte), `relative` ticks after its cluster,
// with `flags` (0x80: a keyframe; 0x02: Xiph lacing).
Bytes block(std::uint32_t id, int track, int relative, const Bytes& frame, std::uint8_t flags = 0x80) {
    Bytes contents{static_cast<std::uint8_t>(0x80 | track), static_cast<std::uint8_t>(relative >> 8),
                   static_cast<std::uint8_t>(relative), flags};
    contents.insert(contents.end(), frame.begin(), frame.end());
    return element(id, contents, Size::two);
}

using av2::ObuType;
const Bytes delimiter = obu(ObuType::temporal_delimiter);
const Bytes sequence = obu(ObuType::sequence_header, {1, 2});
const Bytes closed = obu(ObuType::closed_loop_key, {0xaa, 0xbb});
const Bytes regular = obu(static_cast<ObuType>(7), {0});
const Bytes key_unit = joined({delimiter, sequence, closed});
const Bytes inter_unit = joined({delimiter, regular});
const Bytes other_inter = joined({delimiter, obu(static_cast<ObuType>(7), {5})});
const Bytes open_unit = joined({delimiter, obu(ObuType::open_loop_key, {1}), obu(ObuType::leading_tile_group, {2})});

enum class Variant { plain, encoded, laced, bad_colour };

// Opus precedes the AV2 track. A fixed-size cluster holds the first unit and
// a live cluster holds a two-unit block group and the final simple block.
Bytes webm(const std::string& codec, Variant variant = Variant::plain) {
    const Bytes colour = variant == Variant::bad_colour
                             ? Bytes{0x55, 0xB1, 0xFF}
                             : joined({element(0x55B1, {9}), element(0x55B9, {2}), element(0x55BA, {16}), element(0x55BB, {9})});
    Bytes av2_track = joined({element(0xD7, {1}), element(0x86, text(codec)), element(0x23E383, {0x02, 0x7C, 0x6A, 0x5D}),
                              element(0xE0, joined({element(0xB0, {64}), element(0xBA, {48}), element(0x55B0, colour)}))});
    if (variant == Variant::encoded) {
        av2_track = joined({av2_track, element(0x6D80, element(0x6240, element(0x5034, {0})))});
    }
    const Bytes tracks = element(0x1654AE6B,
                                 joined({element(0xAE, joined({element(0xD7, {2}), element(0x23E383, {0x01}), element(0x86, text("A_OPUS"))})),
                                         element(0xAE, av2_track)}),
                                 Size::two);
    const Bytes first = element(0x1F43B675,
                                joined({element(0xBF, {1, 2, 3, 4}), element(0xE7, {0}), block(0xA3, 1, 0, key_unit),
                                        block(0xA3, 2, 0, {1, 2, 3}), element(0xEC, {0, 0})}),
                                Size::eight);
    const Bytes second =
        element(0x1F43B675,
                joined({element(0xE7, {40}), element(0xA0, block(0xA1, 1, 0, joined({inter_unit, other_inter}))),
                        block(0xA3, 1, 40, open_unit, variant == Variant::laced ? 0x82 : 0x80)}),
                Size::unknown);
    const Bytes headers = joined({element(0x114D9B74, element(0x4DBB, {0x53, 0xAB, 0x81, 0x01})), element(0xEC, {0}),
                                  element(0x1549A966, element(0x2AD7B1, {0x0F, 0x42, 0x40})), tracks,
                                  element(0x1254C367, element(0x7373, {}))});
    return joined({element(0x1A45DFA3, element(0x4282, text("webm"))),
                   element(0x18538067, joined({headers, first, second}), Size::unknown)});
}

}  // namespace

TEST(Av2Stream, FullAndHeaderReadsLocateTheSameFourUnitsEvenAfterEof) {
    const test::Folder folder;
    const std::array units{key_unit, inter_unit, other_inter, open_unit};
    const Bytes pair = joined({inter_unit, other_inter});
    struct Stream {
        const char* name;
        Bytes bytes;
        av2::Container container;
        Rational time_base;
        std::array<int, 4> pts;
    };
    using Container = av2::Container;
    const Stream streams[]{
        {"a.ivf", ivf({key_unit, pair, open_unit}), Container::ivf, {1, 50}, {0, 3, 3, 6}},
        {"a.obu", joined({key_unit, pair, open_unit}), Container::section5, {1, 1}, {0, 1, 2, 3}},
        {"a.webm", webm("V_AV2"), Container::matroska, {1, 1000}, {0, 40, 40, 80}},
    };
    for (const auto& stream : streams) {
        SCOPED_TRACE(stream.name);
        const auto path = folder / stream.name;
        write(path, stream.bytes);
        av2::Reader full(path), scan(path, av2::Payloads::skipped);
        const bool raw = stream.container == Container::section5;
        EXPECT_EQ(full.container(), stream.container);
        EXPECT_EQ(full.width(), raw ? 0 : 64);
        EXPECT_EQ(full.height(), raw ? 0 : 48);
        EXPECT_EQ(full.time_base(), stream.time_base);
        if (stream.container == Container::matroska) {
            EXPECT_EQ(full.frame_duration_ns(), 41708125);
            EXPECT_EQ(full.colour(), (av2::Colour{9, 16, 9, true}));
        }

        std::array<av2::TemporalUnit, 4> headers;
        for (std::size_t i = 0; i < units.size(); ++i) {
            SCOPED_TRACE(i);
            const auto unit = full.next();
            const auto header = scan.next();
            ASSERT_TRUE(unit);
            ASSERT_TRUE(header);
            EXPECT_EQ(unit->data, units[i]);
            EXPECT_LT(header->data.size(), units[i].size());
            EXPECT_EQ(header->offset, unit->offset);
            for (const auto* read : {&*unit, &*header}) {
                EXPECT_EQ(read->number, static_cast<long long>(i));
                EXPECT_EQ(read->container_pts, stream.pts[i]);
                EXPECT_EQ(read->index, !raw && i == 2 ? 1 : 0);
                EXPECT_EQ(read->kind.closed_key, i == 0);
                EXPECT_EQ(read->kind.open_key, i == 3);
                EXPECT_EQ(read->kind.leading, i == 3);
            }
            headers[i] = *header;
        }
        EXPECT_FALSE(full.next());
        EXPECT_FALSE(scan.next());

        // Start inside the two-unit block. A fresh reader and one at EOF
        // must recover both the requested unit and the next block's clock.
        av2::Reader fresh(path);
        for (auto* reader : {&fresh, &full}) {
            SCOPED_TRACE(reader == &fresh ? "fresh" : "after EOF");
            reader->seek(headers[2]);
            for (std::size_t i = 2; i < units.size(); ++i) {
                const auto again = reader->next();
                ASSERT_TRUE(again) << i;
                EXPECT_EQ(again->number, headers[i].number);
                EXPECT_EQ(again->data, units[i]);
                EXPECT_EQ(again->container_pts, stream.pts[i]);
            }
            EXPECT_FALSE(reader->next());
        }
    }
}

TEST(Av2Stream, ReadersStopAtTheLastCompleteBlock) {
    const test::Folder folder;
    Bytes cut = webm("V_AV2");
    cut.pop_back();
    write(folder / "cut.webm", cut);
    write(folder / "laced.webm", webm("V_AV2", Variant::laced));
    Bytes partial = ivf({key_unit, inter_unit});
    partial.pop_back();
    write(folder / "cut.ivf", partial);
    for (const std::string name : {"cut.webm", "laced.webm", "cut.ivf"}) {
        SCOPED_TRACE(name);
        av2::Reader reader(folder / name);
        expect_next(reader, key_unit);
        if (name != "cut.ivf") {
            expect_next(reader, inter_unit);
            expect_next(reader, other_inter);
        }
        EXPECT_FALSE(reader.next());
        EXPECT_FALSE(reader.next());
    }
    write(folder / "bad_colour.webm", webm("V_AV2", Variant::bad_colour));
    EXPECT_EQ(av2::Reader(folder / "bad_colour.webm").colour(), av2::Colour{});
}

// Carried settings must still own all their slots and must not come from
// a leading picture or repeat what the keyframe sends itself.
TEST(Av2Stream, AKeyframeCarriesTheSettingsSentBeforeIt) {
    const Bytes grain_01 = obu(ObuType::film_grain, {0x03, 0xa1});  // slots 0 and 1
    const Bytes grain_0 = obu(ObuType::film_grain, {0x01, 0xb2});   // slot 0
    const Bytes grain_leading = obu(ObuType::film_grain, {0x04, 0xc3});
    const Bytes header_1 = obu(ObuType::multi_frame_header, {0xc0});  // uvlc() 0 and 0: id 1
    const std::vector<Bytes> units{
        joined({key_unit, grain_01, header_1}),
        inter_unit,
        key_unit,  // carries grain_01 and header_1
        joined({delimiter, grain_0, regular}),
        joined({open_unit, grain_leading}),
        key_unit,  // carries header_1 and grain_0 (grain_01 is partly set again)
        joined({key_unit, grain_0}),  // carries header_1 alone: it sends grain_0 again
    };
    const test::Folder folder;
    write(folder / "a.ivf", ivf(units));
    const auto keyframes = av2::closed_keyframes(folder / "a.ivf");
    ASSERT_TRUE(keyframes);
    ASSERT_EQ(keyframes->size(), 4u);
    const std::vector<Bytes> carried{{}, joined({grain_01, header_1}), joined({header_1, grain_0}), header_1};
    const std::array numbers{0, 2, 5, 6};
    for (std::size_t i = 0; i < keyframes->size(); i++) {
        const av2::TemporalUnit& key = (*keyframes)[i];
        EXPECT_EQ(key.number, numbers[i]);
        EXPECT_EQ(key.carried ? *key.carried : Bytes{}, carried[i]) << "key " << key.number;
    }

    EXPECT_EQ(av2::closed_keyframes(folder / "a.ivf"), keyframes);
    {
        av2::Reader reader(folder / "a.ivf");
        reader.seek((*keyframes)[2]);
        expect_next(reader, joined({delimiter, sequence, header_1, grain_0, closed}));
        expect_next(reader, units[6]);  // once only
        reader.seek(keyframes->front());
        expect_next(reader, units[0]);
    }
    {
        // Unit 4 is an open key. Begin at closed key 2 with its settings restored.
        // The IVF uses three 1/50 s ticks per picture, the decoder one tick per unit.
        frames_parts::Av2PacketSource packets(folder / "a.ivf", {3, 50}, 0.24);
        packets.start();
        EXPECT_EQ(packets.wait_time_base(CancelToken()), (Rational{3, 50}));
        const Bytes first = joined({delimiter, sequence, grain_01, header_1, closed});
        Bytes data;
        long long pts = 0;
        int flags = 0;
        for (std::size_t i = 2; i < units.size(); ++i) {
            SCOPED_TRACE(i);
            ASSERT_TRUE(packets.next(data, pts, flags));
            EXPECT_EQ(data, i == 2 ? first : units[i]);
            EXPECT_EQ(pts, static_cast<long long>(i) - 4);
            EXPECT_EQ(flags, i == 2 || i >= 5 ? frames_parts::key_flag : 0);
        }
        EXPECT_FALSE(packets.next(data, pts, flags));
    }
    // Change the size so invalidation does not depend on the filesystem clock.
    write(folder / "a.ivf", ivf({key_unit, inter_unit, key_unit}));
    EXPECT_EQ(av2::closed_keyframes(folder / "a.ivf")->size(), 2u);
}

TEST(Av2Stream, PreviewDistinguishesNoEarlierClosedKeyFromAnUnreadableStream) {
    const test::Folder folder;
    VideoInfo info;
    info.codec_name = "av2";
    info.fps = 50.0 / 3;
    info.path = folder / "late.ivf";
    write(info.path, ivf({open_unit, key_unit}));
    const auto keys = av2::closed_keyframes(info.path);
    ASSERT_EQ(keys->size(), 1u);
    ASSERT_EQ(keys->front().number, 1);
    std::string why;
    const auto unexpected = [](int, int, std::string_view) -> unsigned char* {
        ADD_FAILURE() << "unexpected preview allocation";
        return nullptr;
    };
    const auto preview = [&] { return av2_keyframe_luma(info, 0, [] { return false; }, unexpected, why); };
    EXPECT_EQ(preview(), KeyframeLuma::none);

    Bytes av1 = ivf({key_unit});
    av1[11] = '1';  // "AV01"
    info.path = folder / "av1.ivf";
    write(info.path, av1);
    EXPECT_EQ(av2::container_of(info.path), std::nullopt);
    EXPECT_THROW(av2::Reader{info.path}, av2::Av2StreamError);
    EXPECT_EQ(preview(), KeyframeLuma::refused);
    EXPECT_TRUE(why.starts_with("the AV2 video could not be read")) << why;
}

TEST(Av2Stream, RejectsUnsupportedCodecsAndEncodedTracks) {
    const test::Folder folder;
    write(folder / "hevc.bin", {0, 0, 0, 1, 0x40, 0x01, 0x0c});
    // AV1 Section 5 and Annex B.
    write(folder / "av1.obu", {0x12, 0x00, 0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc4, 0xff, 0xdf, 0x00});
    write(folder / "av1_annexb.obu", {0x10, 0x0e, 0x01, 0x10, 0x0a, 0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc4});
    write(folder / "encoded.webm", webm("V_AV2", Variant::encoded));
    write(folder / "av1.webm", webm("V_AV1"));
    for (const char* name : {"hevc.bin", "av1.obu", "av1_annexb.obu", "encoded.webm", "av1.webm"}) {
        EXPECT_EQ(av2::container_of(folder / name), std::nullopt) << name;
        EXPECT_THROW(av2::Reader(folder / name), av2::Av2StreamError) << name;
    }
}

// An IVF record without data holds no picture and does not end the file, and a
// reserved OBU before a frame's temporal delimiter belongs to its unit.
TEST(Av2Stream, EmptyIvfRecordsAndLeadingReservedObusAddNoUnits) {
    const test::Folder folder;
    const Bytes led = joined({obu(av2::ObuType::reserved), inter_unit});
    write(folder / "a.ivf", ivf({{}, key_unit, {}, led, other_inter}));
    av2::Reader reader(folder / "a.ivf");
    expect_next(reader, key_unit);
    const auto middle = reader.next();
    ASSERT_TRUE(middle);
    EXPECT_EQ(middle->data, led);
    EXPECT_EQ(middle->container_pts, 9);
    expect_next(reader, other_inter);
    EXPECT_FALSE(reader.next());
    reader.seek(*middle);
    expect_next(reader, led);
    expect_next(reader, other_inter);
}

TEST(Av2Stream, RawTruncationDropsTheLastUnitButZeroPaddingDoesNot) {
    const test::Folder folder;
    const auto check = [&](const Bytes& bytes, int expected) {
        write(folder / "raw.obu", bytes);
        for (const auto mode : {av2::Payloads::read, av2::Payloads::skipped}) {
            SCOPED_TRACE(mode == av2::Payloads::read ? "full" : "headers");
            av2::Reader reader(folder / "raw.obu", mode);
            for (int i = 0; i < expected; ++i) {
                ASSERT_TRUE(reader.next()) << i;
            }
            EXPECT_FALSE(reader.next());
        }
    };
    Bytes stream = joined({key_unit, inter_unit, other_inter});
    check(stream, 3);
    check(joined({stream, Bytes(40)}), 3);
    for (std::size_t cut = 1; cut <= other_inter.size() - delimiter.size(); ++cut) {
        SCOPED_TRACE(cut);
        stream.pop_back();
        check(stream, 2);
    }
    const Bytes layers = joined({delimiter, obu(ObuType::layer_configuration, Bytes(30)), obu(ObuType::operating_points, {1})});
    write(folder / "layers.obu", joined({layers, sequence}));
    EXPECT_EQ(av2::container_of(folder / "layers.obu"), av2::Container::section5);
    write(folder / "none.obu", joined({layers, obu(av2::ObuType::closed_loop_key, {1, 2})}));
    EXPECT_FALSE(av2::container_of(folder / "none.obu"));
}

// avmenc decodes four pictures ahead. The next two shown are stamped 5 and 4.
TEST(Av2Stream, PicturesAreTimedInDisplayOrder) {
    Av2DisplayOrder order;
    order.fed(0);
    EXPECT_EQ(order.shown(), 0);
    for (long long unit = 1; unit <= 5; unit++) {
        order.fed(unit);
    }
    EXPECT_EQ(order.shown(), 1);  // the decoder's stamp 5
    EXPECT_EQ(order.shown(), 2);  // the decoder's stamp 4
    order.clear();
    EXPECT_EQ(order.shown(), std::nullopt);  // more pictures than units
    order.fed(8);
    EXPECT_EQ(order.shown(), 8);
}

TEST(Av2Stream, OnlyUnspecifiedColoursFallBackToTheContainer) {
    EXPECT_FALSE(splot_says_colour(SplotColor{2, 2, 2, 0}));
    EXPECT_TRUE(splot_says_colour(SplotColor{2, 2, 2, 1}));
    EXPECT_TRUE(splot_says_colour(SplotColor{9, 16, 9, 0}));
    const av2::Colour none, hdr{9, 16, 9, true}, sdr{1, 1, 1, false};
    EXPECT_EQ(av2_colour(none, hdr), hdr);
    EXPECT_EQ(av2_colour(sdr, hdr), sdr);
    EXPECT_EQ(av2_colour({2, 16, 2, false}, hdr), (av2::Colour{9, 16, 9, false}));
    EXPECT_EQ(av2_colour(none, none), none);
}

TEST(Av2Stream, AStatedFrameDurationThatFitsTheTimesGivesTheRate) {
    const Rational ms{1, 1000};
    EXPECT_EQ(av2_frame_rate(23, 383, ms, 16'666'667), 60.0);
    EXPECT_EQ(av2_frame_rate(23, 383, ms, 16'666'666), 60.0);  // as FFmpeg cuts it
    EXPECT_EQ(av2_frame_rate(23, 959, ms, 41'708'333), 24000.0 / 1001);
    EXPECT_EQ(av2_frame_rate(0, 0, ms, 41'666'667), 24.0);  // a single picture
    EXPECT_NEAR(av2_frame_rate(23, 383, ms, 33'333'333), 60.052, 0.001);  // the times say otherwise
    EXPECT_NEAR(av2_frame_rate(23, 383, ms, 0), 60.052, 0.001);
    for (long long pictures = 1; pictures < 300; pictures++) {
        ASSERT_EQ(av2_frame_rate(pictures, pictures, {1, 60}, 0), 60.0) << pictures;
    }
}

// The frame rate comes from the picture the last packet shows: a stream can end
// with pictures decoded before it and shown after it, without packets of their own.
TEST(Av2Stream, ThePicturesBeforeTheLastPacketAreCountedAsShown) {
    // SVT-AV2's packets: picture 0, then one for every second picture.
    const auto packets = [](long long last, double ticks) {
        std::vector<long long> times{0};
        for (long long picture = 1; picture <= last; picture += 2) {
            times.push_back(std::llround(static_cast<double>(picture) * ticks));
        }
        return times;
    };
    for (const double ticks : {1.0, 1000.0 / 24}) {  // IVF's at one a picture; Matroska's rounded milliseconds
        EXPECT_EQ(pictures_before_last_packet(packets(31, ticks), 32), 31) << ticks;  // 33 pictures, the last waiting
        EXPECT_EQ(pictures_before_last_packet(packets(47, ticks), 47), 47) << ticks;  // 48, none waiting
    }
    EXPECT_EQ(pictures_before_last_packet(std::vector<long long>{0, 1, 3, 4}, 5), 4);  // 5 is a quarter picture off
    EXPECT_EQ(pictures_before_last_packet(std::vector<long long>{0, 40, 97, 130, 211, 240}, 5), 5);  // variable rate
    EXPECT_EQ(pictures_before_last_packet(std::vector<long long>{0}, 0), 0);
}

TEST(Av2Stream, AnAppWithoutSplotSaysSo) {
    const test::Folder folder;
    std::filesystem::create_directories(folder / "resources");
    write(folder / "a.ivf", ivf({key_unit, inter_unit}));
    const test::ScopedVariable resources("VML_RESOURCES", platform::path_text(folder / "resources"));
    try {
        av2_probe_task({{"path", platform::path_text(folder / "a.ivf")}});
        FAIL() << "probed without splot";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "splot is not bundled");
    }
}

// The AV2 reader (av2_stream.h) on streams made here: the OBUs of four
// temporal units, in AOM's IVF and in WebM (two of them in one frame or
// block, as avmenc writes them) and as a Section 5 stream; the display
// times of the decoder's pictures (av2/display_order.h); where splot's
// pictures start (av2/splot_api.h); and the probe's frame rate and its
// refusal where splot is not bundled (av2_probe.h).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "av2/display_order.h"
#include "av2/splot_api.h"
#include "test_scopes.h"
#include "vml/av2_probe.h"
#include "vml/av2_stream.h"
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
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

// How a Matroska element's size is written: in one byte, two or eight (as
// libwebm writes them), or unknown (all ones, as a live stream writes it).
enum class Size { one, two, eight, unknown };

// A Matroska element: its ID's bytes, its size, its contents.
Bytes element(std::uint32_t id, const Bytes& contents, Size size = Size::one) {
    Bytes bytes;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if ((id >> shift) != 0) {
            bytes.push_back(static_cast<std::uint8_t>(id >> shift));
        }
    }
    const std::uint64_t length = contents.size();
    switch (size) {
        case Size::one:
            bytes.push_back(static_cast<std::uint8_t>(0x80 | length));
            break;
        case Size::two:
            bytes.insert(bytes.end(), {static_cast<std::uint8_t>(0x40 | (length >> 8)), static_cast<std::uint8_t>(length)});
            break;
        case Size::eight:
            bytes.push_back(0x01);
            for (int shift = 48; shift >= 0; shift -= 8) {
                bytes.push_back(static_cast<std::uint8_t>(length >> shift));
            }
            break;
        case Size::unknown:
            bytes.insert(bytes.end(), {0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
            break;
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

const Bytes key_unit = joined({obu(av2::ObuType::temporal_delimiter), obu(av2::ObuType::sequence_header, {1, 2}),
                               obu(av2::ObuType::closed_loop_key, {0xaa, 0xbb})});
const Bytes inter_unit = joined({obu(av2::ObuType::temporal_delimiter), obu(static_cast<av2::ObuType>(7), {0x00})});
const Bytes other_inter = joined({obu(av2::ObuType::temporal_delimiter), obu(static_cast<av2::ObuType>(7), {0x05})});
const Bytes open_unit = joined({obu(av2::ObuType::temporal_delimiter), obu(av2::ObuType::open_loop_key, {0x01}),
                                obu(av2::ObuType::leading_tile_group, {0x02})});

// What a test WebM file holds beyond the four units.
enum class Variant { plain, encoded, laced, bad_colour };

// A WebM file with the four units at 1 ms ticks, as libwebm lays it out: a
// SeekHead, a Void, its Info, its Tracks and its Tags before the first
// cluster. A soundtrack (track 2) comes before the AV2 track (1, of `codec`;
// with ContentEncodings in Variant::encoded), which states 24000/1001 fps and
// an HDR colour (malformed in Variant::bad_colour). The AV2 track's blocks are a
// simple block in a first cluster (8-byte size, with a CRC-32, the
// soundtrack's block and a Void element) and, in a second cluster of unknown
// size, as a live stream writes, a block group with two units and a simple
// block 40 ticks after it (laced in Variant::laced).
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

// A WebM file's AV2 units come from its AV2 track's blocks alone, numbered,
// with their block's time in its ticks; one sought again comes again, after
// the end of the file too, and those after it are timed by their cluster
// still. A laced block, or one cut short, ends the file before it. A
// Matroska file whose frames are encoded, or with no AV2 track, is no AV2
// stream.
TEST(Av2Stream, ReadsAndSeeksTheUnitsOfAWebmFile) {
    const test::Folder folder;
    write(folder / "a.webm", webm("V_AV2"));
    av2::Reader reader(folder / "a.webm");
    EXPECT_EQ(reader.container(), av2::Container::matroska);
    EXPECT_EQ(reader.width(), 64);
    EXPECT_EQ(reader.height(), 48);
    EXPECT_EQ(reader.time_base(), (Rational{1, 1000}));
    EXPECT_EQ(reader.frame_duration_ns(), 41708125);
    EXPECT_EQ(reader.colour(), (av2::Colour{9, 16, 9, true}));
    const std::vector<Bytes> units{key_unit, inter_unit, other_inter, open_unit};
    const std::vector<long long> pts{0, 40, 40, 80};
    std::optional<av2::TemporalUnit> third;
    for (long long number = 0; number < 4; number++) {
        const std::optional<av2::TemporalUnit> unit = reader.next();
        ASSERT_TRUE(unit);
        EXPECT_EQ(unit->data, units[number]);
        EXPECT_EQ(unit->number, number);
        EXPECT_EQ(unit->container_pts, pts[number]);
        EXPECT_EQ(unit->kind.closed_key, number == 0);
        if (number == 2) {
            third = unit;
        }
    }
    EXPECT_FALSE(reader.next());
    reader.seek(*third);
    const std::optional<av2::TemporalUnit> again = reader.next();
    ASSERT_TRUE(again);
    EXPECT_EQ(again->number, 2);
    EXPECT_EQ(again->data, other_inter);
    const std::optional<av2::TemporalUnit> last = reader.next();
    ASSERT_TRUE(last);
    EXPECT_EQ(last->container_pts, 80);

    Bytes cut = webm("V_AV2");
    cut.resize(cut.size() - 1);
    write(folder / "cut.webm", cut);
    write(folder / "laced.webm", webm("V_AV2", Variant::laced));
    for (const char* name : {"cut.webm", "laced.webm"}) {
        av2::Reader ended(folder / name);
        for (int count = 0; count < 3; count++) {
            EXPECT_TRUE(ended.next()) << name;
        }
        EXPECT_FALSE(ended.next()) << name;
        EXPECT_FALSE(ended.next()) << name;  // and stays ended
    }
    write(folder / "bad_colour.webm", webm("V_AV2", Variant::bad_colour));
    EXPECT_EQ(av2::Reader(folder / "bad_colour.webm").colour(), av2::Colour{});
    write(folder / "encoded.webm", webm("V_AV2", Variant::encoded));
    write(folder / "av1.webm", webm("V_AV1"));
    for (const char* name : {"encoded.webm", "av1.webm"}) {
        EXPECT_EQ(av2::container_of(folder / name), std::nullopt) << name;
    }
}

// A scan of the OBUs' headers alone gives each unit as a full read does,
// but for its payloads: its number, time, kind, and where a seek goes; and a
// file's keyframes are scanned for once.
TEST(Av2Stream, AScanOfTheHeadersGivesTheUnitsOfAFullRead) {
    const test::Folder folder;
    write(folder / "a.ivf", ivf({key_unit, joined({inter_unit, other_inter}), open_unit}));
    write(folder / "a.obu", joined({key_unit, inter_unit, other_inter, open_unit}));
    write(folder / "a.webm", webm("V_AV2"));
    for (const char* name : {"a.ivf", "a.obu", "a.webm"}) {
        av2::Reader full(folder / name);
        av2::Reader scan(folder / name, av2::Payloads::skipped);
        while (const std::optional<av2::TemporalUnit> unit = full.next()) {
            const std::optional<av2::TemporalUnit> scanned = scan.next();
            ASSERT_TRUE(scanned) << name;
            EXPECT_EQ(scanned->number, unit->number) << name;
            EXPECT_EQ(scanned->container_pts, unit->container_pts) << name;
            EXPECT_EQ(scanned->offset, unit->offset) << name;
            EXPECT_EQ(scanned->index, unit->index) << name;
            EXPECT_EQ(scanned->kind.closed_key, unit->kind.closed_key) << name;
            EXPECT_EQ(scanned->kind.open_key, unit->kind.open_key) << name;
            EXPECT_EQ(scanned->kind.leading, unit->kind.leading) << name;
            EXPECT_LT(scanned->data.size(), unit->data.size()) << name;
        }
        EXPECT_FALSE(scan.next()) << name;
    }

    // Its closed-loop keyframes, kept: the same list again, until the file is
    // written again.
    const std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes = av2::closed_keyframes(folder / "a.ivf");
    ASSERT_EQ(keyframes->size(), 1u);
    EXPECT_EQ(keyframes->front().number, 0);
    EXPECT_EQ(av2::closed_keyframes(folder / "a.ivf"), keyframes);
    write(folder / "a.ivf", ivf({key_unit, inter_unit, key_unit}));
    EXPECT_EQ(av2::closed_keyframes(folder / "a.ivf")->size(), 2u);
}

// Each unit comes whole, in order, numbered, with its frame's time and what
// its OBUs say: a closed-loop keyframe, two pictures that need the ones
// before (one IVF frame), an open-loop keyframe with its leading picture.
TEST(Av2Stream, ReadsTheUnitsOfAnIvfFileAndASection5Stream) {
    const test::Folder folder;
    write(folder / "a.ivf", ivf({key_unit, joined({inter_unit, other_inter}), open_unit}));
    write(folder / "a.obu", joined({key_unit, inter_unit, other_inter, open_unit}));
    for (const char* name : {"a.ivf", "a.obu"}) {
        av2::Reader reader(folder / name);
        const bool is_ivf = reader.container() == av2::Container::ivf;
        EXPECT_EQ(is_ivf, std::string(name) == "a.ivf");
        EXPECT_EQ(reader.width(), is_ivf ? 64 : 0);
        EXPECT_EQ(reader.time_base(), (is_ivf ? Rational{1, 50} : Rational{1, 1}));
        const std::vector<Bytes> units{key_unit, inter_unit, other_inter, open_unit};
        const std::vector<long long> ivf_pts{0, 3, 3, 6};
        const std::vector<int> ivf_index{0, 0, 1, 0};
        for (long long number = 0; number < 4; number++) {
            const std::optional<av2::TemporalUnit> unit = reader.next();
            ASSERT_TRUE(unit) << name;
            EXPECT_EQ(unit->data, units[number]) << name;
            EXPECT_EQ(unit->number, number) << name;
            EXPECT_EQ(unit->container_pts, is_ivf ? ivf_pts[number] : number) << name;
            EXPECT_EQ(unit->index, is_ivf ? ivf_index[number] : 0) << name;
            EXPECT_EQ(unit->kind.closed_key, number == 0) << name;
            EXPECT_EQ(unit->kind.open_key, number == 3) << name;
            EXPECT_EQ(unit->kind.leading, number == 3) << name;
        }
        EXPECT_FALSE(reader.next()) << name;
    }
}

// A unit sought again comes again, numbered as before, from any reader of
// the file: the second unit of an IVF frame, a Section 5 unit.
TEST(Av2Stream, ASeekGivesTheUnitAgain) {
    const test::Folder folder;
    write(folder / "a.ivf", ivf({key_unit, joined({inter_unit, other_inter}), open_unit}));
    write(folder / "a.obu", joined({key_unit, inter_unit, other_inter, open_unit}));
    for (const char* name : {"a.ivf", "a.obu"}) {
        av2::Reader first(folder / name);
        std::optional<av2::TemporalUnit> third;
        while (std::optional<av2::TemporalUnit> unit = first.next()) {
            if (unit->number == 2) {
                third = unit;
            }
        }
        ASSERT_TRUE(third) << name;
        av2::Reader second(folder / name);
        second.seek(*third);
        const std::optional<av2::TemporalUnit> again = second.next();
        ASSERT_TRUE(again) << name;
        EXPECT_EQ(again->number, 2) << name;
        EXPECT_EQ(again->data, other_inter) << name;
        first.seek(*third);  // after the end of the file too
        EXPECT_EQ(first.next()->number, 2) << name;
        EXPECT_EQ(first.next()->number, 3) << name;
    }
}

// A closed-loop keyframe carries the settings a decoder keeps that were sent
// before it (film grain models, quantization matrices, multi-frame headers),
// each the last to set all of its slots, and a seek to it puts them in after
// its sequence header: not one set partly again since, one a leading picture
// sent, or one the keyframe sends again itself.
TEST(Av2Stream, AKeyframeCarriesTheSettingsSentBeforeIt) {
    using av2::ObuType;
    const Bytes grain_01 = obu(ObuType::film_grain, {0x03, 0xa1});  // slots 0 and 1
    const Bytes grain_0 = obu(ObuType::film_grain, {0x01, 0xb2});   // slot 0
    const Bytes grain_leading = obu(ObuType::film_grain, {0x04, 0xc3});
    const Bytes header_1 = obu(ObuType::multi_frame_header, {0xc0});  // uvlc() 0 and 0: id 1
    const Bytes regular = obu(static_cast<ObuType>(7), {0x00});
    const Bytes td = obu(ObuType::temporal_delimiter);
    const Bytes sh = obu(ObuType::sequence_header, {1, 2});
    const Bytes clk = obu(ObuType::closed_loop_key, {0xaa, 0xbb});
    const std::vector<Bytes> units{
        joined({td, sh, clk, grain_01, header_1}),
        inter_unit,
        key_unit,  // carries grain_01 and header_1
        joined({td, grain_0, regular}),
        joined({td, obu(ObuType::open_loop_key, {0x01}), obu(ObuType::leading_tile_group, {0x02}), grain_leading}),
        key_unit,  // carries header_1 and grain_0 (grain_01 is partly set again)
        joined({td, sh, clk, grain_0}),  // carries header_1 alone: it sends grain_0 again
    };
    const test::Folder folder;
    write(folder / "a.ivf", ivf(units));
    const std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes = av2::closed_keyframes(folder / "a.ivf");
    ASSERT_EQ(keyframes->size(), 4u);
    const std::vector<Bytes> carried{{}, joined({grain_01, header_1}), joined({header_1, grain_0}), header_1};
    for (std::size_t i = 0; i < keyframes->size(); i++) {
        const av2::TemporalUnit& key = (*keyframes)[i];
        EXPECT_EQ(key.carried ? *key.carried : Bytes{}, carried[i]) << "key " << key.number;
    }

    av2::Reader reader(folder / "a.ivf");
    reader.seek((*keyframes)[2]);
    EXPECT_EQ(reader.next()->data, joined({td, sh, header_1, grain_0, clk}));
    EXPECT_EQ(reader.next()->data, units[6]);  // once only
    reader.seek((*keyframes)[0]);
    EXPECT_EQ(reader.next()->data, units[0]);
}

// A file cut inside a frame ends at the frame before; a file of another form,
// IVF of another codec or AV1's raw streams, is no AV2 stream.
TEST(Av2Stream, ACutFileEndsAtItsLastWholeFrameAndOtherFilesAreRefused) {
    const test::Folder folder;
    Bytes cut = ivf({key_unit, inter_unit});
    cut.resize(cut.size() - 1);
    write(folder / "cut.ivf", cut);
    av2::Reader reader(folder / "cut.ivf");
    EXPECT_TRUE(reader.next());
    EXPECT_FALSE(reader.next());

    Bytes av1 = ivf({key_unit});
    av1[11] = '1';  // "AV01"
    write(folder / "av1.ivf", av1);
    write(folder / "hevc.bin", {0, 0, 0, 1, 0x40, 0x01, 0x0c});
    // AV1's raw streams: Section 5 (its temporal delimiter's header 0x12,
    // then its size, then the sequence header's 0x0A) and Annex B (the sizes
    // of a temporal unit, a frame and an OBU, then the delimiter).
    write(folder / "av1.obu", {0x12, 0x00, 0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc4, 0xff, 0xdf, 0x00});
    write(folder / "av1_annexb.obu", {0x10, 0x0e, 0x01, 0x10, 0x0a, 0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc4});
    for (const char* name : {"av1.ivf", "hevc.bin", "av1.obu", "av1_annexb.obu"}) {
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
    std::vector<av2::TemporalUnit> units;
    while (std::optional<av2::TemporalUnit> unit = reader.next()) {
        units.push_back(std::move(*unit));
    }
    ASSERT_EQ(units.size(), 3u);
    EXPECT_EQ(units[1].data, led);
    EXPECT_EQ(units[1].container_pts, 9);
    reader.seek(units[1]);
    EXPECT_EQ(reader.next()->data, led);
    EXPECT_EQ(reader.next()->data, other_inter);
}

// A raw stream cut inside a unit ends before it, read whole or by its headers;
// zeros after its last unit take nothing from it. It may have layer and
// operating point OBUs before its sequence header, and is no AV2 without one.
TEST(Av2Stream, ARawStreamEndsAtItsLastWholeUnit) {
    const test::Folder folder;
    const auto units_in = [&](const Bytes& bytes, av2::Payloads payloads) {
        write(folder / "raw.obu", bytes);
        av2::Reader reader(folder / "raw.obu", payloads);
        int units = 0;
        while (reader.next()) {
            units++;
        }
        return units;
    };
    const Bytes three = joined({key_unit, inter_unit, other_inter});
    for (const av2::Payloads payloads : {av2::Payloads::read, av2::Payloads::skipped}) {
        EXPECT_EQ(units_in(three, payloads), 3);
        EXPECT_EQ(units_in(joined({three, Bytes(40)}), payloads), 3);
        // Inside the last unit's picture, then right after its delimiter
        for (std::size_t cut = 1; cut <= other_inter.size() - 2; cut++) {
            EXPECT_EQ(units_in(Bytes(three.begin(), three.end() - static_cast<std::ptrdiff_t>(cut)), payloads), 2) << cut;
        }
    }
    const Bytes layers = joined({obu(av2::ObuType::temporal_delimiter), obu(av2::ObuType::layer_configuration, Bytes(30)),
                                 obu(av2::ObuType::operating_points, {1})});
    write(folder / "layers.obu", joined({layers, obu(av2::ObuType::sequence_header, {1, 2})}));
    EXPECT_EQ(av2::container_of(folder / "layers.obu"), av2::Container::section5);
    write(folder / "none.obu", joined({layers, obu(av2::ObuType::closed_loop_key, {1, 2})}));
    EXPECT_FALSE(av2::container_of(folder / "none.obu"));
}

// The decoder's pictures come in display order, each with the stamp of the
// unit that decoded it, as dav2d gave them for avmenc's 20-picture test stream: the
// first unit's picture at once, nothing for the next four (decoded ahead),
// then two pictures after the sixth, stamped 5 and 4. Each is due at the
// smallest stamp not yet given; after a seek, at the new units' stamps.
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

// A splot picture says its colour where its codes are not all 2
// (unspecified) or its range is full.
TEST(Av2Stream, SplotsPicturesSayTheirColour) {
    EXPECT_FALSE(splot_says_colour(SplotColor{2, 2, 2, 0}));
    EXPECT_TRUE(splot_says_colour(SplotColor{2, 2, 2, 1}));
    EXPECT_TRUE(splot_says_colour(SplotColor{9, 16, 9, 0}));
}

// The container's colour is used for what the stream leaves unspecified, its
// range only where the stream states nothing.
TEST(Av2Stream, TheContainersColourFillsWhatTheStreamLeavesOut) {
    const av2::Colour none, hdr{9, 16, 9, true}, sdr{1, 1, 1, false};
    EXPECT_EQ(av2_colour(none, hdr), hdr);
    EXPECT_EQ(av2_colour(sdr, hdr), sdr);
    EXPECT_EQ(av2_colour({2, 16, 2, false}, hdr), (av2::Colour{9, 16, 9, false}));
    EXPECT_EQ(av2_colour(none, none), none);
}

// Matroska's times are whole milliseconds, so the rate comes from the frame
// duration it states where the times agree with that, and is exact: a second
// starts on the picture it should.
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

// Where splot is not bundled, an AV2 video is refused by that name,
// as the software decoder refuses it, not by the loader's error and paths.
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

// native/software/planar_pictures.h and the crops beside it: VideoToolbox's 4:2:2 pictures (P210: U
// and V interleaved, samples in the top bits) against the same picture as
// FFmpeg's decoder gives it (planar, samples in the low bits), which must be
// handed back as the same bytes; and 8-bit and 4:4:4 pictures.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define NVF_API extern "C"  // nothing is exported from here (MSVC refuses it after decoder_abi.h's declarations)
#include "packed_pictures.h"
#include "software/biplanar_crop.h"
#include "software/planar_crop.h"
#include "software/planar_pictures.h"

namespace {

constexpr int width = 96, height = 64;

// One 10-bit 4:2:2 picture in both layouts, their rows padded.
struct Picture {
    static constexpr int planar_pitch = width + 16, p210_pitch = width + 8;  // samples
    std::vector<std::uint16_t> planes[3], luma, chroma;

    Picture() : luma(p210_pitch * height), chroma(p210_pitch * height) {
        std::mt19937 random(11);
        for (int c = 0; c < 3; c++) {
            planes[c].resize(planar_pitch * height);
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < (c ? width / 2 : width); x++) {
                    const auto sample = static_cast<std::uint16_t>(random() % 1024);
                    planes[c][y * planar_pitch + x] = sample;
                    (c ? chroma : luma)[y * p210_pitch + (c ? 2 * x + c - 1 : x)] =
                        static_cast<std::uint16_t>(sample << 6);
                }
            }
        }
    }

    CroppedPicture planar_crop(const Params& p) {
        std::uint8_t* rows[3];
        for (int c = 0; c < 3; c++) rows[c] = reinterpret_cast<std::uint8_t*>(planes[c].data());
        const std::ptrdiff_t pitches[3] = {planar_pitch * 2, planar_pitch * 2, planar_pitch * 2};
        return crop_picture(p, rows, pitches, CHROMA_422);
    }

    CroppedPicture p210_crop(const Params& p) const {
        return crop_biplanar(p, reinterpret_cast<const std::uint8_t*>(luma.data()), p210_pitch * 2,
                             reinterpret_cast<const std::uint8_t*>(chroma.data()), p210_pitch * 2, CHROMA_422);
    }
};

// `crop` as the decoder hands it back for `p`: its chroma made 4:2:0 first
// where `out_chroma` is, then copied, or scaled in one step or two.
std::vector<std::uint8_t> handed_back(const Params& p, CroppedPicture crop, int out_chroma) {
    std::vector<std::uint8_t> made, via, out(frame_bytes(p, out_chroma));
    if (out_chroma != crop.chroma && !p.luma_only) {
        PlaneScaler halver;
        prepare_halver(p, halver, crop.chroma);
        make_420_chroma(p, halver, crop, made);
        crop = with_420_chroma(p, crop, &made);
    }
    if (!is_scaled(p)) {
        convert_planar(p, crop, out.data());
        return out;
    }
    PlaneScaler scaler, second;
    if (two_steps(p)) {
        const Params first = first_step(p);
        via.resize(frame_bytes(first, crop.chroma));
        EXPECT_TRUE(prepare_scaler(first, scaler, crop.chroma));
        EXPECT_TRUE(prepare_scaler(second_step(p), second, crop.chroma));
        scale_planar(first, scaler, crop, via.data());
        scale_via(p, second, via.data(), crop.chroma, out.data());
    } else {
        EXPECT_TRUE(prepare_scaler(p, scaler, crop.chroma));
        scale_planar(p, scaler, crop, out.data());
    }
    return out;
}

// U and V alone (convert_chroma), `bytes` of both, one after the other.
std::vector<std::uint8_t> chroma_alone(const Params& p, const CroppedPicture& crop, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    convert_chroma(p, crop, out.data(), out.data() + bytes / 2);
    return out;
}

// The picture's three planes, each `width` x `height` as a 4:4:4 one's: 8-bit samples, or 10-bit ones four times as high.
template <typename Sample>
struct EqualSized {
    std::vector<Sample> planes[3];

    explicit EqualSized(bool same_planes) {
        std::mt19937 random(5);
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < width * height; i++) {
                const unsigned value = random() % 256;
                planes[c].push_back(c > 0 && same_planes ? planes[0][static_cast<std::size_t>(i)]
                                                         : static_cast<Sample>(value * (sizeof(Sample) == 2 ? 4 : 1)));
            }
        }
    }

    CroppedPicture crop(const Params& p, int chroma) {
        std::uint8_t* rows[3];
        for (int c = 0; c < 3; c++) rows[c] = reinterpret_cast<std::uint8_t*>(planes[c].data());
        constexpr std::ptrdiff_t pitch = width * sizeof(Sample);
        const std::ptrdiff_t pitches[3] = {pitch, pitch, pitch};
        return crop_picture(p, rows, pitches, chroma);
    }
};

// A whole picture of `bit_depth`, as it is, scaled in `steps`.
Params whole(int bit_depth, int steps) {
    Params p{};
    p.bit_depth = bit_depth;
    p.width = p.crop_w = width;
    p.height = p.crop_h = height;
    p.shift = bit_depth > 8 ? 6 : 0;
    p.scaler = SCALER_BICUBIC;
    p.rounding = ROUNDING_X86;
    if (steps > 0) {
        p.out_w = 70;
        p.out_h = 38;
    }
    if (steps == 2) {
        p.via_w = 48;
        p.via_h = 26;
    }
    return p;
}

}  // namespace

// The luma alone, 4:2:0 and the 4:2:2 itself; whole and cropped; as it is,
// scaled, and scaled in two steps; samples in the low bits and the top ones.
TEST(PlanarPictures, AP210PictureIsHandedBackAsThePlanarOne) {
    Picture picture;
    for (const bool cropped : {false, true}) {
        for (const int steps : {0, 1, 2}) {
            for (const int shift : {0, 6}) {
                for (const int form : {0, 1, 2}) {
                    Params p = whole(10, steps);
                    p.shift = shift;
                    p.rounding = ROUNDING_ARM64;
                    p.luma_only = form == 0;
                    if (cropped) {
                        p.crop_x = 6;
                        p.crop_y = 10;
                        p.crop_w = 82;
                        p.crop_h = 44;
                    }
                    const int out_chroma = form == 2 ? CHROMA_422 : CHROMA_420;
                    const std::vector<std::uint8_t> planar = handed_back(p, picture.planar_crop(p), out_chroma);
                    EXPECT_TRUE(std::any_of(planar.begin(), planar.end(), [](std::uint8_t byte) { return byte != 0; }));
                    EXPECT_EQ(handed_back(p, picture.p210_crop(p), out_chroma), planar)
                        << "cropped " << cropped << ", scalings " << steps << ", shift " << shift << ", form " << form;
                }
            }
        }
    }
}

// 4:4:4 handed back as it is: the chroma is scaled as the luma, rounding included, so three equal planes stay equal.
TEST(PlanarPictures, A444PicturesChromaIsScaledAsItsLuma) {
    EqualSized<std::uint8_t> picture(true);
    for (const int steps : {0, 1, 2}) {
        const Params p = whole(8, steps);
        const std::vector<std::uint8_t> out = handed_back(p, picture.crop(p, CHROMA_444), CHROMA_444);
        const auto plane = static_cast<std::ptrdiff_t>(out.size() / 3);
        const std::vector<std::uint8_t> luma(out.begin(), out.begin() + plane);
        EXPECT_EQ(std::vector<std::uint8_t>(out.begin() + plane, out.begin() + 2 * plane), luma) << steps;
        EXPECT_EQ(std::vector<std::uint8_t>(out.begin() + 2 * plane, out.end()), luma) << steps;
    }
}

// An 8-bit picture handed back as a 10-bit 4:2:0 one is its samples times four, whatever its chroma was: as the same
// picture decoded at 10 bits.
TEST(PlanarPictures, AWidenedPictureIsTheSameAtTenBits) {
    EqualSized<std::uint8_t> eight(false);
    EqualSized<std::uint16_t> ten(false);
    for (const int chroma : {CHROMA_422, CHROMA_444}) {
        for (const int steps : {0, 1, 2}) {
            const Params deep = whole(10, steps);
            Params widened = whole(8, steps);
            widened.widen = 1;
            EXPECT_EQ(handed_back(widened, eight.crop(widened, chroma), CHROMA_420),
                      handed_back(deep, ten.crop(deep, chroma), CHROMA_420))
                << "chroma " << chroma << ", scalings " << steps;
        }
    }
}

// Scaled, an even 12-bit picture stays as it is, up to the brightest sample, in the columns done eight at a time and
// in those left over (70 columns).
TEST(PlanarPictures, ATwelveBitPictureIsScaledAtItsOwnDepth) {
    for (const std::uint16_t sample : std::initializer_list<std::uint16_t>{0, 1000, 4095}) {
        EqualSized<std::uint16_t> picture(true);
        for (std::vector<std::uint16_t>& plane : picture.planes) {
            std::ranges::fill(plane, sample);
        }
        Params p = whole(12, 1);
        p.shift = 4;
        const std::vector<std::uint8_t> out = handed_back(p, picture.crop(p, CHROMA_444), CHROMA_444);
        std::vector<std::uint16_t> samples(out.size() / 2);
        std::memcpy(samples.data(), out.data(), out.size());
        EXPECT_EQ(samples, std::vector<std::uint16_t>(70 * 38 * 3, sample)) << sample;
    }
}

void expect_plane_starts(const Params& p, const std::vector<std::uint8_t>& bytes, std::size_t luma_bytes) {
    ASSERT_GE(bytes.size(), luma_bytes + 2 * sizeof(std::uint16_t));
    const auto sample_at = [&](std::size_t offset) {
        std::uint16_t value;
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        return value;
    };
    // A shift of zero requests the high ten bits, as used by P016.
    const int shift = p.shift ? 0 : 6;
    EXPECT_EQ(sample_at(0), 257 << shift);
    EXPECT_EQ(sample_at(luma_bytes), 514 << shift);
    EXPECT_EQ(sample_at((bytes.size() + luma_bytes) / 2), 1023 << shift);
}

// Intel's packed pictures (YUY2, Y210, AYUV, Y410) and VideoToolbox's of two planes (NV16, P210, NV24, P410; 4:4:4's
// chroma rows twice as long) as the planar ones their samples are from: whole and cropped, the luma alone, 4:2:0 and
// their own chroma, as they are and scaled; 8 bits widened or not, 10 bits in either alignment. And their own U and V
// alone, which Vship is given beside VMAF's 4:2:0 picture.
template <typename Sample>
void expect_as_planar(int chroma) {
    EqualSized<Sample> planar(false);
    constexpr bool deep = sizeof(Sample) == 2;
    constexpr int up = deep ? 6 : 0;
    // EqualSized widens 8-bit values by four for the cross-depth tests.
    // Exercise the two low bits as well, at both possible crop origins.
    if constexpr (deep) {
        for (int y : {0, 4}) {
            const int x = y == 0 ? 0 : 6;
            const int uv = chroma == CHROMA_422 ? x / 2 : x;
            planar.planes[0][y * width + x] = 257;
            planar.planes[1][y * width + uv] = 514;
            planar.planes[2][y * width + uv] = 1023;
        }
    }
    const bool y410 = deep && chroma == CHROMA_444;
    const int pixel_samples = chroma == CHROMA_444 ? 4 : 2;
    const std::size_t pitch = static_cast<std::size_t>(width * pixel_samples + 8) * sizeof(Sample);  // padded rows
    std::vector<Sample> packed(y410 ? 0 : pitch / sizeof(Sample) * height);
    std::vector<std::uint32_t> pixels(y410 ? width * height : 0);
    const std::size_t luma_row = width + 16, uv_row = chroma == CHROMA_444 ? 2 * luma_row : luma_row;  // samples
    std::vector<Sample> luma(luma_row * height), uv(uv_row * height);
    for (int y = 0; y < height; y++) {
        Sample* const row = y410 ? nullptr : packed.data() + y * (pitch / sizeof(Sample));
        for (int x = 0; x < width; x++) {
            const auto sample = [&](int c, int column) { return planar.planes[c][y * width + column]; };
            luma[static_cast<std::size_t>(y) * luma_row + static_cast<std::size_t>(x)] =
                static_cast<Sample>(sample(0, x) << up);
            if (x < chroma_columns(width, chroma)) {
                Sample* const pair = uv.data() + static_cast<std::size_t>(y) * uv_row + 2 * static_cast<std::size_t>(x);
                pair[0] = static_cast<Sample>(sample(1, x) << up);
                pair[1] = static_cast<Sample>(sample(2, x) << up);
            }
            if (y410) {
                pixels[y * width + x] =
                    static_cast<std::uint32_t>(sample(1, x) | sample(0, x) << 10 | sample(2, x) << 20);
            } else if (chroma == CHROMA_444) {
                row[4 * x] = sample(2, x);
                row[4 * x + 1] = sample(1, x);
                row[4 * x + 2] = sample(0, x);
            } else {
                row[2 * x] = static_cast<Sample>(sample(0, x) << up);
                row[2 * x + 1] = static_cast<Sample>(sample(x % 2 ? 2 : 1, x / 2) << up);
            }
        }
    }
    for (const bool cropped : {false, true}) {
        for (const int steps : {0, 1}) {
            // 10-bit has two alignments. Only 8-bit has three widening modes.
            for (int alignment = 0; alignment < (deep ? 2 : 3); ++alignment) {
                for (const int form : {0, 1, 2}) {
                    Params p = whole(deep ? 10 : 8, steps);
                    if (cropped) {
                        p.crop_x = 6;
                        p.crop_y = 4;
                        p.crop_w = width - 10;
                        p.crop_h = height - 8;
                    }
                    if (deep) {
                        p.shift = alignment ? 6 : 0;
                    } else {
                        p.widen = alignment;
                    }
                    p.luma_only = form == 0;
                    const int out_chroma = form == 2 ? chroma : CHROMA_420;
                    std::vector<std::uint16_t> unpacked;
                    CroppedPicture crop;
                    if (y410) {
                        unpacked.resize(static_cast<std::size_t>(p.crop_w) * p.crop_h * 3);
                        unpack_y410(p, reinterpret_cast<const std::uint8_t*>(pixels.data()), width * 4, true, 0,
                                    unpacked.data());
                        crop = unpacked_picture(p, unpacked.data(), true);
                    } else {
                        const auto* first = reinterpret_cast<const std::uint8_t*>(packed.data());
                        const int size = sizeof(Sample);
                        const std::uint8_t* const of_422[3] = {first, first + size, first + 3 * size};
                        const std::uint8_t* const of_444[3] = {first + 2, first + 1, first};
                        crop = crop_packed(p, chroma == CHROMA_444 ? of_444 : of_422, pitch, chroma, up);
                    }
                    const CroppedPicture two_planes =
                        crop_biplanar(p, reinterpret_cast<const std::uint8_t*>(luma.data()), luma_row * sizeof(Sample),
                                      reinterpret_cast<const std::uint8_t*>(uv.data()), uv_row * sizeof(Sample), chroma);
                    const std::string which = "chroma " + std::to_string(chroma) + ", " + std::to_string(p.bit_depth) +
                                              " bits, cropped " + std::to_string(cropped) + ", steps " +
                                              std::to_string(steps) + ", alignment " + std::to_string(alignment) +
                                              ", form " + std::to_string(form);
                    const std::vector<std::uint8_t> expected = handed_back(p, planar.crop(p, chroma), out_chroma);
                    EXPECT_EQ(handed_back(p, crop, out_chroma), expected) << "packed, " << which;
                    EXPECT_EQ(handed_back(p, two_planes, out_chroma), expected) << "two planes, " << which;
                    if (form != 2 || steps != 0) {
                        continue;
                    }
                    const std::size_t luma_bytes = expected.size() - 2 * static_cast<std::size_t>(
                        chroma_columns(p.crop_w, chroma) * chroma_rows(p.crop_h, chroma) * (deep || p.widen ? 2 : 1));
                    if constexpr (deep) {
                        SCOPED_TRACE(which);
                        expect_plane_starts(p, expected, luma_bytes);
                    }
                    const std::vector<std::uint8_t> own(
                        expected.begin() + static_cast<std::ptrdiff_t>(luma_bytes), expected.end());
                    EXPECT_EQ(chroma_alone(p, two_planes, own.size()), own) << "two planes, " << which;
                    if (!y410) {
                        EXPECT_EQ(chroma_alone(p, crop, own.size()), own) << "packed, " << which;
                        continue;
                    }
                    std::vector<std::uint16_t> u(own.size() / 4), v(u.size());
                    unpack_y410_chroma(p, reinterpret_cast<const std::uint8_t*>(pixels.data()), width * 4,
                                       p.shift ? 0 : 6, u.data(), v.data());
                    u.insert(u.end(), v.begin(), v.end());
                    EXPECT_EQ(std::memcmp(u.data(), own.data(), own.size()), 0) << "Y410, " << which;
                }
            }
        }
    }
}

TEST(PlanarPictures, TheGpusPicturesAreHandedBackAsThePlanarOnes) {
    for (const int chroma : {CHROMA_422, CHROMA_444}) {
        expect_as_planar<std::uint8_t>(chroma);
        expect_as_planar<std::uint16_t>(chroma);
    }
}

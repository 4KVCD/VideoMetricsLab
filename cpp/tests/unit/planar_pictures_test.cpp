// native/software/planar_pictures.h: VideoToolbox's 4:2:2 pictures (P210: U
// and V interleaved, samples in the top bits) against the same picture as
// FFmpeg's decoder gives it (planar, samples in the low bits), which must be
// handed back as the same bytes; and 8-bit and 4:4:4 pictures.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#define NVF_API extern "C"  // nothing is exported from here (MSVC refuses it after decoder_abi.h's declarations)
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
        return crop_p210(p, reinterpret_cast<const std::uint8_t*>(luma.data()),
                         reinterpret_cast<const std::uint8_t*>(chroma.data()), p210_pitch * 2);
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
                    Params p{};
                    p.bit_depth = 10;
                    p.width = p.crop_w = width;
                    p.height = p.crop_h = height;
                    p.shift = shift;
                    p.scaler = SCALER_BICUBIC;
                    p.rounding = ROUNDING_ARM64;
                    p.luma_only = form == 0;
                    if (cropped) {
                        p.crop_x = 6;
                        p.crop_y = 10;
                        p.crop_w = 82;
                        p.crop_h = 44;
                    }
                    if (steps > 0) {
                        p.out_w = 70;
                        p.out_h = 38;
                    }
                    if (steps == 2) {
                        p.via_w = 48;
                        p.via_h = 26;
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

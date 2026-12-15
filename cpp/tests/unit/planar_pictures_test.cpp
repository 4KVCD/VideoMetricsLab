// VideoToolbox's 4:2:2 pictures (P210: U and V interleaved, samples in the
// top bits) against the same picture as FFmpeg's decoder gives it (planar,
// samples in the low bits): native/software/planar_pictures.h must hand back
// the same bytes of both.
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
        prepare_halver(p, halver);
        halve_chroma_rows(p, halver, crop, made);
        for (int c = 1; c <= 2; c++) {
            crop.plane[c] = made.data() + (c - 1) * made.size() / 2;
            crop.pitch[c] = (p.crop_w + 1) / 2 * 2;
            crop.step[c] = 2;
            crop.shift[c] = 0;
        }
        crop.chroma = out_chroma;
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

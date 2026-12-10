// Video Compare's presenter (native/d3d11_tonemap.cpp): what its shader makes
// of a frame, drawn into a float texture and read back, and its window. Drawn
// by Direct3D 11's software rasteriser (WARP): no GPU needed.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#pragma warning(push, 0)
#include "d3d11_tonemap.cpp"
#pragma warning(pop)

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

// ------------------------------------------------------- frames to draw

// A P010 texture `width` x `height`, or an array of them: for each slice its
// 10-bit luma plane, then its half-size UV plane, the codes in the top bits.
ComPtr<ID3D11Texture2D> p010_texture(ID3D11Device* device, int width, int height,
                                     const std::vector<std::vector<std::uint16_t>>& slices, UINT bind_flags) {
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = static_cast<UINT>(slices.size());
    desc.Format = DXGI_FORMAT_P010;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = bind_flags;
    std::vector<D3D11_SUBRESOURCE_DATA> initial;
    for (const std::vector<std::uint16_t>& planes : slices) {
        initial.push_back({planes.data(), static_cast<UINT>(width * 2), 0});
    }
    ComPtr<ID3D11Texture2D> texture;
    if (const HRESULT hr = device->CreateTexture2D(&desc, initial.data(), &texture); FAILED(hr)) {
        ADD_FAILURE() << "CreateTexture2D(P010 " << width << "x" << height << ") failed: 0x" << std::hex
                      << static_cast<unsigned long>(hr);
        return nullptr;
    }
    return texture;
}

// A P010 texture `width` x `height` whose top-left `picture` holds one colour
// (`luma`, `u`, `v`: 10-bit codes) and the rest zeros, as a decoder's padding
// may be.
ComPtr<ID3D11Texture2D> padded_frame(ID3D11Device* device, int width, int height, std::array<int, 2> picture,
                                     int luma, int u, int v) {
    std::vector<std::uint16_t> planes(static_cast<std::size_t>(width * height + width * height / 2), 0);
    for (int y = 0; y < picture[1]; ++y) {
        for (int x = 0; x < picture[0]; ++x) {
            planes[static_cast<std::size_t>(y * width + x)] = static_cast<std::uint16_t>(luma << 6);
        }
    }
    for (int y = 0; y < (picture[1] + 1) / 2; ++y) {
        for (int x = 0; x < (picture[0] + 1) / 2; ++x) {
            const std::size_t at = static_cast<std::size_t>(width * height + y * width + 2 * x);
            planes[at] = static_cast<std::uint16_t>(u << 6);
            planes[at + 1] = static_cast<std::uint16_t>(v << 6);
        }
    }
    return p010_texture(device, width, height, {planes}, D3D11_BIND_SHADER_RESOURCE);
}

// One row of RGBA pixels, 16 bits each, as the presenter is given a frame
// that is not YUV.
using Pixel = std::array<std::uint16_t, 4>;
constexpr int row_width = 256;

ComPtr<ID3D11Texture2D> rgba_row(ID3D11Device* device, const std::array<Pixel, row_width>& pixels) {
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = row_width;
    desc.Height = 1;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R16G16B16A16_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA initial{};
    initial.pSysMem = pixels.data();
    initial.SysMemPitch = sizeof pixels;
    ComPtr<ID3D11Texture2D> texture;
    if (FAILED(device->CreateTexture2D(&desc, &initial, &texture))) {
        ADD_FAILURE() << "CreateTexture2D(RGBA, " << row_width << " pixels) failed";
    }
    return texture;
}

// Every grey from black to white.
std::array<Pixel, row_width> greys() {
    std::array<Pixel, row_width> pixels{};
    for (int i = 0; i < row_width; ++i) {
        const auto grey = static_cast<std::uint16_t>(i * 257);
        pixels[static_cast<std::size_t>(i)] = {grey, grey, grey, 65535};
    }
    return pixels;
}

// Saturated colours: red against green, blue on its own.
std::array<Pixel, row_width> colours() {
    std::array<Pixel, row_width> pixels{};
    for (int i = 0; i < row_width; ++i) {
        pixels[static_cast<std::size_t>(i)] = {static_cast<std::uint16_t>(i * 257),
                                               static_cast<std::uint16_t>((255 - i) * 128),
                                               static_cast<std::uint16_t>(i * 7 % 256 * 257), 65535};
    }
    return pixels;
}

// -------------------------------------------------------------- drawing

// The rows of Y, U and V coefficients and an offset that make RGB of 10-bit
// limited-range P010 samples, for the luma weights `kr` and `kb`.
std::array<float, 12> yuv_to_rgb(double kr, double kb) {
    const double kg = 1 - kr - kb, code = 65535.0 / 64;
    const double ay = code / 876, by = -64.0 / 876, ac = code / 896, bc = -512.0 / 896;
    const double gu = -2 * kb * (1 - kb) / kg, gv = -2 * kr * (1 - kr) / kg;
    return {float(ay), 0, float(2 * (1 - kr) * ac), float(by + 2 * (1 - kr) * bc),
            float(ay), float(gu * ac), float(gv * ac), float(by + (gu + gv) * bc),
            float(ay), float(2 * (1 - kb) * ac), 0, float(by + 2 * (1 - kb) * bc)};
}

// What is drawn of a frame, and how (present_constants' arguments).
struct Draw {
    std::array<float, 4> source{};   // x, y, width, height in the frame's pixels
    const int* picture = nullptr;    // the picture's size; null: the whole texture
    const float* to_rgb = nullptr;   // yuv_to_rgb's rows; null: an RGB frame
    const float* shading = nullptr;  // null: as it comes
    UINT slice = 0;
};

// `frame` drawn as `draw` says into `width` x `height` pixels by the
// presenter's shader: RGBA floats.
std::vector<float> drawn(Presenter& presenter, ID3D11Texture2D* frame, const Draw& draw, int width, int height) {
    D3D11_TEXTURE2D_DESC desc{};
    ID3D11Texture2D* read = present_source(&presenter, frame, draw.slice, desc);
    PresenterViews views;
    if (read == nullptr || FAILED(present_views(&presenter, read, desc, views))) {
        return {};
    }
    D3D11_TEXTURE2D_DESC target_desc{};
    target_desc.Width = static_cast<UINT>(width);
    target_desc.Height = static_cast<UINT>(height);
    target_desc.MipLevels = 1;
    target_desc.ArraySize = 1;
    target_desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    target_desc.SampleDesc.Count = 1;
    target_desc.Usage = D3D11_USAGE_DEFAULT;
    target_desc.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> target;
    ComPtr<ID3D11RenderTargetView> view;
    if (FAILED(presenter.device->CreateTexture2D(&target_desc, nullptr, &target)) ||
        FAILED(presenter.device->CreateRenderTargetView(target.Get(), nullptr, &view))) {
        return {};
    }
    std::array<float, kConstants> constants{};
    present_constants(constants.data(), desc, draw.picture, draw.source.data(), draw.to_rgb, draw.shading);
    const D3D11_VIEWPORT viewport{0, 0, float(width), float(height), 0, 1};
    const std::array<float, 4> clear{0, 0, 0, 1};
    if (FAILED(present_draw(&presenter, view.Get(), viewport, views, constants.data(), clear.data()))) {
        return {};
    }
    target_desc.Usage = D3D11_USAGE_STAGING;
    target_desc.BindFlags = 0;
    target_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> readback;
    if (FAILED(presenter.device->CreateTexture2D(&target_desc, nullptr, &readback))) {
        return {};
    }
    presenter.immediate->CopyResource(readback.Get(), target.Get());
    D3D11_MAPPED_SUBRESOURCE mapped_pixels{};
    if (FAILED(presenter.immediate->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &mapped_pixels))) {
        return {};
    }
    std::vector<float> pixels(static_cast<std::size_t>(width * height * 4));
    for (int y = 0; y < height; ++y) {
        const auto* row = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(mapped_pixels.pData) +
                                                         static_cast<std::size_t>(y) * mapped_pixels.RowPitch);
        std::copy(row, row + width * 4, pixels.begin() + static_cast<std::ptrdiff_t>(y * width * 4));
    }
    presenter.immediate->Unmap(readback.Get(), 0);
    return pixels;
}

// The largest difference of any pixel's colour from the first pixel's.
float spread(const std::vector<float>& pixels) {
    float largest = 0;
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        largest = std::max(largest, std::abs(pixels[i] - pixels[i % 4]));
    }
    return largest;
}

// ---------------------------------- HDR, as the standards' formulas have it

using Rgb = std::array<double, 3>;

// The light of a PQ code (nits), and the code of a light.
double pq_light(double code) {
    const double p = std::pow(code, 1 / 78.84375);
    return 10000 * std::pow(std::max(p - .8359375, 0.0) / (18.8515625 - 18.6875 * p), 1 / .1593017578125);
}
double pq_code(double nits) {
    const double y = std::pow(std::clamp(nits / 10000, 0.0, 1.0), .1593017578125);
    return std::pow((.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375);
}
// HLG's scene light, 0 to 1.
double hlg_scene(double code) {
    return code <= .5 ? code * code / 3 : (std::exp((code - .55991073) / .17883277) + .28466892) / 12;
}
double srgb_code(double linear) {
    linear = std::clamp(linear, 0.0, 1.0);
    return linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1 / 2.4) - .055;
}

constexpr double peak_nits = 1000, sdr_white_nits = 100;

// The presenter's curve from a luminance to SDR's, both with SDR white 1: the
// peak becomes white.
double to_sdr(double y) {
    const double peak = peak_nits / sdr_white_nits;
    return y * (1 + y / (peak * peak)) / (1 + y);
}

using Matrix = std::array<float, 9>;

struct Primaries {
    std::array<float, 3> luma;  // their luminance weights
    Matrix to_bt709;            // their linear colours as BT.709's
};
constexpr Primaries bt2020{{.2627f, .677998f, .059302f},
                           {1.660491f, -.587641f, -.072850f,  //
                            -.124550f, 1.132900f, -.008349f,  //
                            -.018151f, -.100579f, 1.118730f}};
constexpr Primaries display_p3{{.228975f, .691739f, .079287f},  // SMPTE EG 432-1's, D65
                               {1.224940f, -.224940f, 0,        //
                                -.042057f, 1.042057f, 0,        //
                                -.019638f, -.078636f, 1.098274f}};
constexpr Matrix p3_to_bt2020{.753833f, .198597f, .047570f,  //
                              .045744f, .941777f, .012479f,  //
                              -.001210f, .017602f, .983609f};

double luminance(const Primaries& primaries, const Rgb& light) {
    return primaries.luma[0] * light[0] + primaries.luma[1] * light[1] + primaries.luma[2] * light[2];
}

Rgb converted(const Matrix& matrix, const Rgb& light) {
    Rgb out{};
    for (std::size_t row = 0; row < 3; ++row) {
        out[row] = matrix[3 * row] * light[0] + matrix[3 * row + 1] * light[1] + matrix[3 * row + 2] * light[2];
    }
    return out;
}

// The light (nits) of a frame's colour, with HLG's system gamma at the peak.
enum class Transfer { pq = 1, hlg = 2 };
Rgb light_of(Transfer transfer, const Primaries& primaries, const Pixel& pixel) {
    Rgb light{};
    for (std::size_t c = 0; c < 3; ++c) {
        const double code = pixel[c] / 65535.0;
        light[c] = transfer == Transfer::pq ? pq_light(code) : hlg_scene(code);
    }
    if (transfer == Transfer::hlg) {
        const double gain = std::pow(std::max(luminance(primaries, light), 1e-8), .2) * peak_nits;
        std::transform(light.begin(), light.end(), light.begin(), [gain](double scene) { return scene * gain; });
    }
    return light;
}

// What the presenter should draw of `light`: mapped to SDR, as sRGB, or kept
// HDR, as PQ in BT.2020 (`matrix`: to either's primaries).
enum class Shade { to_sdr = 1, keep_hdr = 2 };
Rgb expected(Shade shade, const Primaries& primaries, const Matrix& matrix, const Rgb& light) {
    Rgb out = converted(matrix, light);
    const double y = luminance(primaries, light) / sdr_white_nits;
    const double gain = y > 1e-8 ? to_sdr(y) / y / sdr_white_nits : 0;
    for (double& c : out) {
        c = shade == Shade::to_sdr ? srgb_code(c * gain) : pq_code(c);
    }
    return out;
}

// The same asked of the presenter (present_constants' `shading`).
std::array<float, 16> shading(Shade shade, Transfer transfer, const Primaries& primaries, const Matrix& matrix) {
    std::array<float, 16> s{float(shade), float(transfer), primaries.luma[0], primaries.luma[1], primaries.luma[2]};
    std::copy(matrix.begin(), matrix.end(), s.begin() + 5);
    s[14] = float(peak_nits);
    s[15] = float(sdr_white_nits);
    return s;
}

// --------------------------------------------------------------- fixture

// A presenter with no window for each test, on one WARP device for them all
// (starting Direct3D takes longer than any of them).
class PresentPicture : public testing::Test {
protected:
    static void SetUpTestSuite() {
        D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr,
                          &context);
    }
    static void TearDownTestSuite() {
        context.Reset();
        device.Reset();
    }

    void SetUp() override {
        if (!device) {
            GTEST_SKIP() << "no Direct3D 11 software rasteriser (WARP)";
        }
        presenter.device = device;
        presenter.immediate = context;
        ASSERT_TRUE(SUCCEEDED(present_resources(&presenter)));
    }

    // Not an older Windows's WARP, as on GitHub's runners.
    static bool samples_p010() {
        UINT p010 = 0;
        return SUCCEEDED(device->CheckFormatSupport(DXGI_FORMAT_P010, &p010)) &&
               (p010 & D3D11_FORMAT_SUPPORT_TEXTURE2D) != 0 && (p010 & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE) != 0;
    }

    std::vector<float> drawn_row(ID3D11Texture2D* frame, const float* row_shading) {
        Draw draw;
        draw.source = {0, 0, float(row_width), 1};
        draw.shading = row_shading;
        return drawn(presenter, frame, draw, row_width, 1);
    }

    // `pixels`, HDR with `transfer` and `primaries`, drawn with `shade`: the
    // furthest any channel is from what it should be.
    double largest_error(const std::array<Pixel, row_width>& pixels, Shade shade, Transfer transfer,
                         const Primaries& primaries, const Matrix& matrix) {
        const ComPtr<ID3D11Texture2D> frame = rgba_row(device.Get(), pixels);
        const std::array<float, 16> asked = shading(shade, transfer, primaries, matrix);
        const std::vector<float> got = drawn_row(frame.Get(), asked.data());
        if (got.size() != pixels.size() * 4) {
            return 1;  // nothing drawn
        }
        double largest = 0;
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const Rgb right = expected(shade, primaries, matrix, light_of(transfer, primaries, pixels[i]));
            for (std::size_t c = 0; c < 3; ++c) {
                largest = std::max(largest, std::abs(got[i * 4 + c] - right[c]));
            }
        }
        return largest;
    }

    static inline ComPtr<ID3D11Device> device;
    static inline ComPtr<ID3D11DeviceContext> context;
    Presenter presenter;
};

// Sets `*destroyed` when the texture it is given to (SetPrivateDataInterface)
// is destroyed.
class DestroyWatch final : public IUnknown {
public:
    explicit DestroyWatch(bool* destroyed) : destroyed_(destroyed) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (id != __uuidof(IUnknown)) {
            *out = nullptr;
            return E_NOINTERFACE;
        }
        *out = this;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --references_;
        if (left == 0) {
            *destroyed_ = true;
            delete this;
        }
        return left;
    }

private:
    bool* destroyed_;
    ULONG references_ = 1;
};

}  // namespace

// Never what lies past the picture in its texture: a hardware decoder's
// texture is larger than the picture (FFmpeg's D3D11VA aligns HEVC's to 128,
// so an 1800x1080 picture is in a 1920-wide texture), and what is past the
// picture was never decoded. Filtered in, its zero chroma drew a green column
// at the right edge and a tinted bottom row.
TEST_F(PresentPicture, DrawsNoneOfTheDecodersPaddingPastThePicture) {
    if (!samples_p010()) {
        GTEST_SKIP() << "this WARP has no P010 textures to sample";
    }
    // A cyan picture of 24x4 in a 32x8 texture, zeros past it, as an 1800x1080
    // one in a decoder's 1920x1152.
    const std::array<int, 2> picture{24, 4};
    const ComPtr<ID3D11Texture2D> frame = padded_frame(device.Get(), 32, 8, picture, 700, 600, 300);
    ASSERT_TRUE(frame);
    const std::array<float, 12> bt709_rows = yuv_to_rgb(.2126, .0722);
    const auto draw_part = [&](std::array<float, 4> source, int width, int height) {
        Draw draw;
        draw.source = source;
        draw.picture = picture.data();
        draw.to_rgb = bt709_rows.data();
        return drawn(presenter, frame.Get(), draw, width, height);
    };
    // At its own size, and 4x larger (as Video Compare's zoom draws it): every
    // pixel the picture's colour, the last column and row too.
    const std::vector<float> own = draw_part({0, 0, 24, 4}, 24, 4);
    ASSERT_EQ(own.size(), 24u * 4u * 4u);
    EXPECT_LT(spread(own), 1e-4f);
    EXPECT_GT(own[0] + own[1] + own[2], .5f);  // the colour, not black
    const std::vector<float> zoomed = draw_part({0, 0, 24, 4}, 96, 16);
    ASSERT_EQ(zoomed.size(), 96u * 16u * 4u);
    EXPECT_LT(spread(zoomed), 1e-4f);
    // Its right half, zoomed in further: the edge alone.
    const std::vector<float> edge = draw_part({16, 0, 8, 4}, 64, 32);
    ASSERT_EQ(edge.size(), 64u * 32u * 4u);
    EXPECT_LT(spread(edge), 1e-4f);
}

// The curve and the two transfers, where no colour is converted.
TEST_F(PresentPicture, MapsPqAndHlgGreysToSdr) {
    EXPECT_LT(largest_error(greys(), Shade::to_sdr, Transfer::pq, bt2020, bt2020.to_bt709), 2e-4);
    EXPECT_LT(largest_error(greys(), Shade::to_sdr, Transfer::hlg, bt2020, bt2020.to_bt709), 2e-4);
}

// Each primaries' own weights and matrix: Display P3 drawn as BT.2020 was
// oversaturated. Kept HDR, for an HDR display, they are PQ in BT.2020.
TEST_F(PresentPicture, ConvertsHdrColoursToSdrAndForAnHdrDisplay) {
    EXPECT_LT(largest_error(colours(), Shade::to_sdr, Transfer::pq, bt2020, bt2020.to_bt709), 5e-4);
    EXPECT_LT(largest_error(colours(), Shade::to_sdr, Transfer::pq, display_p3, display_p3.to_bt709), 5e-4);
    EXPECT_LT(largest_error(colours(), Shade::keep_hdr, Transfer::pq, display_p3, p3_to_bt2020), 5e-4);
    EXPECT_LT(largest_error(colours(), Shade::keep_hdr, Transfer::hlg, display_p3, p3_to_bt2020), 5e-4);
}

// P010 greys through the YUV rows, then mapped from PQ; and the same picture
// as the second slice of a texture array no shader can read, as some
// decoders give them (copied by present_source): not the first slice's black.
TEST_F(PresentPicture, DrawsP010AndASliceNoShaderCanRead) {
    if (!samples_p010()) {
        GTEST_SKIP() << "this WARP has no P010 textures to sample";
    }
    constexpr int width = 16, height = 2;
    constexpr std::array<int, width> levels{64, 100, 200, 300, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 940};
    constexpr std::uint16_t neutral = 512 << 6;
    std::vector<std::uint16_t> picture(width * height * 3 / 2, neutral);
    std::vector<std::uint16_t> black(picture);
    for (int i = 0; i < width * height; ++i) {
        picture[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(levels[static_cast<std::size_t>(i % width)] << 6);
        black[static_cast<std::size_t>(i)] = 64 << 6;
    }
    const std::array<float, 12> rows = yuv_to_rgb(.2627, .0593);
    const std::array<float, 16> asked = shading(Shade::to_sdr, Transfer::pq, bt2020, bt2020.to_bt709);
    Draw draw;
    draw.source = {0, 0, float(width), float(height)};
    draw.to_rgb = rows.data();
    draw.shading = asked.data();

    const ComPtr<ID3D11Texture2D> frame = p010_texture(device.Get(), width, height, {picture}, D3D11_BIND_SHADER_RESOURCE);
    ASSERT_TRUE(frame);
    const std::vector<float> alone = drawn(presenter, frame.Get(), draw, width, height);
    ASSERT_EQ(alone.size(), std::size_t{width * height * 4});
    for (std::size_t x = 0; x < levels.size(); ++x) {
        const double y = pq_light((levels[x] - 64) / 876.0) / sdr_white_nits;
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(alone[x * 4 + c], srgb_code(to_sdr(y)), 5e-4) << "luma " << levels[x];
        }
    }

    const ComPtr<ID3D11Texture2D> slices = p010_texture(device.Get(), width, height, {black, picture}, 0);
    ASSERT_TRUE(slices);
    draw.slice = 1;
    EXPECT_EQ(drawn(presenter, slices.Get(), draw, width, height), alone);
}

// The presenter keeps nothing of a frame it has drawn: the views it once kept
// of the last 16 held the decoders' textures, and their GPU memory.
TEST_F(PresentPicture, KeepsNothingOfATextureLetGo) {
    constexpr GUID watch_id{0x6f1c2a7e, 0x3b54, 0x4d0a, {0x9c, 0x21, 0x5e, 0x8a, 0x40, 0x17, 0xd2, 0x6b}};
    ComPtr<ID3D11Texture2D> frame = rgba_row(device.Get(), greys());
    ASSERT_TRUE(frame);
    bool destroyed = false;
    auto* watch = new DestroyWatch(&destroyed);
    ASSERT_TRUE(SUCCEEDED(frame->SetPrivateDataInterface(watch_id, watch)));
    watch->Release();  // the texture's alone now
    ASSERT_FALSE(drawn_row(frame.Get(), nullptr).empty());
    EXPECT_FALSE(destroyed);
    frame.Reset();
    context->Flush();
    EXPECT_TRUE(destroyed);
}

// Video Compare's presenter window (native/d3d11_tonemap.cpp) paints itself
// black: whenever its swapchain shows no frame (a presenter going and the
// next not yet there, as when Reference playback is switched), the screen
// shows its own pixels, which, unpainted, kept the Videos tab. Made on
// Direct3D 11's software rasteriser (WARP): no GPU needed.
TEST(PresentWindow, PaintsItselfBlackUnderItsFrames) {
    ComPtr<ID3D11Device> device;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device,
                                 nullptr, nullptr))) {
        GTEST_SKIP() << "no Direct3D 11 software rasteriser (WARP)";
    }
    // A parent never shown, as a view not on screen yet.
    HWND parent = CreateWindowExW(0, L"STATIC", L"", WS_OVERLAPPED, 0, 0, 64, 48, nullptr, nullptr,
                                  GetModuleHandleW(nullptr), nullptr);
    ASSERT_NE(parent, nullptr);
    auto* presenter = static_cast<Presenter*>(vmaf_present_create(device.Get(), parent, 0));
    ASSERT_NE(presenter, nullptr);
    RECT client{};
    GetClientRect(presenter->window, &client);
    ASSERT_GT(client.right, 0);
    ASSERT_GT(client.bottom, 0);

    // A white bitmap the window is asked to paint its background into, as
    // Windows asks when it is shown or uncovered.
    HDC screen = GetDC(nullptr);
    HDC memory = CreateCompatibleDC(screen);
    HBITMAP bitmap = CreateCompatibleBitmap(screen, client.right, client.bottom);
    HGDIOBJ previous = SelectObject(memory, bitmap);
    FillRect(memory, &client, static_cast<HBRUSH>(GetStockObject(WHITE_BRUSH)));
    EXPECT_NE(SendMessageW(presenter->window, WM_ERASEBKGND, reinterpret_cast<WPARAM>(memory), 0), 0);
    EXPECT_EQ(GetPixel(memory, 0, 0), RGB(0, 0, 0));
    EXPECT_EQ(GetPixel(memory, client.right - 1, client.bottom - 1), RGB(0, 0, 0));
    SelectObject(memory, previous);
    DeleteObject(bitmap);
    DeleteDC(memory);
    ReleaseDC(nullptr, screen);

    vmaf_present_destroy(presenter);
    DestroyWindow(parent);
}

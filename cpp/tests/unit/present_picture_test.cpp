// Video Compare's presenter (native/d3d11_tonemap.cpp) draws a frame's
// picture only, never what lies past it in its texture: a hardware decoder's
// texture is larger than the picture (FFmpeg's D3D11VA aligns HEVC's to 128,
// so an 1800x1080 picture is in a 1920-wide texture), and what is past the
// picture was never decoded. Filtered in, its zero chroma drew a green column
// at the right edge and a tinted bottom row. Drawn by Direct3D 11's software
// rasteriser (WARP): no GPU needed.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#pragma warning(push, 0)
#include "d3d11_tonemap.cpp"
#pragma warning(pop)

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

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
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_P010;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA initial{};
    initial.pSysMem = planes.data();
    initial.SysMemPitch = static_cast<UINT>(width * 2);
    ComPtr<ID3D11Texture2D> texture;
    if (const HRESULT hr = device->CreateTexture2D(&desc, &initial, &texture); FAILED(hr)) {
        ADD_FAILURE() << "CreateTexture2D(P010 " << width << "x" << height << ") failed: 0x" << std::hex
                      << static_cast<unsigned long>(hr);
        return nullptr;
    }
    return texture;
}

// `frame`'s `source` (x, y, width, height) drawn into `width` x `height`
// pixels by the presenter's shader, its picture `picture`: RGBA floats.
std::vector<float> drawn(Presenter& presenter, ID3D11Texture2D* frame, const int* picture,
                         std::array<float, 4> source, int width, int height) {
    D3D11_TEXTURE2D_DESC desc{};
    ID3D11Texture2D* read = present_source(&presenter, frame, 0, desc);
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
    // BT.709, limited range, 10 bits (rows of Y, U, V and an offset).
    const double kr = .2126, kb = .0722, kg = 1 - kr - kb, code = 65535.0 / 64;
    const double ay = code / 876, by = -64.0 / 876, ac = code / 896, bc = -512.0 / 896;
    const double gu = -2 * kb * (1 - kb) / kg, gv = -2 * kr * (1 - kr) / kg;
    const std::array<float, 12> rows{float(ay), 0, float(2 * (1 - kr) * ac), float(by + 2 * (1 - kr) * bc),
                                     float(ay), float(gu * ac), float(gv * ac), float(by + (gu + gv) * bc),
                                     float(ay), float(2 * (1 - kb) * ac), 0, float(by + 2 * (1 - kb) * bc)};
    std::array<float, kConstants> constants{};
    present_constants(constants.data(), desc, picture, source.data(), rows.data(), nullptr);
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
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(presenter.immediate->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        return {};
    }
    std::vector<float> pixels(static_cast<std::size_t>(width * height * 4));
    for (int y = 0; y < height; ++y) {
        const auto* row = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(mapped.pData) +
                                                         static_cast<std::size_t>(y) * mapped.RowPitch);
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

}  // namespace

TEST(PresentPicture, DrawsNoneOfTheDecodersPaddingPastThePicture) {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device,
                                 nullptr, &context))) {
        GTEST_SKIP() << "no Direct3D 11 software rasteriser (WARP)";
    }
    Presenter presenter;
    presenter.device = device;
    presenter.immediate = context;
    ASSERT_TRUE(SUCCEEDED(present_resources(&presenter)));
    // A cyan picture of 24x4 in a 32x8 texture, zeros past it, as an 1800x1080
    // one in a decoder's 1920x1152.
    const std::array<int, 2> picture{24, 4};
    UINT p010 = 0;
    if (FAILED(device->CheckFormatSupport(DXGI_FORMAT_P010, &p010)) || (p010 & D3D11_FORMAT_SUPPORT_TEXTURE2D) == 0 ||
        (p010 & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE) == 0) {
        GTEST_SKIP() << "this WARP has no P010 textures to sample";  // (an older Windows's, as on GitHub's runners)
    }
    ComPtr<ID3D11Texture2D> frame = padded_frame(device.Get(), 32, 8, picture, 700, 600, 300);
    ASSERT_TRUE(frame);
    // At its own size, and 4x larger (as Video Compare's zoom draws it): every
    // pixel the picture's colour, the last column and row too.
    const std::vector<float> own = drawn(presenter, frame.Get(), picture.data(), {0, 0, 24, 4}, 24, 4);
    ASSERT_EQ(own.size(), 24u * 4u * 4u);
    EXPECT_LT(spread(own), 1e-4f);
    EXPECT_GT(own[0] + own[1] + own[2], .5f);  // the colour, not black
    const std::vector<float> zoomed = drawn(presenter, frame.Get(), picture.data(), {0, 0, 24, 4}, 96, 16);
    ASSERT_EQ(zoomed.size(), 96u * 16u * 4u);
    EXPECT_LT(spread(zoomed), 1e-4f);
    // Its right half, zoomed in further: the edge alone.
    const std::vector<float> edge = drawn(presenter, frame.Get(), picture.data(), {16, 0, 8, 4}, 64, 32);
    ASSERT_EQ(edge.size(), 64u * 32u * 4u);
    EXPECT_LT(spread(edge), 1e-4f);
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

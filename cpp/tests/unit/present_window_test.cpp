// Video Compare's presenter window (native/d3d11_tonemap.cpp) paints itself
// black: whenever its swapchain shows no frame (a presenter going and the
// next not yet there, as when Reference playback is switched), the screen
// shows its own pixels, which, unpainted, kept the Videos tab. Made on
// Direct3D 11's software rasteriser (WARP): no GPU needed.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#pragma warning(push, 0)
#include "d3d11_tonemap.cpp"
#pragma warning(pop)

#include <gtest/gtest.h>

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

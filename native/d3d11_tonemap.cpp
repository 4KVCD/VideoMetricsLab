// Native D3D11 video presenter: a waitable flip-model swapchain (2 frames deep) in a child HWND on the
// decoders' D3D11 device. Converts NV12/P010 to RGB and applies HDR-to-SDR tone mapping or HDR PQ BT.2020
// conversion directly during draw at the view's resolution, with no CPU readback or extra full-size passes.
//
// Callers wait on `vmaf_present_wait` without holding the D3D11 device lock, then draw and present under
// the lock (`vmaf_present_frame`) so `Present` never stalls decoders. Latency 2 avoids losing refreshes
// to desktop repaints (latency 1 dropped 120 fps playback to 98 fps).
#include <d3d11.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <new>
using Microsoft::WRL::ComPtr;

static const char present_shader[] = R"(
Texture2D<float4> rgbFrame : register(t0);
Texture2D<float> lumaPlane : register(t1);
Texture2D<float2> chromaPlane : register(t2);
SamplerState linearClamp : register(s0);
cbuffer Draw : register(b0) {
    float4 source;    // the part of the frame drawn: left, top, width, height in texture coordinates
    float4 toRgb[3];  // YUV frames: rows of (Y, U, V) coefficients, the offset in w
    float yuv;        // 1: a YUV frame (planes t1, t2); 0: RGB (t0)
    float shade;      // 0: as it comes; 1: HDR mapped to SDR BT.709; 2: HDR kept, PQ in BT.2020
    float kind;       // HDR: 1 PQ, 2 HLG
    float peak;       // HDR: the light mapped to SDR white, and HLG's display peak (nits)
    float4 luma;      // HDR: the source primaries' luminance weights; w: SDR white (nits)
    float4 toOutput[3];  // HDR: linear source RGB -> linear BT.709 (1) or BT.2020 (2), by rows
    float4 picture;   // the picture's last luma (xy) and chroma (zw) sample centres, in texture coordinates
};
struct Vertex { float4 position : SV_Position; float2 uv : TEXCOORD0; };
Vertex vs(uint id : SV_VertexID) {
    float2 corner = float2(id & 1, id >> 1);
    Vertex v;
    v.position = float4(corner.x * 2 - 1, 1 - corner.y * 2, 0, 1);
    v.uv = source.xy + corner * source.zw;
    return v;
}
float3 pq(float3 x) {
    float3 p = pow(max(x, 0), 1.0 / 78.84375);
    return 10000 * pow(max(p - 0.8359375, 0) / max(18.8515625 - 18.6875*p, 1e-6), 1.0 / 0.1593017578125);
}
float3 pq_code(float3 nits) {
    float3 y = pow(saturate(nits / 10000), 0.1593017578125);
    return pow((0.8359375 + 18.8515625*y) / (1 + 18.6875*y), 78.84375);
}
float3 hlg_scene(float3 x) {
    float3 lo = x*x/3;
    float3 hi = (exp((x-0.55991073)/0.17883277)+0.28466892)/12;
    return float3(x.r<=0.5?lo.r:hi.r, x.g<=0.5?lo.g:hi.g, x.b<=0.5?lo.b:hi.b);
}
float3 hlg(float3 x) {
    float3 scene = hlg_scene(x);
    return scene * pow(max(dot(scene, luma.rgb), 1e-8), .2) * peak;
}
float3 converted(float3 x) {
    return float3(dot(x,toOutput[0].rgb), dot(x,toOutput[1].rgb), dot(x,toOutput[2].rgb));
}
float3 srgb(float3 x) {
    float3 lo=12.92*x, hi=1.055*pow(max(x,0),1.0/2.4)-.055;
    return float3(x.r<=.0031308?lo.r:hi.r, x.g<=.0031308?lo.g:hi.g, x.b<=.0031308?lo.b:hi.b);
}
float4 ps(Vertex v) : SV_Target {
    // Samples go no further right or down than the picture's last: a
    // decoder's texture can be wider and taller than its picture (FFmpeg's
    // D3D11VA aligns HEVC's to 128), and what lies past it was never
    // decoded. Filtered in, it tinted the last column and row (green).
    float2 lumaAt = min(v.uv, picture.xy);
    float3 rgb;
    if (yuv < 0.5) {
        rgb = rgbFrame.Sample(linearClamp, lumaAt).rgb;
    } else {
        float3 c = float3(lumaPlane.Sample(linearClamp, lumaAt), chromaPlane.Sample(linearClamp, min(v.uv, picture.zw)));
        rgb = saturate(float3(dot(c, toRgb[0].xyz), dot(c, toRgb[1].xyz), dot(c, toRgb[2].xyz))
                       + float3(toRgb[0].w, toRgb[1].w, toRgb[2].w));
    }
    if (shade < 0.5) return float4(rgb, 1);
    float3 light = kind < 1.5 ? pq(rgb) : hlg(rgb);
    if (shade > 1.5) {
        // HDR kept, for an HDR display, which takes PQ in BT.2020: the light
        // converted to BT.2020 and coded as PQ (HLG's at its display peak).
        return float4(pq_code(converted(light)), 1);
    }
    // Fixed extended-Reinhard luminance curve, shared by all comparison sides.
    float white = luma.w;
    float y = max(dot(light, luma.rgb) / white, 0);
    float w = peak / white;
    float mapped = y * (1 + y / (w * w)) / (1 + y);
    light = light / white * (y > 1e-8 ? mapped / y : 0);
    // Linear source primaries -> BT.709, then gamut clipping and sRGB encoding.
    return float4(srgb(saturate(converted(light))), 1);
}
)";

// Number of floats in the `Draw` constant buffer.
constexpr int kConstants = 40;

struct PresenterViews {
    ComPtr<ID3D11ShaderResourceView> rgb, luma, chroma;
};

struct Presenter {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> immediate, deferred;
    HWND window=nullptr;
    ComPtr<IDXGISwapChain3> swapchain;
    HANDLE waitable=nullptr;
    ComPtr<ID3D11RenderTargetView> target;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11SamplerState> sampler;
    ComPtr<ID3D11Buffer> constants;
    UINT width=0, height=0;
    int asked=DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;  // Last requested DXGI color space.
    // Staging copy texture for decoder arrays or non-SRV textures (`present_source`).
    ComPtr<ID3D11Texture2D> copy;
};

// Paints the child HWND black on erase/paint so uncovered areas (e.g. before the first swapchain present
// or while switching presenters) never show stale content from behind the view.
static LRESULT CALLBACK present_window_proc(HWND window, UINT message, WPARAM w, LPARAM l) {
    if (message==WM_ERASEBKGND) {
        RECT all={}; GetClientRect(window,&all);
        FillRect(reinterpret_cast<HDC>(w),&all,static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        return 1;
    }
    if (message==WM_PAINT) {
        PAINTSTRUCT paint={};
        HDC dc=BeginPaint(window,&paint);
        if (dc) FillRect(dc,&paint.rcPaint,static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        EndPaint(window,&paint);
        return 0;
    }
    return DefWindowProcW(window,message,w,l);
}

static HRESULT present_target(Presenter* p) {
    ComPtr<ID3D11Texture2D> buffer;
    HRESULT hr=p->swapchain->GetBuffer(0,IID_PPV_ARGS(&buffer));
    if (SUCCEEDED(hr)) hr=p->device->CreateRenderTargetView(buffer.Get(),nullptr,&p->target);
    return hr;
}

// Process-wide cached HLSL shader bytecode, compiled once (or pre-warmed by `vmaf_present_prepare`)
// to avoid ~10 ms stalls when opening Video Compare pairs. Intentionally leaked at exit so teardown
// never calls into an unloaded `d3dcompiler` DLL.
static std::mutex shader_lock;
static ID3DBlob* shader_vs=nullptr;
static ID3DBlob* shader_ps=nullptr;

static HRESULT present_shaders(ID3DBlob** vs, ID3DBlob** ps) {
    std::lock_guard<std::mutex> hold(shader_lock);
    HRESULT hr=S_OK;
    ComPtr<ID3DBlob> errors;
    if (!shader_vs) hr=D3DCompile(present_shader,strlen(present_shader),nullptr,nullptr,nullptr,"vs","vs_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&shader_vs,&errors);
    if (SUCCEEDED(hr) && !shader_ps) hr=D3DCompile(present_shader,strlen(present_shader),nullptr,nullptr,nullptr,"ps","ps_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&shader_ps,&errors);
    if (FAILED(hr)) return hr;
    *vs=shader_vs; *ps=shader_ps;
    return S_OK;
}

// Pre-compiles presenter shaders on any thread ahead of creating the first presenter.
extern "C" __declspec(dllexport) int vmaf_present_prepare() {
    ID3DBlob *vs=nullptr, *ps=nullptr;
    return present_shaders(&vs,&ps);
}

// Creates the deferred context, shaders, linear sampler, and dynamic constant buffer.
static HRESULT present_resources(Presenter* p) {
    ID3DBlob *vs=nullptr, *ps=nullptr;
    HRESULT hr=p->device->CreateDeferredContext(0,&p->deferred);
    if (SUCCEEDED(hr)) hr=present_shaders(&vs,&ps);
    if (SUCCEEDED(hr)) hr=p->device->CreateVertexShader(vs->GetBufferPointer(),vs->GetBufferSize(),nullptr,&p->vs);
    if (SUCCEEDED(hr)) hr=p->device->CreatePixelShader(ps->GetBufferPointer(),ps->GetBufferSize(),nullptr,&p->ps);
    D3D11_SAMPLER_DESC sd={}; sd.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU=sd.AddressV=sd.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP; sd.MaxLOD=D3D11_FLOAT32_MAX;
    if (SUCCEEDED(hr)) hr=p->device->CreateSamplerState(&sd,&p->sampler);
    D3D11_BUFFER_DESC bd={}; bd.ByteWidth=kConstants*sizeof(float); bd.Usage=D3D11_USAGE_DYNAMIC;
    bd.BindFlags=D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;
    if (SUCCEEDED(hr)) hr=p->device->CreateBuffer(&bd,nullptr,&p->constants);
    return hr;
}

// Creates a presenter on `parent`'s UI thread with the D3D11 device lock held.
// `hdr_display`: use 10-bit R10G10B10A2 swapchain buffers for PQ BT.2020 HDR output.
extern "C" __declspec(dllexport) void* vmaf_present_create(ID3D11Device* device, HWND parent, int hdr_display) {
    static ATOM window_class=0;
    HINSTANCE module=GetModuleHandleW(nullptr);
    if (!window_class) {
        WNDCLASSEXW wc={}; wc.cbSize=sizeof(wc); wc.lpfnWndProc=present_window_proc; wc.hInstance=module;
        wc.lpszClassName=L"VideoMetricsLabNativeVideo";
        window_class=RegisterClassExW(&wc);
        if (!window_class) return nullptr;
    }
    auto p=new(std::nothrow) Presenter;
    if (!p || !device || !parent) { delete p; return nullptr; }
    p->device=device;
    device->GetImmediateContext(&p->immediate);
    RECT client={}; GetClientRect(parent,&client);
    p->width=client.right>1?client.right:1; p->height=client.bottom>1?client.bottom:1;
    // `WS_DISABLED` lets mouse hit-testing pass through to the parent Qt view.
    p->window=CreateWindowExW(0,L"VideoMetricsLabNativeVideo",L"",WS_CHILD|WS_VISIBLE|WS_DISABLED|WS_CLIPSIBLINGS,
                              0,0,p->width,p->height,parent,nullptr,module,nullptr);
    if (p->window) UpdateWindow(p->window);  // Paint black immediately via `present_window_proc`.
    ComPtr<IDXGIDevice> dxgi; ComPtr<IDXGIAdapter> adapter; ComPtr<IDXGIFactory2> factory;
    HRESULT hr=p->window?device->QueryInterface(IID_PPV_ARGS(&dxgi)):E_FAIL;
    if (SUCCEEDED(hr)) hr=dxgi->GetAdapter(&adapter);
    if (SUCCEEDED(hr)) hr=adapter->GetParent(IID_PPV_ARGS(&factory));
    DXGI_SWAP_CHAIN_DESC1 desc={};
    desc.Width=p->width; desc.Height=p->height;
    desc.Format=hdr_display?DXGI_FORMAT_R10G10B10A2_UNORM:DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count=1; desc.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT; desc.BufferCount=3;
    desc.Scaling=DXGI_SCALING_STRETCH; desc.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;
    desc.AlphaMode=DXGI_ALPHA_MODE_IGNORE; desc.Flags=DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    ComPtr<IDXGISwapChain1> swapchain;
    if (SUCCEEDED(hr)) hr=factory->CreateSwapChainForHwnd(device,p->window,&desc,nullptr,nullptr,&swapchain);
    if (SUCCEEDED(hr)) factory->MakeWindowAssociation(p->window,DXGI_MWA_NO_ALT_ENTER|DXGI_MWA_NO_WINDOW_CHANGES);
    if (SUCCEEDED(hr)) hr=swapchain.As(&p->swapchain);
    if (SUCCEEDED(hr)) hr=p->swapchain->SetMaximumFrameLatency(2);
    if (SUCCEEDED(hr)) { p->waitable=p->swapchain->GetFrameLatencyWaitableObject(); hr=present_target(p); }
    if (SUCCEEDED(hr)) hr=present_resources(p);
    if (FAILED(hr)) {
        if (p->waitable) CloseHandle(p->waitable);
        p->swapchain.Reset();
        if (p->window) DestroyWindow(p->window);
        delete p;
        return nullptr;
    }
    return p;
}

// Clears the swapchain to `clear` (RGBA) and presents once (on UI thread, device lock held) so a new
// swapchain shows a solid background before the first video frame arrives, consuming one waitable token.
extern "C" __declspec(dllexport) int vmaf_present_clear(void* opaque, const float* clear) {
    auto p=static_cast<Presenter*>(opaque);
    if (!p || !clear) return E_INVALIDARG;
    if (WaitForSingleObjectEx(p->waitable,0,TRUE)!=WAIT_OBJECT_0) return S_FALSE;  // Not ready; leave as-is.
    p->immediate->ClearRenderTargetView(p->target.Get(),clear);
    return p->swapchain->Present(1,0);
}

// Resizes the child HWND to match `parent` (on UI thread); swapchain buffers resize on the next draw.
extern "C" __declspec(dllexport) void vmaf_present_follow(void* opaque, HWND parent) {
    auto p=static_cast<Presenter*>(opaque);
    if (!p || !p->window) return;
    RECT client={}, own={};
    GetClientRect(parent,&client); GetClientRect(p->window,&own);
    if (client.right!=own.right || client.bottom!=own.bottom)
        SetWindowPos(p->window,nullptr,0,0,client.right,client.bottom,SWP_NOZORDER|SWP_NOACTIVATE|SWP_NOMOVE);
}

// Waits up to `timeout_ms` for the swapchain waitable handle (called without holding the device lock).
// Returns 0 when ready, 1 on timeout, or -1 on invalid presenter.
extern "C" __declspec(dllexport) int vmaf_present_wait(void* opaque, unsigned timeout_ms) {
    auto p=static_cast<Presenter*>(opaque);
    if (!p || !p->waitable) return -1;
    return WaitForSingleObjectEx(p->waitable,timeout_ms,TRUE)==WAIT_OBJECT_0?0:1;
}

// Creates per-frame SRVs (~2.5 us on RTX 5090); intentionally not cached so released decoder textures can be freed.
static HRESULT present_views(Presenter* p, ID3D11Texture2D* texture, const D3D11_TEXTURE2D_DESC& desc,
                             PresenterViews& v) {
    D3D11_SHADER_RESOURCE_VIEW_DESC d={}; d.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D; d.Texture2D.MipLevels=1;
    if (desc.Format==DXGI_FORMAT_NV12 || desc.Format==DXGI_FORMAT_P010) {
        bool deep=desc.Format==DXGI_FORMAT_P010;
        d.Format=deep?DXGI_FORMAT_R16_UNORM:DXGI_FORMAT_R8_UNORM;
        HRESULT hr=p->device->CreateShaderResourceView(texture,&d,&v.luma);
        if (FAILED(hr)) return hr;
        d.Format=deep?DXGI_FORMAT_R16G16_UNORM:DXGI_FORMAT_R8G8_UNORM;
        return p->device->CreateShaderResourceView(texture,&d,&v.chroma);
    }
    d.Format=desc.Format;
    return p->device->CreateShaderResourceView(texture,&d,&v.rgb);
}

// Returns a shader-readable single-slice texture for `frame`/`subresource` (copying to `p->copy` when `frame`
// is a texture array or lacks `D3D11_BIND_SHADER_RESOURCE`). Called with the device lock held; nullptr on error.
static ID3D11Texture2D* present_source(Presenter* p, ID3D11Texture2D* frame, UINT subresource,
                                       D3D11_TEXTURE2D_DESC& desc) {
    frame->GetDesc(&desc);
    if (desc.ArraySize==1 && subresource==0 && (desc.BindFlags & D3D11_BIND_SHADER_RESOURCE)) return frame;
    D3D11_TEXTURE2D_DESC own=desc;
    own.MipLevels=1; own.ArraySize=1; own.SampleDesc.Count=1; own.SampleDesc.Quality=0;
    own.Usage=D3D11_USAGE_DEFAULT; own.BindFlags=D3D11_BIND_SHADER_RESOURCE; own.CPUAccessFlags=0; own.MiscFlags=0;
    D3D11_TEXTURE2D_DESC have={};
    if (p->copy) p->copy->GetDesc(&have);
    if (!p->copy || have.Width!=own.Width || have.Height!=own.Height || have.Format!=own.Format) {
        p->copy.Reset();
        if (FAILED(p->device->CreateTexture2D(&own,nullptr,&p->copy))) return nullptr;
    }
    p->immediate->CopySubresourceRegion(p->copy.Get(),0,0,0,0,frame,subresource,nullptr);
    desc=own;
    return p->copy.Get();
}

// Computes the active picture bounds within `desc` (clamped to texture size, or full texture if `picture` is null).
static void picture_size(const D3D11_TEXTURE2D_DESC& desc, const int* picture, UINT& w, UINT& h) {
    w=desc.Width; h=desc.Height;
    if (picture && picture[0]>0 && picture[1]>0) { w=std::min<UINT>(w,UINT(picture[0])); h=std::min<UINT>(h,UINT(picture[1])); }
}

// Packs `kConstants` shader floats: normalized source rect, YUV->RGB matrix (`to_rgb`, 12 floats or null for RGB),
// active picture sample-center clamp coords, and optional HDR shading params (`shading`, 16 floats).
static void present_constants(float* k, const D3D11_TEXTURE2D_DESC& desc, const int* picture, const float* source,
                              const float* to_rgb, const float* shading) {
    std::fill(k,k+kConstants,0.f);
    k[0]=source[0]/desc.Width; k[1]=source[1]/desc.Height; k[2]=source[2]/desc.Width; k[3]=source[3]/desc.Height;
    for (int i=0;i<12;i++) k[4+i]=to_rgb?to_rgb[i]:0;
    k[16]=to_rgb?1.f:0.f;
    // Compute UV coordinates of the last valid luma and 4:2:0 chroma sample centers to prevent sampling padding.
    UINT w, h;
    picture_size(desc,picture,w,h);
    k[36]=(w-.5f)/desc.Width; k[37]=(h-.5f)/desc.Height;
    k[38]=((w+1)/2-.5f)/(desc.Width/2.f); k[39]=((h+1)/2-.5f)/(desc.Height/2.f);
    if (!shading) return;
    k[17]=shading[0]; k[18]=shading[1]; k[19]=shading[14];
    k[20]=shading[2]; k[21]=shading[3]; k[22]=shading[4]; k[23]=shading[15];
    for (int row=0;row<3;row++) for (int i=0;i<3;i++) k[24+4*row+i]=shading[5+3*row+i];
}

// Records the draw on the deferred context and executes it on the immediate context (device lock held).
static HRESULT present_draw(Presenter* p, ID3D11RenderTargetView* rtv, const D3D11_VIEWPORT& viewport,
                            const PresenterViews& views, const float* constants, const float* clear) {
    auto c=p->deferred.Get();
    D3D11_MAPPED_SUBRESOURCE mapped;
    HRESULT hr=c->Map(p->constants.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&mapped);
    if (FAILED(hr)) return hr;
    std::memcpy(mapped.pData,constants,kConstants*sizeof(float));
    c->Unmap(p->constants.Get(),0);
    c->ClearRenderTargetView(rtv,clear);
    c->OMSetRenderTargets(1,&rtv,nullptr);
    c->RSSetViewports(1,&viewport);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    c->IASetInputLayout(nullptr);
    c->VSSetShader(p->vs.Get(),nullptr,0); c->PSSetShader(p->ps.Get(),nullptr,0);
    c->VSSetConstantBuffers(0,1,p->constants.GetAddressOf()); c->PSSetConstantBuffers(0,1,p->constants.GetAddressOf());
    ID3D11ShaderResourceView* srvs[3]={views.rgb.Get(),views.luma.Get(),views.chroma.Get()};
    c->PSSetShaderResources(0,3,srvs);
    c->PSSetSamplers(0,1,p->sampler.GetAddressOf());
    c->Draw(4,0);
    ComPtr<ID3D11CommandList> commands;
    hr=c->FinishCommandList(FALSE,&commands);
    if (FAILED(hr)) return hr;
    p->immediate->ExecuteCommandList(commands.Get(),TRUE);
    return S_OK;
}

// Draws and presents `frame`/`subresource` (device lock held). `picture` gives active (w, h), `source` the
// pixel crop rect (null = full picture), `target` the viewport rect (null = letterboxed fit), `to_rgb`/`shading`
// match `present_constants`, `space` is the DXGI color space, and `clear` is the RGBA surround color.
extern "C" __declspec(dllexport) int vmaf_present_frame(void* opaque, ID3D11Resource* frame, unsigned subresource,
                                                        const int* picture, const int* source, const int* target,
                                                        const float* to_rgb, const float* shading, int space,
                                                        const float* clear) {
    auto p=static_cast<Presenter*>(opaque);
    if (!p || !frame || !clear) return E_INVALIDARG;
    RECT own={}; GetClientRect(p->window,&own);
    UINT width=own.right>1?own.right:1, height=own.bottom>1?own.bottom:1;
    HRESULT hr=S_OK;
    if (width!=p->width || height!=p->height) {
        p->target.Reset();
        p->immediate->OMSetRenderTargets(0,nullptr,nullptr);
        p->immediate->Flush();
        hr=p->swapchain->ResizeBuffers(0,width,height,DXGI_FORMAT_UNKNOWN,DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
        if (SUCCEEDED(hr)) hr=present_target(p);
        if (FAILED(hr)) return hr;
        p->width=width; p->height=height;
    }
    if (space!=p->asked) {  // Only probe/set on change; SDR displays reject HDR space on every call.
        p->asked=space;
        UINT support=0;
        if (SUCCEEDED(p->swapchain->CheckColorSpaceSupport(DXGI_COLOR_SPACE_TYPE(space),&support))
            && (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
            p->swapchain->SetColorSpace1(DXGI_COLOR_SPACE_TYPE(space));
    }
    ComPtr<ID3D11Texture2D> texture;
    hr=frame->QueryInterface(IID_PPV_ARGS(&texture));
    if (FAILED(hr)) return hr;
    D3D11_TEXTURE2D_DESC desc;
    ID3D11Texture2D* drawn=present_source(p,texture.Get(),subresource,desc);
    if (!drawn) return E_OUTOFMEMORY;
    PresenterViews views;
    hr=present_views(p,drawn,desc,views);
    if (FAILED(hr)) return hr;
    UINT pw, ph;
    picture_size(desc,picture,pw,ph);
    float s[4]={0,0,float(pw),float(ph)};
    if (source) for (int i=0;i<4;i++) s[i]=float(source[i]);
    float t[4];
    if (target) { for (int i=0;i<4;i++) t[i]=float(target[i]); }
    else {  // Letterbox-fit to whole pixels.
        float scale=std::min(width/s[2],height/s[3]);
        t[2]=std::round(s[2]*scale); t[3]=std::round(s[3]*scale);
        t[0]=std::floor((width-t[2])/2); t[1]=std::floor((height-t[3])/2);
    }
    float constants[kConstants];
    present_constants(constants,desc,picture,s,to_rgb,shading);
    D3D11_VIEWPORT viewport={t[0],t[1],t[2],t[3],0,1};
    hr=present_draw(p,p->target.Get(),viewport,views,constants,clear);
    if (FAILED(hr)) return hr;
    return p->swapchain->Present(1,0);
}

// Destroys the presenter (device lock held, any thread); the child HWND is destroyed with its parent view.
extern "C" __declspec(dllexport) void vmaf_present_destroy(void* opaque) {
    auto p=static_cast<Presenter*>(opaque);
    if (!p) return;
    if (p->waitable) CloseHandle(p->waitable);
    p->copy.Reset(); p->target.Reset(); p->swapchain.Reset();
    p->immediate->Flush();
    delete p;
}

// Scaling on the GPU for the decoders whose pictures are Direct3D 11 textures
// (Intel's through oneVPL, AMD's through AMF): scale_filter.h's filters as a
// compute shader on the decoded NV12/P010 texture, so only the scaled picture
// comes to system memory.
//
// The picture is scale_plane's, sample for sample, and so FFmpeg's scale
// filter's: the same integer weights (made on the CPU by plane_filter and
// handed to the shader) in the same integer arithmetic, along the rows into
// swscale's 15-bit intermediate, then down the columns. The first pictures
// are checked against the CPU's, which scales the rest if a driver's ever
// differ (CheckedScaler).
//
// One picture: the decoded texture is copied on the GPU to a texture of the
// same format the shader may read (a decoder's own often may not be), two
// passes filter the luma plane and two the chroma plane (U and V together),
// and the results are read back from staging textures. D3DCompiler_47.dll is
// Windows' own (System32), loaded at run time.

#pragma once

#include <d3d10.h>
#include <d3d11.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "gpu_frames.h"

namespace gpu_scale {

using Microsoft::WRL::ComPtr;

// COMPONENTS: 1 for luma, 2 for chroma (U and V at once). FIRST: the pass
// along the rows, from the picture to swscale's 15-bit intermediate (16-bit
// samples shifted right by in_shift, 8-bit ones widened first if asked: 1
// shifted, 2 with the top bits repeated); otherwise the pass down the
// columns, from that to the output as scale_filter.h's column_sample makes
// it (10-bit; or 8-bit, rows below simd_rows as swscale's SSE/AVX code).
const char kShader[] = R"(
#if COMPONENTS == 1
#define VALUE float
#define SAMPLE uint
#define WHOLE int
#else
#define VALUE float2
#define SAMPLE uint2
#define WHOLE int2
#endif
cbuffer Constants : register(b0) {
    int taps;        // weights for each output sample
    int limit;       // the input's last sample that way
    int origin_x;    // the crop's corner in the picture (first pass)
    int origin_y;
    float scale;     // a normalised sample's largest value: 255 or 65535
    int in_shift;
    int widen;
    int row_shift;   // to the 15-bit intermediate: 7, or 9 for 10-bit
    int ten_bit;     // second pass: a 10-bit output
    int simd_rows;
    int out_shift;
    int out_w;
    int out_h;
};
#if FIRST
Texture2D<VALUE> source : register(t0);
RWTexture2D<WHOLE> target : register(u0);
#else
Texture2D<WHOLE> source : register(t0);
RWTexture2D<SAMPLE> target : register(u0);
#endif
Buffer<int> weights : register(t1);
Buffer<int> starts : register(t2);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if ((int)id.x >= out_w || (int)id.y >= out_h) return;
#if FIRST
    int start = starts[id.x];
    int base = (int)id.x * taps;
    WHOLE sum = 0;
    for (int k = 0; k < taps; k++) {
        int2 where = int2(clamp(start + k, 0, limit), id.y) + int2(origin_x, origin_y);
        SAMPLE whole = (SAMPLE)(source.Load(int3(where, 0)) * scale + 0.5);
        WHOLE value = (WHOLE)(whole >> in_shift);
        if (widen) value = (value << 2) | (widen == 2 ? value >> 6 : (WHOLE)0);
        sum += weights[base + k] * value;
    }
    target[id.xy] = min(sum >> row_shift, 32767);
#else
    int start = starts[id.y];
    int base = (int)id.y * taps;
    bool simd = !ten_bit && taps > 1 && (int)id.y < simd_rows;
    WHOLE sum = ten_bit ? 65536 : simd ? ((((taps - 1) << 3) + 64) >> 4) : 262144;
    for (int k = 0; k < taps; k++) {
        WHOLE term = weights[base + k] * source.Load(int3(id.x, clamp(start + k, 0, limit), 0));
        sum += simd ? term >> 16 : term;
    }
    WHOLE value = simd ? ((sum << 16) >> 16) >> 3 : sum >> (ten_bit ? 17 : 19);
    target[id.xy] = ((SAMPLE)clamp(value, 0, ten_bit ? 1023 : 255)) << out_shift;
#endif
}
)";

struct PassConstants {
    int32_t taps, limit, origin_x, origin_y;
    float scale;
    int32_t in_shift, widen, row_shift, ten_bit, simd_rows, out_shift, out_w, out_h;
    int32_t unused[3];  // a constant buffer's size is a multiple of 16 bytes
};
static_assert(sizeof(PassConstants) % 16 == 0, "Direct3D 11 refuses a constant buffer of any other size");

typedef HRESULT(WINAPI *CompileFunction)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR,
                                         LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

inline std::string hresult_text(const char *what, HRESULT hr) {
    char text[160];
    snprintf(text, sizeof text, "%s (0x%08lX)", what, static_cast<unsigned long>(hr));
    return text;
}

// One plane's two passes: luma, or U and V together.
struct PlanePasses {
    int components = 1;
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    PassConstants constants[2]{};
    ComPtr<ID3D11ShaderResourceView> picture;  // this plane of the copy
    ComPtr<ID3D11Texture2D> mid, out, staging;
    ComPtr<ID3D11UnorderedAccessView> mid_write, out_write;
    ComPtr<ID3D11ShaderResourceView> mid_read;
    ComPtr<ID3D11Buffer> constant_buffers[2];
    ComPtr<ID3D11ShaderResourceView> weights[2], starts[2];
    ComPtr<ID3D11ComputeShader> shaders[2];
};

class Scaler {
public:
    // Made for the session's first picture: its device, format and size.
    bool start(ID3D11Texture2D *picture, const Params &params, std::string &error) {
        p_ = params;
        wide_ = params.bit_depth > 8;
        picture->GetDevice(&device_);
        device_->GetImmediateContext(&context_);
        if (device_->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) {
            error = "the GPU has no Direct3D 11 compute shaders";
            return false;
        }
        // The decoder uses this device from its own threads.
        if (FAILED(device_.As(&lock_))) {
            error = "the Direct3D device cannot be shared between threads";
            return false;
        }
        lock_->SetMultithreadProtected(TRUE);
        if (params.crop_w % 2 || params.crop_h % 2) {
            error = "this crop is scaled on the CPU";
            return false;
        }
        // Loaded once, and kept.
        static HMODULE compiler = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        compile_ = compiler ? reinterpret_cast<CompileFunction>(
                                  reinterpret_cast<void *>(GetProcAddress(compiler, "D3DCompile")))
                            : nullptr;
        if (!compile_) {
            error = "Windows' shader compiler (d3dcompiler_47.dll) is missing";
            return false;
        }
        if (!make_copy(picture, error)) return false;
        const int ow = out_width(p_), oh = out_height(p_);
        luma_.components = 1;
        if (!make_plane(luma_, p_.crop_w, p_.crop_h, ow, oh, plane_widen(p_, false), simd_rows(p_, oh, false), error))
            return false;
        if (!p_.luma_only) {
            chroma_.components = 2;
            if (!make_plane(chroma_, p_.crop_w / 2, p_.crop_h / 2, (ow + 1) / 2, (oh + 1) / 2, plane_widen(p_, true),
                            simd_rows(p_, oh, true), error))
                return false;
        }
        started_ = true;
        return true;
    }

    bool started() const { return started_; }

    // Scales `picture`'s slice (the crop's corner `offset_x`, `offset_y`
    // further in, where a picture starts inside its texture) into `out`,
    // laid out as scale_frame lays it out.
    bool scale(ID3D11Texture2D *picture, UINT slice, int offset_x, int offset_y, uint8_t *out, std::string &error) {
        D3D11_TEXTURE2D_DESC desc;
        picture->GetDesc(&desc);
        if (desc.Width != copy_desc_.Width || desc.Height != copy_desc_.Height || desc.Format != copy_desc_.Format) {
            error = "the decoder's pictures changed";
            return false;
        }
        if (slice >= desc.ArraySize) {
            error = "the decoder named a picture its texture does not have";
            return false;
        }
        const int x = p_.crop_x + offset_x, y = p_.crop_y + offset_y;
        if (x % 2 || y % 2 || x + p_.crop_w > static_cast<int>(desc.Width)
            || y + p_.crop_h > static_cast<int>(desc.Height)) {
            error = "the crop is outside the decoder's picture";
            return false;
        }
        lock_->Enter();
        set_origin(luma_, x, y);
        if (!p_.luma_only) set_origin(chroma_, x / 2, y / 2);
        context_->CopySubresourceRegion(copy_.Get(), 0, 0, 0, 0, picture, slice, nullptr);
        run(luma_);
        if (!p_.luma_only) run(chroma_);
        ID3D11ShaderResourceView *no_views[3] = {};
        ID3D11UnorderedAccessView *no_target[1] = {};
        context_->CSSetShaderResources(0, 3, no_views);
        context_->CSSetUnorderedAccessViews(0, 1, no_target, nullptr);
        context_->CSSetShader(nullptr, nullptr, 0);
        context_->CopyResource(luma_.staging.Get(), luma_.out.Get());
        if (!p_.luma_only) context_->CopyResource(chroma_.staging.Get(), chroma_.out.Get());
        D3D11_MAPPED_SUBRESOURCE luma{}, chroma{};
        HRESULT hr = context_->Map(luma_.staging.Get(), 0, D3D11_MAP_READ, 0, &luma);
        if (SUCCEEDED(hr) && !p_.luma_only) {
            hr = context_->Map(chroma_.staging.Get(), 0, D3D11_MAP_READ, 0, &chroma);
            if (FAILED(hr)) context_->Unmap(luma_.staging.Get(), 0);
        }
        lock_->Leave();
        if (FAILED(hr)) {
            error = hresult_text("reading the scaled picture failed", hr);
            return false;
        }
        const size_t sample = wide_out(p_) ? 2 : 1;
        const size_t ow = luma_.out_w, oh = luma_.out_h;
        for (size_t row = 0; row < oh; row++)
            memcpy(out + row * ow * sample, static_cast<const uint8_t *>(luma.pData) + row * luma.RowPitch,
                   ow * sample);
        if (!p_.luma_only) {
            const size_t cw = chroma_.out_w, ch = chroma_.out_h;
            uint8_t *u = out + ow * oh * sample, *v = u + cw * ch * sample;
            for (size_t row = 0; row < ch; row++) {
                const uint8_t *pairs = static_cast<const uint8_t *>(chroma.pData) + row * chroma.RowPitch;
                if (sample == 2) {
                    const uint16_t *from = reinterpret_cast<const uint16_t *>(pairs);
                    uint16_t *ur = reinterpret_cast<uint16_t *>(u) + row * cw;
                    uint16_t *vr = reinterpret_cast<uint16_t *>(v) + row * cw;
                    for (size_t i = 0; i < cw; i++) {
                        ur[i] = from[2 * i];
                        vr[i] = from[2 * i + 1];
                    }
                } else {
                    uint8_t *ur = u + row * cw, *vr = v + row * cw;
                    for (size_t i = 0; i < cw; i++) {
                        ur[i] = pairs[2 * i];
                        vr[i] = pairs[2 * i + 1];
                    }
                }
            }
        }
        lock_->Enter();
        context_->Unmap(luma_.staging.Get(), 0);
        if (!p_.luma_only) context_->Unmap(chroma_.staging.Get(), 0);
        lock_->Leave();
        return true;
    }

private:
    Params p_{};
    bool wide_ = false, started_ = false;
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D10Multithread> lock_;
    CompileFunction compile_ = nullptr;
    ComPtr<ID3D11Texture2D> copy_;
    D3D11_TEXTURE2D_DESC copy_desc_{};
    PlanePasses luma_, chroma_;

    // The texture the pictures are copied to: the decoder's format and size,
    // readable by a shader.
    bool make_copy(ID3D11Texture2D *picture, std::string &error) {
        D3D11_TEXTURE2D_DESC desc;
        picture->GetDesc(&desc);
        if (desc.Format != (wide_ ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12)) {
            error = "the decoder's pictures are not NV12 or P010";
            return false;
        }
        copy_desc_ = desc;
        desc.ArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = 0;
        desc.MiscFlags = 0;
        HRESULT hr = device_->CreateTexture2D(&desc, nullptr, &copy_);
        if (FAILED(hr)) error = hresult_text("the GPU could not make a picture to scale from", hr);
        return SUCCEEDED(hr);
    }

    bool make_view(ID3D11Buffer *buffer, DXGI_FORMAT format, UINT count, ComPtr<ID3D11ShaderResourceView> &view) {
        D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
        desc.Format = format;
        desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        desc.Buffer.NumElements = count;
        return SUCCEEDED(device_->CreateShaderResourceView(buffer, &desc, &view));
    }

    bool make_filter_views(const Filter &filter, ComPtr<ID3D11ShaderResourceView> &weights,
                           ComPtr<ID3D11ShaderResourceView> &starts) {
        D3D11_BUFFER_DESC desc{};
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA data{};
        ComPtr<ID3D11Buffer> weight_buffer, start_buffer;
        const std::vector<int32_t> whole(filter.weights.begin(), filter.weights.end());
        desc.ByteWidth = static_cast<UINT>(whole.size() * sizeof(int32_t));
        data.pSysMem = whole.data();
        if (FAILED(device_->CreateBuffer(&desc, &data, &weight_buffer))) return false;
        desc.ByteWidth = static_cast<UINT>(filter.starts.size() * sizeof(int32_t));
        data.pSysMem = filter.starts.data();
        if (FAILED(device_->CreateBuffer(&desc, &data, &start_buffer))) return false;
        return make_view(weight_buffer.Get(), DXGI_FORMAT_R32_SINT, static_cast<UINT>(whole.size()), weights)
               && make_view(start_buffer.Get(), DXGI_FORMAT_R32_SINT, static_cast<UINT>(filter.starts.size()), starts);
    }

    bool make_texture(int width, int height, DXGI_FORMAT format, bool staging, ComPtr<ID3D11Texture2D> &texture) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(width);
        desc.Height = static_cast<UINT>(height);
        desc.MipLevels = desc.ArraySize = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Usage = staging ? D3D11_USAGE_STAGING : D3D11_USAGE_DEFAULT;
        desc.BindFlags = staging ? 0 : D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = staging ? D3D11_CPU_ACCESS_READ : 0;
        return SUCCEEDED(device_->CreateTexture2D(&desc, nullptr, &texture));
    }

    bool make_shader(int components, bool first, ComPtr<ID3D11ComputeShader> &shader, std::string &error) {
        const D3D_SHADER_MACRO macros[] = {{"COMPONENTS", components == 1 ? "1" : "2"},
                                           {"FIRST", first ? "1" : "0"},
                                           {nullptr, nullptr}};
        ComPtr<ID3DBlob> code, messages;
        // D3DCOMPILE_OPTIMIZATION_LEVEL3
        HRESULT hr = compile_(kShader, strlen(kShader), "scale", macros, nullptr, "main", "cs_5_0", 1 << 15, 0, &code,
                              &messages);
        if (SUCCEEDED(hr))
            hr = device_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &shader);
        if (FAILED(hr)) {
            error = hresult_text("the scaling shader could not be made", hr);
            if (messages && messages->GetBufferSize())
                error += ": " + std::string(static_cast<const char *>(messages->GetBufferPointer()),
                                            messages->GetBufferSize());
        }
        return SUCCEEDED(hr);
    }

    // One plane's passes, as scale_plane makes them: along the rows into an
    // intermediate of the output width and the input height, then down the
    // columns. `widen` and `simd` as scale_plane's.
    bool make_plane(PlanePasses &plane, int w, int h, int ow, int oh, int widen, int simd, std::string &error) {
        plane.in_w = w;
        plane.in_h = h;
        plane.out_w = ow;
        plane.out_h = oh;
        const Filter first = plane_filter(w, ow, p_.scaler, false), second = plane_filter(h, oh, p_.scaler, true);
        if (!first.taps || !second.taps) {
            error = "so large a downscale is left to FFmpeg, which makes it in two steps";
            return false;
        }
        const bool two = plane.components == 2, ten_bit = wide_out(p_);
        PassConstants &a = plane.constants[0], &b = plane.constants[1];
        a.taps = first.taps;
        a.limit = w - 1;
        a.scale = wide_ ? 65535.0f : 255.0f;
        a.in_shift = wide_ ? 6 : 0;  // P010 keeps its 10 bits at the top
        a.widen = widen;
        a.row_shift = ten_bit ? 9 : 7;
        a.out_w = ow;
        a.out_h = h;
        b.taps = second.taps;
        b.limit = h - 1;
        b.ten_bit = ten_bit;
        b.simd_rows = simd;
        b.out_shift = wide_ && p_.shift == 0 ? 6 : 0;
        b.out_w = ow;
        b.out_h = oh;

        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = wide_ ? (two ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R16_UNORM)
                            : (two ? DXGI_FORMAT_R8G8_UNORM : DXGI_FORMAT_R8_UNORM);
        view.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        view.Texture2D.MipLevels = 1;
        HRESULT hr = device_->CreateShaderResourceView(copy_.Get(), &view, &plane.picture);
        if (FAILED(hr)) {
            error = hresult_text("the GPU cannot read the decoder's picture format in a shader", hr);
            return false;
        }
        const DXGI_FORMAT mid_format = two ? DXGI_FORMAT_R16G16_SINT : DXGI_FORMAT_R16_SINT;
        const DXGI_FORMAT out_format = wide_out(p_) ? (two ? DXGI_FORMAT_R16G16_UINT : DXGI_FORMAT_R16_UINT)
                                                    : (two ? DXGI_FORMAT_R8G8_UINT : DXGI_FORMAT_R8_UINT);
        bool made = make_texture(ow, h, mid_format, false, plane.mid)
                    && make_texture(ow, oh, out_format, false, plane.out)
                    && make_texture(ow, oh, out_format, true, plane.staging)
                    && SUCCEEDED(device_->CreateUnorderedAccessView(plane.mid.Get(), nullptr, &plane.mid_write))
                    && SUCCEEDED(device_->CreateUnorderedAccessView(plane.out.Get(), nullptr, &plane.out_write))
                    && SUCCEEDED(device_->CreateShaderResourceView(plane.mid.Get(), nullptr, &plane.mid_read))
                    && make_filter_views(first, plane.weights[0], plane.starts[0])
                    && make_filter_views(second, plane.weights[1], plane.starts[1]);
        for (int pass = 0; made && pass < 2; pass++) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = sizeof(PassConstants);
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            D3D11_SUBRESOURCE_DATA data{};
            data.pSysMem = &plane.constants[pass];
            made = SUCCEEDED(device_->CreateBuffer(&desc, &data, &plane.constant_buffers[pass]));
        }
        if (!made) {
            error = "the GPU could not make the scaler's textures";
            return false;
        }
        return make_shader(plane.components, true, plane.shaders[0], error)
               && make_shader(plane.components, false, plane.shaders[1], error);
    }

    void set_origin(PlanePasses &plane, int x, int y) {
        PassConstants &first = plane.constants[0];
        if (first.origin_x == x && first.origin_y == y) return;
        first.origin_x = x;
        first.origin_y = y;
        context_->UpdateSubresource(plane.constant_buffers[0].Get(), 0, nullptr, &first, 0, 0);
    }

    void run(PlanePasses &plane) {
        for (int pass = 0; pass < 2; pass++) {
            const bool first = pass == 0;
            ID3D11UnorderedAccessView *target[1] = {first ? plane.mid_write.Get() : plane.out_write.Get()};
            ID3D11ShaderResourceView *views[3] = {first ? plane.picture.Get() : plane.mid_read.Get(),
                                                  plane.weights[pass].Get(), plane.starts[pass].Get()};
            ID3D11Buffer *constants[1] = {plane.constant_buffers[pass].Get()};
            // The target first: the first pass's is the second's input.
            ID3D11ShaderResourceView *no_view[1] = {};
            context_->CSSetShaderResources(0, 1, no_view);
            context_->CSSetUnorderedAccessViews(0, 1, target, nullptr);
            context_->CSSetShaderResources(0, 3, views);
            context_->CSSetConstantBuffers(0, 1, constants);
            context_->CSSetShader(plane.shaders[pass].Get(), nullptr, 0);
            const int w = plane.out_w, h = first ? plane.in_h : plane.out_h;
            context_->Dispatch(static_cast<UINT>((w + 7) / 8), static_cast<UINT>((h + 7) / 8), 1);
        }
    }
};

// A decoder's scaled pictures, each scaled as it is decoded into a buffer of its slot: on the GPU, and the first
// kChecked on the CPU too, which must give the same picture. If the GPU cannot scale one, or its picture is not the
// CPU's, the CPU scales that one and the rest (note says why). Used by the decoding thread, but for `copy` (a slot the
// caller has) and the note.
class CheckedScaler {
public:
    // Scaling from now on, as `params` say (kept by the decoder, and unchanged).
    void start(const Params &params) {
        params_ = &params;
        on_gpu_ = true;
        pictures_.assign(static_cast<size_t>(params.pool), std::vector<uint8_t>(frame_bytes(params)));
        check_.resize(frame_bytes(params));
    }

    bool started() const { return params_ != nullptr; }

    // A picture into its slot's buffer. `gpu(out, why)` scales it on the GPU with scale_texture, or says why not;
    // `cpu(out)` on the CPU. False when the CPU could not (cpu has then failed the decoder).
    template <class Gpu, class Cpu>
    bool scale(int slot, Gpu gpu, Cpu cpu) {
        uint8_t *out = pictures_[static_cast<size_t>(slot)].data();
        bool scaled = false;
        if (on_gpu_) {
            std::string why;
            scaled = gpu(out, why);
            if (!scaled) on_cpu_from_now(why);
            // The tests' way to a GPU picture that is not the CPU's.
            if (scaled && params_->cpu_scaling == 2) out[0] ^= 1;
        }
        if (!scaled) return cpu(out);
        if (checked_ == kChecked) return true;
        if (!cpu(check_.data())) return false;
        if (memcmp(check_.data(), out, check_.size()) == 0) {
            checked_++;
        } else {
            memcpy(out, check_.data(), check_.size());
            on_cpu_from_now("the GPU's scaled picture is not the CPU's");
        }
        return true;
    }

    // Scaler::scale, its shaders made for the first picture.
    bool scale_texture(ID3D11Texture2D *picture, UINT slice, int offset_x, int offset_y, uint8_t *out,
                       std::string &why) {
        return (gpu_.started() || gpu_.start(picture, *params_, why))
               && gpu_.scale(picture, slice, offset_x, offset_y, out, why);
    }

    // The slot's picture into `host`.
    void copy(int slot, void *host) const {
        const std::vector<uint8_t> &picture = pictures_[static_cast<size_t>(slot)];
        memcpy(host, picture.data(), picture.size());
    }

    // Why the CPU scales, when the GPU was meant to.
    void set_note(const std::string &why) {
        std::lock_guard<std::mutex> guard(note_lock_);
        note_ = why;
    }

    // nvf_scale_note: the note into the caller's buffer, and its length.
    int note_text(char *out, int size) {
        std::lock_guard<std::mutex> guard(note_lock_);
        copy_text(out, size, note_);
        return static_cast<int>(note_.size());
    }

private:
    static constexpr int kChecked = 3;

    void on_cpu_from_now(const std::string &why) {
        on_gpu_ = false;
        set_note(why);
    }

    const Params *params_ = nullptr;
    bool on_gpu_ = false;
    int checked_ = 0;  // pictures found the same as the CPU's
    Scaler gpu_;
    std::vector<std::vector<uint8_t>> pictures_;  // slot -> scaled picture
    std::vector<uint8_t> check_;                  // the CPU's, to compare
    std::mutex note_lock_;
    std::string note_;
};

}  // namespace gpu_scale

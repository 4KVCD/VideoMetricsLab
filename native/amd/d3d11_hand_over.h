// What AMD's two decoder libraries do alike with the pictures they hand over (Params.handover): a decoded picture, a
// Direct3D 11 texture, is held where it is (slots.h) and queued for nvf_pop once it is known to be decoded. Their
// exports for it are exports.h's.

#pragma once

#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <algorithm>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "amd/slots.h"
#include "frame_queue.h"

namespace handover {

using Microsoft::WRL::ComPtr;

inline DXGI_FORMAT d3d11_format(const Params &p) { return p.bit_depth > 8 ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12; }

// The KMT handle Direct3D 11 shares `texture` by (the texture's own, never closed), or null if it is not shared.
inline HANDLE shared_handle(ID3D11Texture2D *texture) {
    ComPtr<IDXGIResource> resource;
    HANDLE handle = nullptr;
    if (FAILED(texture->QueryInterface(__uuidof(IDXGIResource), reinterpret_cast<void **>(resource.GetAddressOf())))
        || FAILED(resource->GetSharedHandle(&handle)))
        return nullptr;
    return handle;
}

// The decoder's pictures of slots given back while a copy out of them, not waited for, may still be reading them. They
// go back to the decoder once the timeline passes the copy's value. Under the queue's mutex; what is taken out of the
// list is released outside it.
template <class Picture>
class DeferredPictures {
public:
    void add(Picture *picture, uint64_t copied) { waiting_.push_back({picture, copied}); }
    bool empty() const { return waiting_.empty(); }
    size_t size() const { return waiting_.size(); }

    // The value the first of them to be free waits for (there is one).
    uint64_t first() const {
        uint64_t value = waiting_.front().copied;
        for (const Waiting &picture : waiting_) value = std::min(value, picture.copied);
        return value;
    }

    // Those whose copies are done, taken out of the list.
    std::vector<Picture *> take_done() {
        std::vector<Picture *> done;
        for (size_t i = 0; i < waiting_.size();) {
            if (timeline_reached(waiting_[i].copied)) {
                done.push_back(waiting_[i].picture);
                waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        return done;
    }

    // All that are left, at the decoder's end (Slots::finish_copies before).
    std::vector<Picture *> take_all() {
        std::vector<Picture *> all;
        for (const Waiting &picture : waiting_) all.push_back(picture.picture);
        waiting_.clear();
        return all;
    }

private:
    struct Waiting {
        Picture *picture;
        uint64_t copied;
    };
    std::vector<Waiting> waiting_;
};

// A decoder's hand-over: its slots, and the Direct3D 11 fence by which it is known when a picture is decoded.
// A picture is queued for nvf_pop (confirm) once the fence is reached after a copy of 2 x 2 of its samples, which
// Direct3D 11 makes wait for the decoder; until then it is unconfirmed. One thread does all of that, and waits on the
// fence: the thread that takes the pictures from the decoder. Don't wait on it from the thread that copies them out
// (nvf_copy_luma): for the second of two decoders that wait never returned, on a Radeon 780M.
class D3d11HandOver {
public:
    // `unfinished`: the failure's text when a picture is never finished.
    D3d11HandOver(FrameQueue &queue, const char *unfinished) : queue_(queue), unfinished_(unfinished) {}

    // The process's Vulkan device, on the GPU of `device`; and where Direct3D 11 has them, the fence and the texture
    // for the 2 x 2 copy. False, and why, if there is no such Vulkan device. What else a decoder needs (has_fence,
    // can_touch, Slots::make, Slots::can_hold) it asks for itself.
    bool start(ID3D11Device *device, const Params &params, std::string &why) {
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC gpu{};
        if (FAILED(device->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void **>(dxgi.GetAddressOf())))
            || FAILED(dxgi->GetAdapter(adapter.GetAddressOf())) || FAILED(adapter->GetDesc(&gpu))) {
            why = "DirectX did not say which GPU decodes";
            return false;
        }
        uint8_t luid[VK_LUID_SIZE];
        memcpy(luid, &gpu.AdapterLuid, VK_LUID_SIZE);
        if (!shared(luid)) {
            why = g_device.error;
            return false;
        }
        make_fence(device);
        if (has_fence()) {
            D3D11_TEXTURE2D_DESC touched{};
            touched.Width = touched.Height = 2;
            touched.MipLevels = touched.ArraySize = 1;
            touched.Format = d3d11_format(params);
            touched.SampleDesc.Count = 1;
            touched.Usage = D3D11_USAGE_DEFAULT;
            device->CreateTexture2D(&touched, nullptr, touched_.GetAddressOf());
        }
        return true;
    }

    bool has_fence() const { return fence_ != nullptr; }
    bool can_touch() const { return touched_ != nullptr; }  // (has_fence too)

    // Under the decoder's own lock on Direct3D 11 (AMF's LockDX11, ID3D10Multithread), as signal(): 2 x 2 samples of
    // the picture at (x, y) in `texture` copied, and the fence signalled after them. The fence's value.
    UINT64 touch(ID3D11Texture2D *texture, UINT subresource, int x, int y) {
        const UINT left = static_cast<UINT>(x & ~1), top = static_cast<UINT>(y & ~1);
        const D3D11_BOX box{left, top, 0, left + 2, top + 2, 1};
        context_->CopySubresourceRegion(touched_.Get(), 0, 0, 0, 0, texture, subresource, &box);
        return signal();
    }

    // The fence signalled after everything Direct3D 11 was given before. The fence's value.
    UINT64 signal() {
        context_->Signal(fence_.Get(), ++fence_value_);
        context_->Flush();
        return fence_value_;
    }

    // Waits until the fence reaches `value`; false when decoding stops first, or is stopped here because the GPU never
    // gets there.
    bool wait_fence(UINT64 value) {
        if (FAILED(fence_->SetEventOnCompletion(value, reached_.get()))) return false;
        StuckWatch watch(queue_);
        while (WaitForSingleObject(reached_.get(), 100) == WAIT_TIMEOUT) {
            if (queue_.stopped() || watch.gave_up()) return false;
        }
        return true;
    }

    // The picture of `slot` (Slots::hold) is decoded once the fence reaches `value`.
    void expect(int slot, long long pts, UINT64 value) { unconfirmed_.push_back({slot, pts, value}); }

    // The pictures held that are decoded, queued for nvf_pop in order; `all`: every one, waiting for them. False when
    // decoding has stopped.
    bool confirm(bool all) {
        while (!unconfirmed_.empty()) {
            const Unconfirmed picture = unconfirmed_.front();
            if (fence_->GetCompletedValue() < picture.fence) {
                if (!all) return true;
                if (!wait_fence(picture.fence)) {
                    if (!queue_.stopped()) queue_.fail(unfinished_);
                    return false;
                }
            }
            unconfirmed_.pop_front();
            std::lock_guard<std::mutex> guard(queue_.mutex);
            queue_.ready.push_back({picture.slot, picture.pts});
            queue_.changed.notify_all();
        }
        return true;
    }

    // A copy's result for the API: a failure ends the decoding, with why.
    int result(bool copied) {
        if (copied) return 0;
        queue_.fail(slots.error);
        return NVF_ERROR;
    }

private:
    struct Unconfirmed {
        int slot;
        long long pts;
        UINT64 fence;
    };
    struct CloseEvent {
        void operator()(HANDLE event) const { CloseHandle(event); }
    };

    // All of it or nothing: Windows 10 1703 and later have fences.
    void make_fence(ID3D11Device *device) {
        ComPtr<ID3D11Device5> device5;
        ComPtr<ID3D11DeviceContext> immediate;
        device->GetImmediateContext(immediate.GetAddressOf());
        reached_.reset(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        if (reached_
            && SUCCEEDED(device->QueryInterface(__uuidof(ID3D11Device5),
                                                reinterpret_cast<void **>(device5.GetAddressOf())))
            && SUCCEEDED(immediate->QueryInterface(__uuidof(ID3D11DeviceContext4),
                                                   reinterpret_cast<void **>(context_.GetAddressOf())))
            && SUCCEEDED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence),
                                              reinterpret_cast<void **>(fence_.GetAddressOf()))))
            return;
        fence_.Reset();
        context_.Reset();
    }

    FrameQueue &queue_;
    const char *unfinished_;
    std::deque<Unconfirmed> unconfirmed_;

    // What follows is destroyed last to first.
    ComPtr<ID3D11Texture2D> touched_;
    std::unique_ptr<void, CloseEvent> reached_;
    ComPtr<ID3D11DeviceContext4> context_;
    ComPtr<ID3D11Fence> fence_;
    UINT64 fence_value_ = 0;

public:
    Slots slots;
};

}  // namespace handover

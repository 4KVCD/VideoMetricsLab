// Shared D3D11 picture hand-over logic for AMD's decoder libraries (Params.handover):
// decoded D3D11 textures are held in place (slots.h) and queued for `nvf_pop` once decode finishes.
// Exported C entry points live in exports.h.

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

// Returns the shared KMT handle for `texture` (owned by the texture; do not close), or nullptr if not shared.
inline HANDLE shared_handle(ID3D11Texture2D *texture) {
    ComPtr<IDXGIResource> resource;
    HANDLE handle = nullptr;
    if (FAILED(texture->QueryInterface(__uuidof(IDXGIResource), reinterpret_cast<void **>(resource.GetAddressOf())))
        || FAILED(resource->GetSharedHandle(&handle)))
        return nullptr;
    return handle;
}

// Tracks decoder pictures returned while an async copy may still be reading them; they are released back
// to the decoder once the Vulkan timeline semaphore passes each copy's value. Accessed under the queue
// mutex; returned pointers are released outside the lock.
template <class Picture>
class DeferredPictures {
public:
    void add(Picture *picture, uint64_t copied) { waiting_.push_back({picture, copied}); }
    bool empty() const { return waiting_.empty(); }
    size_t size() const { return waiting_.size(); }

    // Returns the earliest timeline value any waiting picture depends on (requires `!empty()`).
    uint64_t first() const {
        uint64_t value = waiting_.front().copied;
        for (const Waiting &picture : waiting_) value = std::min(value, picture.copied);
        return value;
    }

    // Removes and returns all pictures whose async copies have completed.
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

    // Removes and returns all remaining pictures at decoder teardown (call `Slots::finish_copies` first).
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

// Coordinates a decoder's GPU hand-over: its Vulkan slots and the D3D11 fence that detects decode completion.
// Each picture is touched with a 2x2 D3D11 copy (forcing D3D11 to wait for the decoder) and queued for `nvf_pop`
// via `confirm()` once that fence completes. All touch/wait calls must stay on the decoder output thread:
// waiting on the fence from the copy thread (`nvf_copy_luma`) hung on the second of two decoders on Radeon 780M.
class D3d11HandOver {
public:
    explicit D3d11HandOver(FrameQueue &queue) : queue_(queue) {}

    // Initializes the shared Vulkan device on `device`'s GPU, the D3D11 fence (Windows 10 1703+),
    // and the 2x2 dummy texture. Returns false with a reason in `why` on failure. Callers initialize `slots` separately.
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
        if (!make_fence(device)) {
            why = "Direct3D 11 has no fences";
            return false;
        }
        D3D11_TEXTURE2D_DESC touched{};
        touched.Width = touched.Height = 2;
        touched.MipLevels = touched.ArraySize = 1;
        touched.Format = d3d11_format(params);
        touched.SampleDesc.Count = 1;
        touched.Usage = D3D11_USAGE_DEFAULT;
        if (FAILED(device->CreateTexture2D(&touched, nullptr, touched_.GetAddressOf()))) {
            why = "Direct3D 11 could not make a texture";
            return false;
        }
        return true;
    }

    // Must be called under the decoder's D3D11 lock (AMF's LockDX11 / ID3D10Multithread), like `signal()`.
    // Copies a 2x2 region at `(x, y)` from `texture` and signals the fence afterward; returns the signalled fence value.
    UINT64 touch(ID3D11Texture2D *texture, UINT subresource, int x, int y) {
        const UINT left = static_cast<UINT>(x & ~1), top = static_cast<UINT>(y & ~1);
        const D3D11_BOX box{left, top, 0, left + 2, top + 2, 1};
        context_->CopySubresourceRegion(touched_.Get(), 0, 0, 0, 0, texture, subresource, &box);
        return signal();
    }

    // Signals and flushes the D3D11 fence after all previously submitted D3D11 work; returns the signalled value.
    UINT64 signal() {
        context_->Signal(fence_.Get(), ++fence_value_);
        context_->Flush();
        return fence_value_;
    }

    // Waits until the D3D11 fence reaches `value`. Returns false if decoding stops, `StuckWatch` times out,
    // or the wait fails (e.g. device removed), in which case the caller treats it as a fatal error.
    bool wait_fence(UINT64 value) {
        if (FAILED(fence_->SetEventOnCompletion(value, reached_.get()))) return false;
        StuckWatch watch(queue_);
        while (WaitForSingleObject(reached_.get(), 100) == WAIT_TIMEOUT) {
            if (queue_.stopped() || watch.gave_up()) return false;
        }
        return true;
    }

    // Records that `slot` (via `Slots::hold`) will be ready once the fence reaches `value`.
    void expect(int slot, long long pts, UINT64 value) { unconfirmed_.push_back({slot, pts, value}); }

    // Moves completed held pictures into `queue_.ready` in order; if `all` is true, blocks until every pending
    // picture completes. Returns false if decoding stopped or failed.
    bool confirm(bool all) {
        while (!unconfirmed_.empty()) {
            const Unconfirmed picture = unconfirmed_.front();
            if (fence_->GetCompletedValue() < picture.fence) {
                if (!all) return true;
                if (!wait_fence(picture.fence)) {
                    if (!queue_.stopped()) queue_.fail("the decoder did not finish a picture");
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

    // Converts a slot copy result to the C ABI status code, failing the queue with `slots.error` on failure.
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

    bool make_fence(ID3D11Device *device) {
        ComPtr<ID3D11Device5> device5;
        ComPtr<ID3D11DeviceContext> immediate;
        device->GetImmediateContext(immediate.GetAddressOf());
        reached_.reset(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        return reached_
            && SUCCEEDED(device->QueryInterface(__uuidof(ID3D11Device5),
                                                reinterpret_cast<void **>(device5.GetAddressOf())))
            && SUCCEEDED(immediate->QueryInterface(__uuidof(ID3D11DeviceContext4),
                                                   reinterpret_cast<void **>(context_.GetAddressOf())))
            && SUCCEEDED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence),
                                              reinterpret_cast<void **>(fence_.GetAddressOf())));
    }

    FrameQueue &queue_;
    std::deque<Unconfirmed> unconfirmed_;

    // Members below are destroyed in reverse declaration order.
    ComPtr<ID3D11Texture2D> touched_;
    std::unique_ptr<void, CloseEvent> reached_;
    ComPtr<ID3D11DeviceContext4> context_;
    ComPtr<ID3D11Fence> fence_;
    UINT64 fence_value_ = 0;

public:
    Slots slots;
};

}  // namespace handover

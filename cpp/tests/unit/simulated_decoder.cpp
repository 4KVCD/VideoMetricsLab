// A single-slot decoder for testing the packet feeder without any device.
// Each picture carries the display index in its pixels. Returning a stale
// slot or reusing a picture before release is an error.
#include "../../../native/decoder_abi.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>

namespace {
struct Decoder {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<long long> waiting;
    bool ended = false;
    bool aborted = false;
    int held = -1;
    int index = 0;
    int depth = 8;
    int mode = 0;
};
Decoder& state(void* handle) { return *static_cast<Decoder*>(handle); }
}  // namespace

extern "C" {
int nvf_params_version() { return NVF_PARAMS_VERSION; }
int nvf_supports(int, int, int, int w, int h, char*, int) { return w == 64 && h == 64; }
int nvf_supports_stream(int, int, int, int, int, int, char*, int) { return 0; }
void* nvf_open_stream(const Params*, const StreamFormat*, char*, int) { return nullptr; }
void* nvf_open(const Params* p, char* error, int size) {
    if (p->crop_w != 64 || p->crop_h != 64 || !p->luma_only || p->device == 4) {
        std::snprintf(error, size, "unsupported picture");
        return nullptr;
    }
    auto* decoder = new Decoder;
    decoder->depth = p->bit_depth;
    decoder->mode = p->device;
    return decoder;
}
int nvf_push(void* handle, const unsigned char*, int, long long pts) {
    auto& d = state(handle);
    const std::lock_guard lock(d.mutex);
    if (d.aborted) return -1;
    d.waiting.push_back(pts);
    d.ready.notify_one();
    return 0;
}
int nvf_finish(void* handle) {
    auto& d = state(handle);
    const std::lock_guard lock(d.mutex);
    d.ended = true;
    d.ready.notify_one();
    return 0;
}
int nvf_pop(void* handle, int, int* slot, long long* pts) {
    auto& d = state(handle);
    std::unique_lock lock(d.mutex);
    d.ready.wait(lock, [&] { return d.aborted || d.ended || !d.waiting.empty(); });
    if (d.aborted) return NVF_ABORTED;
    if (d.held >= 0 || d.mode == 1 || d.mode == 2) return NVF_ERROR;
    if (d.waiting.empty()) return NVF_END;
    *pts = d.waiting.front();
    d.waiting.pop_front();
    d.index = static_cast<int>((*pts - 375) / 500);
    *slot = d.held = d.index % 2;
    if (d.mode == 3) ++*pts;
    return NVF_FRAME;
}
int nvf_download(void* handle, int slot, void* host) {
    auto& d = state(handle);
    if (slot < 0 || slot != d.held) return -1;
    if (d.depth == 8) std::fill_n(static_cast<unsigned char*>(host), 4096, static_cast<unsigned char>(d.index));
    else std::fill_n(static_cast<std::uint16_t*>(host), 4096, static_cast<std::uint16_t>(512 + d.index));
    return 0;
}
int nvf_copy_luma(void*, int, unsigned long long, long long) { return -1; }
void nvf_release(void* handle, int slot) {
    auto& d = state(handle);
    if (slot == d.held) d.held = -1;
}
void nvf_abort(void* handle) {
    auto& d = state(handle);
    const std::lock_guard lock(d.mutex);
    d.aborted = true;
    d.ready.notify_all();
}
void nvf_close(void* handle) { delete &state(handle); }
int nvf_scale_note(void*, char*, int) { return 0; }
int nvf_failure_kind(void* handle) {
    return state(handle).mode == 1 ? FAILURE_SIZE_CHANGES : FAILURE_FILE_UNSUITED;
}
int nvf_error(void*, char* out, int size) { return std::snprintf(out, size, "unsupported stream"); }
}

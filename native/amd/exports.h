// Exported C ABI functions (declared in decoder_abi.h) for AMD's D3D11 hand-over decoders (d3d11_hand_over.h).
// Include once per decoder library and define `hand_over_of`.

#pragma once

#include "amd/d3d11_hand_over.h"

// Returns the decoder's `D3d11HandOver`, or nullptr if decoding goes through system memory without GPU hand-over.
handover::D3d11HandOver *hand_over_of(void *decoder);

// Copies `slot`'s luma plane on the GPU into imported Vulkan memory at `dst` with row stride `dst_pitch`.
NVF_API int nvf_copy_luma(void *handle, int slot, unsigned long long dst, long long dst_pitch) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.copy_luma(slot, dst, dst_pitch)) : NVF_ERROR;
}

// Async variant of `nvf_copy_luma` using the Vulkan timeline semaphore (`nvf_timeline`): sets `*value` to the
// semaphore value signalled on completion (for `vv_commit_after`), or 0 if the copy ran synchronously.
NVF_API int nvf_copy_luma_async(void *handle, int slot, unsigned long long dst, long long dst_pitch,
                                unsigned long long *value) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    if (!h) return NVF_ERROR;
    uint64_t signalled = 0;
    const int result = h->result(h->slots.copy_luma(slot, dst, dst_pitch, &signalled));
    *value = signalled;
    return result;
}

// Copies `slot`'s Y/U/V planes on the GPU into imported Vulkan memory (`addresses[i] == 0` skips a plane).
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.copy_planes(slot, addresses, pitches)) : NVF_ERROR;
}

// Async variant of `nvf_copy_planes`, returning the timeline semaphore value in `*value` (or 0 if synchronous).
NVF_API int nvf_copy_planes_async(void *handle, int slot, const unsigned long long *addresses, const long long *pitches,
                                  unsigned long long *value) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    if (!h) return NVF_ERROR;
    uint64_t signalled = 0;
    const int result = h->result(h->slots.copy_planes(slot, addresses, pitches, &signalled));
    *value = signalled;
    return result;
}

// Downloads `slot`'s Y/U/V planes into host memory (`planes[i] == nullptr` skips a plane) with row strides `pitches`.
NVF_API int nvf_download_planes(void *handle, int slot, void *const *planes, const long long *pitches) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.download_planes(slot, planes, pitches)) : NVF_ERROR;
}

// Exports an opaque Win32 handle to the async-copy timeline semaphore (`handover::export_timeline`) for the caller
// to import and close. Returns 0 on success, or -1 if unavailable (copies will run synchronously).
NVF_API int nvf_timeline(void *handle, void **win32) {
    handover::Device &g = handover::g_device;
    *win32 = nullptr;
    if (!hand_over_of(handle) || !g.timeline || !g.direct_pipelines[0]) return -1;
    return handover::export_timeline(win32);
}

// Pins host memory (e.g. libvmaf frame buffers) for direct GPU writes in `nvf_download_planes` across all
// hand-over decoders in this library. If pinning fails (return <= 0), downloads fall back to a staging copy.
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    return hand_over_of(handle) ? handover::pin(host, bytes) : -1;
}

NVF_API int nvf_unpin(void *handle, void *host) { return hand_over_of(handle) ? handover::unpin(host) : -1; }

// Imports Vulkan VMAF's exported Win32 memory handle (`bytes`, `memory_type`, matching device/driver UUIDs)
// for GPU copies. Outputs a virtual base `*address` and opaque `*memory` handle for `nvf_unimport`.
// Returns 0 on success or a negative error (-4 if Vulkan VMAF is on a different GPU or driver).
NVF_API int nvf_import_vulkan(void *handle, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                              const unsigned char *device_uuid, const unsigned char *driver_uuid,
                              unsigned long long *address, void **memory) {
    if (!hand_over_of(handle)) return -1;
    return handover::import_memory(win32_handle, bytes, memory_type, device_uuid, driver_uuid, address, memory);
}

NVF_API void nvf_unimport(void *handle, void *memory) {
    if (hand_over_of(handle) && memory) handover::unimport(memory);
}

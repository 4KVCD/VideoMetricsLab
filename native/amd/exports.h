// The exports of AMD's two decoder libraries for the pictures they hand over (d3d11_hand_over.h), declared in
// decoder_abi.h. A library includes this once and defines hand_over_of.

#pragma once

#include "amd/d3d11_hand_over.h"

// The decoder's hand-over, or null if its pictures go through system memory: there is no GPU copy to make then.
handover::D3d11HandOver *hand_over_of(void *decoder);

// The slot's luma into memory nvf_import_vulkan imported (`dst`, an address it handed back), rows `dst_pitch` bytes
// apart, by the GPU.
NVF_API int nvf_copy_luma(void *handle, int slot, unsigned long long dst, long long dst_pitch) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.copy_luma(slot, dst, dst_pitch)) : NVF_ERROR;
}

// nvf_copy_luma, not waited for where the picture is held and the GPU has a timeline semaphore (nvf_timeline): *value is
// the semaphore's value once the copy is done, which the caller has the GPU wait for (Vulkan VMAF's vv_commit_after); 0
// when the copy was waited for.
NVF_API int nvf_copy_luma_async(void *handle, int slot, unsigned long long dst, long long dst_pitch,
                                unsigned long long *value) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    if (!h) return NVF_ERROR;
    uint64_t signalled = 0;
    const int result = h->result(h->slots.copy_luma(slot, dst, dst_pitch, &signalled));
    *value = signalled;
    return result;
}

// The slot's planes into memory nvf_import_vulkan imported, each at its own address (0: not wanted), rows `pitches`
// apart, by the GPU.
NVF_API int nvf_copy_planes(void *handle, int slot, const unsigned long long *addresses, const long long *pitches) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.copy_planes(slot, addresses, pitches)) : NVF_ERROR;
}

// nvf_copy_planes, not waited for as nvf_copy_luma_async.
NVF_API int nvf_copy_planes_async(void *handle, int slot, const unsigned long long *addresses, const long long *pitches,
                                  unsigned long long *value) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    if (!h) return NVF_ERROR;
    uint64_t signalled = 0;
    const int result = h->result(h->slots.copy_planes(slot, addresses, pitches, &signalled));
    *value = signalled;
    return result;
}

// The slot's planes, each to its own address in system memory (null: not wanted), rows `pitches` apart.
NVF_API int nvf_download_planes(void *handle, int slot, void *const *planes, const long long *pitches) {
    handover::D3d11HandOver *h = hand_over_of(handle);
    return h ? h->result(h->slots.download_planes(slot, planes, pitches)) : NVF_ERROR;
}

// The timeline semaphore that the copies not waited for signal, as an opaque Win32 handle (Vulkan's) the caller imports
// and closes (handover::export_timeline). 0, or -1 if the GPU has none (the copies are then waited for).
NVF_API int nvf_timeline(void *handle, void **win32) {
    handover::Device &g = handover::g_device;
    *win32 = nullptr;
    if (!hand_over_of(handle) || !g.timeline || !g.direct_pipelines[0]) return -1;
    return handover::export_timeline(win32);
}

// System memory (libvmaf's pictures) made known to the GPU, which then writes the planes into it itself
// (nvf_download_planes), for every decoder of the process that hands over. At 0 or below, the CPU copies into it instead.
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    return hand_over_of(handle) ? handover::pin(host, bytes) : -1;
}

NVF_API int nvf_unpin(void *handle, void *host) { return hand_over_of(handle) ? handover::unpin(host) : -1; }

// Vulkan VMAF's memory (vv_export's opaque Win32 handle of `bytes`, from `memory_type` of the device vv_shared_device
// names), for the copies: *address is what they are given, *memory what nvf_unimport frees. 0, or negative (-4: Vulkan
// VMAF is on another GPU or driver).
NVF_API int nvf_import_vulkan(void *handle, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                              const unsigned char *device_uuid, const unsigned char *driver_uuid,
                              unsigned long long *address, void **memory) {
    if (!hand_over_of(handle)) return -1;
    return handover::import_memory(win32_handle, bytes, memory_type, device_uuid, driver_uuid, address, memory);
}

NVF_API void nvf_unimport(void *handle, void *memory) {
    if (hand_over_of(handle) && memory) handover::unimport(memory);
}

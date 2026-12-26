#pragma once

#include <cstdint>
#include <string_view>

#include "vml/structural_gpu.h"

namespace vml::structural_policy {

using U = std::uint32_t;
// Keep features read from Vulkan separate from presentation text and
// user-selected benchmark modes. Capacity is the largest local heap.
struct Adapter {
    std::string_view model;
    bool apple;
    bool discrete;
    std::uint64_t capacity;
};

enum class SlotPlan { single, mandatory, opportunistic };

struct UploadPolicy {
    bool pipeline, concurrent, overlap, wide, staged;
};

// Device identity is immutable. The display name later includes memory and transport details.
constexpr UploadPolicy upload_policy(const Adapter& adapter, U width, U height, U threads,
                                     StructuralUpload mode, bool yuv) {
    const bool automatic = mode == StructuralUpload::automatic;
    const bool rtx3070 = adapter.model == "NVIDIA GeForce RTX 3070";
    const bool extra = mode == StructuralUpload::overlap || mode == StructuralUpload::wide;
    const bool wide = mode == StructuralUpload::wide;
    const bool pipeline = mode == StructuralUpload::pipeline ||
                          (automatic && rtx3070 && width == 3840 && height == 2160);
    const bool staged = mode == StructuralUpload::staged || (pipeline && !yuv) || (extra && rtx3070);
    const bool parallel = mode == StructuralUpload::concurrent ||
                          (automatic && adapter.discrete && adapter.model == "NVIDIA GeForce RTX 5090" &&
                           std::uint64_t(width) * height >= 3840ull * 2160 && threads >= 8);
    return {pipeline || yuv || extra, extra ? wide || !staged : parallel && !yuv, yuv || extra, wide, staged};
}

constexpr SlotPlan slot_plan(const Adapter& adapter, const UploadPolicy& policy,
                             StructuralUpload mode, U width, U height) {
    // Shared YUV decoders cannot run without both bound addresses.
    if (policy.overlap) return SlotPlan::mandatory;
    if (mode != StructuralUpload::automatic || width != 3840 || height != 2160)
        return SlotPlan::single;
    const bool apple_room = adapter.apple && adapter.capacity > (8ull << 30);
    return policy.concurrent || apple_room ? SlotPlan::opportunistic : SlotPlan::single;
}

}  // namespace vml::structural_policy

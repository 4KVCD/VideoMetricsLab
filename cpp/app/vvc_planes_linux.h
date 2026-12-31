#pragma once

#include <memory>
#include "ffmpeg_handles.h"
#include "decoder_abi.h"

namespace vml::app {

// The handover shader writes directly to three sampled linear images.
// The decoder owns the import. AVFrame references own the exported memory.
class VvcPlanes {
public:
    virtual ~VvcPlanes() = default;
    static std::unique_ptr<VvcPlanes> open(AVBufferRef*, const Params&, void* decoder,
                                           decltype(&nvf_import_vulkan), decltype(&nvf_unimport),
                                           decltype(&nvf_copy_planes));
    virtual bool pack(int slot, AVFrame& destination) = 0;
};

}  // namespace vml::app

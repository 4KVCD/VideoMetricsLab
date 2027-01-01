#pragma once

#include <memory>

struct AVBufferRef;
struct AVFrame;

namespace vml::app {

// One registration per texture allocation and GL context. All operations,
// including destruction, require the owning GL context to be current.
class CudaTextures {
public:
    static std::unique_ptr<CudaTextures> open(const AVBufferRef* device);
    virtual ~CudaTextures() = default;
    virtual void detach() = 0;
    virtual bool copy(const AVFrame& frame, const unsigned (&textures)[2], bool deep) = 0;
};

}  // namespace vml::app

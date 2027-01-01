#pragma once

#include <libplacebo/gpu.h>
#include <memory>

struct AVFrame;

namespace vml::app {

class CudaUpload {
public:
    virtual ~CudaUpload() = default;
    static std::unique_ptr<CudaUpload> open(pl_gpu gpu, const AVFrame& frame);
    virtual pl_buf copy(const AVFrame& frame, size_t pitch) = 0;
    virtual bool submit() = 0;
};

}  // namespace vml::app

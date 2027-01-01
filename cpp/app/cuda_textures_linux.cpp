#include "cuda_textures_linux.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include "ffmpeg_api.h"
#include "ffnvcodec/dynlink_cuda.h"
#include <libavutil/hwcontext_cuda.h>

#include "vml/platform/library.h"

namespace vml::app {
namespace {

struct Driver {
    platform::DynamicLibrary library = platform::DynamicLibrary::system("libcuda.so.1");
    tcuCtxPushCurrent_v2* push = library.function<tcuCtxPushCurrent_v2*>("cuCtxPushCurrent_v2");
    tcuCtxPopCurrent_v2* pop = library.function<tcuCtxPopCurrent_v2*>("cuCtxPopCurrent_v2");
    tcuCtxGetDevice* device = library.function<tcuCtxGetDevice*>("cuCtxGetDevice");
    tcuGLGetDevices_v2* devices = library.function<tcuGLGetDevices_v2*>("cuGLGetDevices_v2");
    tcuGraphicsGLRegisterImage* attach = library.function<tcuGraphicsGLRegisterImage*>("cuGraphicsGLRegisterImage");
    tcuGraphicsUnregisterResource* release =
        library.function<tcuGraphicsUnregisterResource*>("cuGraphicsUnregisterResource");
    tcuGraphicsMapResources* map = library.function<tcuGraphicsMapResources*>("cuGraphicsMapResources");
    tcuGraphicsUnmapResources* unmap = library.function<tcuGraphicsUnmapResources*>("cuGraphicsUnmapResources");
    tcuGraphicsSubResourceGetMappedArray* array =
        library.function<tcuGraphicsSubResourceGetMappedArray*>("cuGraphicsSubResourceGetMappedArray");
    tcuMemcpy2DAsync_v2* transfer = library.function<tcuMemcpy2DAsync_v2*>("cuMemcpy2DAsync_v2");
    tcuStreamSynchronize* wait = library.function<tcuStreamSynchronize*>("cuStreamSynchronize");
};

struct Current {
    const Driver& driver;
    bool active;
    Current(const Driver& api, CUcontext context) : driver(api), active(api.push(context) == CUDA_SUCCESS) {}
    ~Current() {
        CUcontext previous{};
        if (active) driver.pop(&previous);
    }
    Current(const Current&) = delete;
    Current& operator=(const Current&) = delete;
};

class RegisteredTextures final : public CudaTextures {
public:
    explicit RegisteredTextures(const AVCUDADeviceContext& device) : device_(device) {}
    ~RegisteredTextures() override { detach(); }

    bool matches() const {
        Current current(driver_, device_.cuda_ctx);
        CUdevice decode{}, gl[16]{};
        unsigned count = 0;
        if (!current.active || driver_.device(&decode) != CUDA_SUCCESS ||
            driver_.devices(&count, gl, 16, CU_GL_DEVICE_LIST_ALL) != CUDA_SUCCESS) return false;
        const auto listed = std::min<unsigned>(count, 16);
        return std::find(gl, gl + listed, decode) != gl + listed;
    }

    void detach() override {
        if (!planes_[0]) return;
        Current current(driver_, device_.cuda_ctx);
        if (current.active) release();
    }

    bool copy(const AVFrame& frame, const unsigned (&textures)[2], bool deep) override {
        const auto& frames = *reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data);
        if (frames.device_ctx->hwctx != &device_) return false;
        Current current(driver_, device_.cuda_ctx);
        if (!current.active) return false;
        if (!planes_[0]) {
            constexpr GLenum texture_2d = 0x0DE1;
            for (int i = 0; i < 2; ++i) {
                if (driver_.attach(&planes_[i], textures[i], texture_2d,
                                   CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD) != CUDA_SUCCESS) {
                    release();
                    return false;
                }
            }
        }
        if (driver_.map(2, planes_, device_.stream) != CUDA_SUCCESS) return false;
        const bool copied = copy_plane(frame, 0, deep) && copy_plane(frame, 1, deep);
        const bool unmapped = driver_.unmap(2, planes_, device_.stream) == CUDA_SUCCESS;
        return driver_.wait(device_.stream) == CUDA_SUCCESS && unmapped && copied;
    }

private:
    void release() {
        for (auto& plane : planes_) {
            if (plane) driver_.release(std::exchange(plane, nullptr));
        }
    }

    bool copy_plane(const AVFrame& frame, int i, bool deep) const {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = reinterpret_cast<std::uintptr_t>(frame.data[i]);
        copy.srcPitch = static_cast<std::size_t>(frame.linesize[i]);
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        // Each chroma texel has two components and covers two luma columns.
        copy.WidthInBytes = static_cast<std::size_t>(frame.width) * (deep ? 2U : 1U);
        copy.Height = static_cast<std::size_t>(frame.height >> i);
        return frame.linesize[i] > 0 && copy.srcPitch >= copy.WidthInBytes &&
               driver_.array(&copy.dstArray, planes_[i], 0, 0) == CUDA_SUCCESS &&
               driver_.transfer(&copy, device_.stream) == CUDA_SUCCESS;
    }

    Driver driver_;
    const AVCUDADeviceContext& device_;
    CUgraphicsResource planes_[2]{};
};

}  // namespace

std::unique_ptr<CudaTextures> CudaTextures::open(const AVBufferRef* device) {
    if (!device || std::getenv("WSL_DISTRO_NAME")) return {};
    const auto& hardware = *reinterpret_cast<const AVHWDeviceContext*>(device->data);
    if (hardware.type != AV_HWDEVICE_TYPE_CUDA || !hardware.hwctx) return {};
    try {
        auto result = std::make_unique<RegisteredTextures>(*static_cast<AVCUDADeviceContext*>(hardware.hwctx));
        if (result->matches()) return result;
    } catch (const platform::LibraryError&) {
        // The driver may expose decoding without the OpenGL sharing API.
    }
    return {};
}

}  // namespace vml::app

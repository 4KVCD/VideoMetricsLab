#include "cuda_upload_linux.h"

#include <cstring>
#include <unistd.h>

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
    tcuDeviceGetUuid* uuid = library.function<tcuDeviceGetUuid*>("cuDeviceGetUuid");
    tcuImportExternalMemory* import = library.function<tcuImportExternalMemory*>("cuImportExternalMemory");
    tcuExternalMemoryGetMappedBuffer* map =
        library.function<tcuExternalMemoryGetMappedBuffer*>("cuExternalMemoryGetMappedBuffer");
    tcuDestroyExternalMemory* destroy = library.function<tcuDestroyExternalMemory*>("cuDestroyExternalMemory");
    tcuMemFree_v2* free = library.function<tcuMemFree_v2*>("cuMemFree_v2");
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

const AVHWFramesContext& frames(const AVFrame& frame) {
    return *reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data);
}

class Buffers final : public CudaUpload {
    struct Slot {
        pl_buf buffer{};
        CUexternalMemory memory{};
        CUdeviceptr address{};
    };
    Driver driver_;
    pl_gpu gpu_;
    AVBufferRef* device_;
    AVCUDADeviceContext& cuda_;
    Slot slots_[2]{};
    int index_ = 0;

    void release(Slot& slot, bool active) {
        if (!slot.buffer) return;
        if (pl_buf_poll(gpu_, slot.buffer, 0)) pl_gpu_finish(gpu_);
        if (active && slot.address) driver_.free(slot.address);
        if (active && slot.memory) driver_.destroy(slot.memory);
        pl_buf_destroy(gpu_, &slot.buffer);
        slot = {};
    }

    bool allocate(Slot& slot, size_t bytes) {
        if (slot.buffer && slot.address && slot.buffer->params.size >= bytes) return true;
        release(slot, true);
        pl_buf_params params{};
        params.size = bytes;
        params.export_handle = PL_HANDLE_FD;
        slot.buffer = pl_buf_create(gpu_, &params);
        if (!slot.buffer || !pl_buf_export(gpu_, slot.buffer)) return false;
        const auto& shared = slot.buffer->shared_mem;
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
        desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
        desc.size = shared.size;
        // CUDA consumes the descriptor on success. libplacebo retains its own.
        desc.handle.fd = dup(shared.handle.fd);
        if (desc.handle.fd < 0) return false;
        if (driver_.import(&slot.memory, &desc) != CUDA_SUCCESS) {
            close(desc.handle.fd);
            return false;
        }
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC range{};
        range.offset = shared.offset;
        range.size = bytes;
        return driver_.map(&slot.address, slot.memory, &range) == CUDA_SUCCESS;
    }

public:
    Buffers(pl_gpu gpu, const AVHWFramesContext& source)
        : gpu_(gpu), device_(av_buffer_ref(source.device_ref)),
          cuda_(*static_cast<AVCUDADeviceContext*>(source.device_ctx->hwctx)) {}

    ~Buffers() override {
        if (!device_) return;
        {
            Current current(driver_, cuda_.cuda_ctx);
            for (auto& slot : slots_) release(slot, current.active);
        }
        av_buffer_unref(&device_);
    }

    bool matches() const {
        Current current(driver_, cuda_.cuda_ctx);
        CUdevice device{};
        CUuuid uuid{};
        return device_ && current.active && driver_.device(&device) == CUDA_SUCCESS &&
               driver_.uuid(&uuid, device) == CUDA_SUCCESS && std::memcmp(&uuid, gpu_->uuid, sizeof uuid) == 0;
    }

    pl_buf copy(const AVFrame& frame, size_t pitch) override {
        if (frames(frame).device_ctx->hwctx != &cuda_) return nullptr;
        Current current(driver_, cuda_.cuda_ctx);
        auto& slot = slots_[index_];
        const auto offset = pitch * size_t(frame.height);
        if (!current.active || !allocate(slot, offset + offset / 2)) return nullptr;
        if (pl_buf_poll(gpu_, slot.buffer, 0)) pl_gpu_finish(gpu_);
        bool complete = true;
        for (int i = 0; i < 2; ++i) {
            CUDA_MEMCPY2D plane{};
            plane.srcMemoryType = plane.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            plane.srcDevice = reinterpret_cast<uintptr_t>(frame.data[i]);
            plane.srcPitch = size_t(frame.linesize[i]);
            plane.dstDevice = slot.address + (i ? offset : 0);
            plane.dstPitch = plane.WidthInBytes = pitch;
            plane.Height = size_t(frame.height >> i);
            if (!plane.srcDevice || frame.linesize[i] <= 0 || plane.srcPitch < pitch ||
                driver_.transfer(&plane, cuda_.stream) != CUDA_SUCCESS) {
                complete = false;
                break;
            }
        }
        return driver_.wait(cuda_.stream) == CUDA_SUCCESS && complete ? slot.buffer : nullptr;
    }

    bool submit() override {
        // The next upload imports the buffer implicitly. Export after both
        // planes are read, and poll before reusing this slot two frames later.
        const bool ready = pl_buf_export(gpu_, slots_[index_].buffer);
        index_ ^= 1;
        return ready;
    }
};

}  // namespace

std::unique_ptr<CudaUpload> CudaUpload::open(pl_gpu gpu, const AVFrame& frame) {
    if (!(gpu->export_caps.buf & PL_HANDLE_FD) || !gpu->limits.buf_transfer || !frame.hw_frames_ctx ||
        frame.format != AV_PIX_FMT_CUDA) return {};
    try {
        auto upload = std::make_unique<Buffers>(gpu, frames(frame));
        if (upload->matches()) return upload;
    } catch (const platform::LibraryError&) {
        // Older drivers can decode without supporting Vulkan interop.
    }
    return {};
}

}  // namespace vml::app

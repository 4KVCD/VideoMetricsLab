#include "vml/vmaf_cuda.h"

#include <libvmaf/libvmaf_cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <system_error>

#include "vml/gpu_choice.h"
#include "vml/platform/library.h"
#include "vml/platform/system.h"
#include "vml/vmaf_vulkan.h"

#include "vml/app_log.h"

namespace vml {

namespace {

// Minimal CUDA driver API declarations needed for frame uploads (matching cuda.h).
using CudaResult = int;
using CudaDevice = int;
using CudaContext = struct CUctx_st*;
using CudaStream = struct CUstream_st*;
using CudaDevicePointer = unsigned long long;

// Mirrors CUDA_MEMCPY2D layout and field names.
struct CudaCopy2D {
    std::size_t srcXInBytes = 0;
    std::size_t srcY = 0;
    unsigned srcMemoryType = 0;
    const void* srcHost = nullptr;
    CudaDevicePointer srcDevice = 0;
    void* srcArray = nullptr;
    std::size_t srcPitch = 0;
    std::size_t dstXInBytes = 0;
    std::size_t dstY = 0;
    unsigned dstMemoryType = 0;
    void* dstHost = nullptr;
    CudaDevicePointer dstDevice = 0;
    void* dstArray = nullptr;
    std::size_t dstPitch = 0;
    std::size_t WidthInBytes = 0;
    std::size_t Height = 0;
};

constexpr unsigned memory_host = 1, memory_device = 2;  // CU_MEMORYTYPE_HOST, CU_MEMORYTYPE_DEVICE
constexpr unsigned host_alloc_portable = 1;              // CU_MEMHOSTALLOC_PORTABLE
constexpr unsigned stream_non_blocking = 1;              // CU_STREAM_NON_BLOCKING

// Dynamically loaded NVIDIA CUDA driver entry points used for frame uploads.
struct CudaDriver {
    explicit CudaDriver(platform::DynamicLibrary loaded)
        : library(std::move(loaded)),
          init(library.function<decltype(init)>("cuInit")),
          device_get(library.function<decltype(device_get)>("cuDeviceGet")),
          device_count(library.function<decltype(device_count)>("cuDeviceGetCount")),
          device_name(library.function<decltype(device_name)>("cuDeviceGetName")),
          primary_retain(library.function<decltype(primary_retain)>("cuDevicePrimaryCtxRetain")),
          primary_release(library.function<decltype(primary_release)>("cuDevicePrimaryCtxRelease_v2")),
          push_current(library.function<decltype(push_current)>("cuCtxPushCurrent_v2")),
          pop_current(library.function<decltype(pop_current)>("cuCtxPopCurrent_v2")),
          host_alloc(library.function<decltype(host_alloc)>("cuMemHostAlloc")),
          free_host(library.function<decltype(free_host)>("cuMemFreeHost")),
          stream_create(library.function<decltype(stream_create)>("cuStreamCreate")),
          stream_destroy(library.function<decltype(stream_destroy)>("cuStreamDestroy_v2")),
          copy_2d_async(library.function<decltype(copy_2d_async)>("cuMemcpy2DAsync_v2")),
          stream_synchronize(library.function<decltype(stream_synchronize)>("cuStreamSynchronize")),
          device_luid(reinterpret_cast<decltype(device_luid)>(library.find("cuDeviceGetLuid"))) {}

    platform::DynamicLibrary library;
    CudaResult (*init)(unsigned flags);
    CudaResult (*device_get)(CudaDevice* device, int ordinal);
    CudaResult (*device_count)(int* count);
    CudaResult (*device_name)(char* name, int length, CudaDevice device);
    CudaResult (*primary_retain)(CudaContext* context, CudaDevice device);
    CudaResult (*primary_release)(CudaDevice device);
    CudaResult (*push_current)(CudaContext context);
    CudaResult (*pop_current)(CudaContext* context);
    CudaResult (*host_alloc)(void** pointer, std::size_t bytes, unsigned flags);
    CudaResult (*free_host)(void* pointer);
    CudaResult (*stream_create)(CudaStream* stream, unsigned flags);
    CudaResult (*stream_destroy)(CudaStream stream);
    CudaResult (*copy_2d_async)(const CudaCopy2D* copy, CudaStream stream);
    CudaResult (*stream_synchronize)(CudaStream stream);
    // Windows-only; null on other platforms.
    CudaResult (*device_luid)(char* luid, unsigned* node_mask, CudaDevice device);
};

// Loads the CUDA driver library on first use, or throws LibvmafError if unavailable.
const CudaDriver& cuda_driver() {
    try {
#ifdef _WIN32
        static const CudaDriver loaded(platform::DynamicLibrary::system("nvcuda.dll"));
#else
        static const CudaDriver loaded(platform::DynamicLibrary::system("libcuda.so.1"));
#endif
        return loaded;
    } catch (const platform::LibraryError& error) {
        throw LibvmafError(error.what());
    }
}

// Throws LibvmafError if a CUDA call returned an error.
void check_cuda(CudaResult error, const std::string& what) {
    if (error != 0) {
        throw LibvmafError(what + " failed (CUDA error " + std::to_string(error) + ")");
    }
}

// Returns the CUDA device pointer of a libvmaf picture's luma plane.
std::uint64_t luma_address(const VmafPicture& picture) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(picture.data[0]));
}

// Copies `rows` x `row_bytes` from `plane` into contiguous packed memory at `target`.
void pack_plane(Plane plane, std::size_t rows, std::size_t row_bytes, std::uint8_t* target) {
    if (plane.stride == static_cast<std::ptrdiff_t>(row_bytes)) {
        std::memcpy(target, plane.data, rows * row_bytes);
        return;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        std::memcpy(target + row * row_bytes, plane.data + static_cast<std::ptrdiff_t>(row) * plane.stride,
                    row_bytes);
    }
}

}  // namespace

// Uploads host luma planes into libvmaf GPU pictures via one reusable pinned staging buffer
// per side on a dedicated non-blocking CUDA stream.
//
// Significantly faster than libvmaf's pageable host uploads (~330 vs ~180 4K 10-bit pairs/s
// on an RTX 5090). libvmaf's own HOST_PINNED pool is no faster because it allocates, locks,
// and zeroes a fresh buffer per fetch (~9 ms per 4K pair).
//
// Operates in libvmaf's primary CUDA context, pushed via RAII `Current` on the caller thread.
class CudaUpload {
public:
    CudaUpload(int width, int height, int sample, int device)
        : cu_(cuda_driver()),
          row_bytes_(static_cast<std::size_t>(width) * static_cast<std::size_t>(sample)),
          rows_(static_cast<std::size_t>(height)) {
        check_cuda(cu_.init(0), "Starting CUDA");
        check_cuda(cu_.device_get(&device_, device), "Finding the GPU");
        check_cuda(cu_.primary_retain(&context_, device_), "Taking the GPU");
        try {
            const Current current(*this);
            // Non-blocking stream so synchronizing waits only on uploads, not on libvmaf's work.
            check_cuda(cu_.stream_create(&stream_, stream_non_blocking), "Starting the upload");
            for (void*& buffer : staging_) {
                check_cuda(cu_.host_alloc(&buffer, luma_bytes(), host_alloc_portable),
                           "Allocating the upload's memory");
            }
        } catch (...) {
            close();
            throw;
        }
    }

    ~CudaUpload() { close(); }
    CudaUpload(const CudaUpload&) = delete;
    CudaUpload& operator=(const CudaUpload&) = delete;

    // RAII guard that pushes libvmaf's primary CUDA context onto the current thread.
    class Current {
    public:
        explicit Current(CudaUpload& upload) : cu_(upload.cu_) {
            check_cuda(cu_.push_current(upload.context_), "Taking the GPU");
        }
        ~Current() {
            CudaContext popped = nullptr;
            cu_.pop_current(&popped);
        }
        Current(const Current&) = delete;
        Current& operator=(const Current&) = delete;

    private:
        const CudaDriver& cu_;
    };

    // Packed byte sizes of a full luma plane and one row.
    std::size_t luma_bytes() const { return row_bytes_ * rows_; }
    std::size_t row_bytes() const { return row_bytes_; }

    // Returns the pinned staging buffer for `side` (0 = source, 1 = test) for send_staged().
    std::uint8_t* staging(int side) { return static_cast<std::uint8_t*>(staging_.at(static_cast<std::size_t>(side))); }

    // Packs `luma` into staging and queues an async 2D copy to GPU `address` (`pitch` bytes/row).
    // Requires `Current` on stack; call wait() before reusing `side`.
    void send(int side, Plane luma, std::uint64_t address, std::int64_t pitch) {
        pack_plane(luma, rows_, row_bytes_, staging(side));
        send_staged(side, address, pitch);
    }

    // Queues an async 2D copy from data already written into staging(side).
    void send_staged(int side, std::uint64_t address, std::int64_t pitch) {
        CudaCopy2D copy;
        copy.srcMemoryType = memory_host;
        copy.srcHost = staging(side);
        copy.srcPitch = row_bytes_;
        copy.dstMemoryType = memory_device;
        copy.dstDevice = address;
        copy.dstPitch = static_cast<std::size_t>(pitch);
        copy.WidthInBytes = row_bytes_;
        copy.Height = rows_;
        check_cuda(cu_.copy_2d_async(&copy, stream_), "Uploading a frame");
    }

    // Blocks until all queued async uploads finish.
    void wait() { check_cuda(cu_.stream_synchronize(stream_), "Uploading a frame"); }

    // No-throw wait for error unwind paths so staging memory isn't freed while DMA is in flight.
    void wait_quietly() { cu_.stream_synchronize(stream_); }

private:
    // Synchronizes and frees the stream, pinned buffers, and primary context reference.
    void close() {
        if (context_ == nullptr) {
            return;
        }
        if (cu_.push_current(context_) == 0) {
            if (stream_ != nullptr) {
                cu_.stream_synchronize(stream_);
                cu_.stream_destroy(stream_);
            }
            for (void* buffer : staging_) {
                if (buffer != nullptr) {
                    cu_.free_host(buffer);
                }
            }
            CudaContext popped = nullptr;
            cu_.pop_current(&popped);
        }
        stream_ = nullptr;
        staging_ = {};
        cu_.primary_release(device_);
        context_ = nullptr;
    }

    const CudaDriver& cu_;
    std::size_t row_bytes_;
    std::size_t rows_;
    CudaDevice device_ = 0;
    CudaContext context_ = nullptr;
    CudaStream stream_ = nullptr;
    std::array<void*, 2> staging_{};
};

std::string cuda_library_build() { return "libvmaf-fast " + libvmaf_fast_version() + " (CUDA)"; }

namespace {

// Enumerates CUDA GPUs in driver order (respecting CUDA_VISIBLE_DEVICES) with Windows LUIDs.
std::vector<CudaGpu> cuda_gpus() {
    std::vector<CudaGpu> gpus;
    try {
        const CudaDriver& cu = cuda_driver();
        int count = 0;
        if (cu.init(0) != 0 || cu.device_count(&count) != 0) {
            return gpus;
        }
        for (int index = 0; index < count; ++index) {
            CudaDevice device = 0;
            std::array<char, 256> name{};
            CudaGpu gpu;
            if (cu.device_get(&device, index) == 0) {
                if (cu.device_name(name.data(), static_cast<int>(name.size()), device) == 0) {
                    gpu.name.assign(name.data(), strnlen(name.data(), name.size()));
                }
                std::array<char, 8> luid{};
                unsigned node_mask = 0;
                if (cu.device_luid != nullptr && cu.device_luid(luid.data(), &node_mask, device) == 0) {
                    std::memcpy(&gpu.luid, luid.data(), sizeof(gpu.luid));
                }
            }
            gpus.push_back(std::move(gpu));  // Preserve ordinal indexing even if a query failed.
        }
    } catch (const LibvmafError&) {
        // No NVIDIA driver: no CUDA GPUs.
    }
    return gpus;
}

}  // namespace

std::optional<int> chosen_cuda_device() {
    const std::optional<std::string> chosen = chosen_gpu();
    if (!chosen) {
        return 0;
    }
    static std::mutex mutex;
    static std::map<std::string, std::optional<int>> known;
    const std::lock_guard lock(mutex);
    if (const auto found = known.find(*chosen); found != known.end()) {
        return found->second;
    }
    const std::optional<int> device = chosen_cuda_device_among(chosen, platform::gpu_adapters(), cuda_gpus);
    known.emplace(*chosen, device);
    return device;
}

CudaScorer::CudaScorer(int width, int height, int bit_depth,
                       const std::vector<std::pair<std::string, std::string>>& models, int n_subsample,
                       bool on_device)
    : library_(libvmaf()), step_(static_cast<unsigned>(std::max(1, n_subsample))) {
    if (library_.cuda_state_init == nullptr || library_.cuda_import_state == nullptr ||
        library_.cuda_preallocate_pictures == nullptr || library_.cuda_fetch_preallocated_picture == nullptr) {
        throw LibvmafError("the bundled libvmaf has no CUDA code");
    }
    const VmafConfiguration configuration{VMAF_LOG_LEVEL_ERROR, 0, step_, 0, 0};
    // On failure, vmaf_init frees the context without clearing the pointer; assign only on success.
    VmafContext* context = nullptr;
    check_libvmaf(library_.init(&context, configuration), "Starting libvmaf");
    context_ = context;
    try {
        const std::optional<int> device = chosen_cuda_device();
        if (!device) {
            throw LibvmafError("the GPU chosen is not one CUDA lists");
        }
        device_ = *device;
        // libvmaf defaults to CUDA device 0 unless given an explicit primary context.
        if (device_ != 0) {
            const CudaDriver& cu = cuda_driver();
            check_cuda(cu.init(0), "Starting CUDA");
            CudaDevice handle = 0;
            check_cuda(cu.device_get(&handle, device_), "Finding the GPU");
            CudaContext primary = nullptr;
            check_cuda(cu.primary_retain(&primary, handle), "Taking the GPU");
            device_handle_ = handle;
            device_context_ = primary;
        }
        // libvmaf copies the state internally; the small VmafCudaState struct is intentionally
        // leaked, matching libvmaf's own vmaf CLI.
        VmafCudaState* state = nullptr;
        check_libvmaf(library_.cuda_state_init(&state, VmafCudaConfiguration{device_context_}), "Starting CUDA");
        check_libvmaf(library_.cuda_import_state(context_, state), "Starting CUDA");
        for (const auto& [name, version] : models) {
            // model_load can fail after allocating `model`; register it first so close() frees it.
            VmafModel* model = nullptr;
            VmafModelConfig config{name.c_str(), 0};
            const int error = library_.model_load(&model, &config, version.c_str());
            if (model != nullptr) {
                models_.emplace_back(name, model);
            }
            check_libvmaf(error, "Loading the " + version + " model");
            check_libvmaf(library_.use_features_from_model(context_, model), "Setting up " + version);
        }
        // Preallocate GPU picture buffers filled either by NVDEC or CudaUpload.
        VmafCudaPictureConfiguration pictures{};
        pictures.pic_params.w = static_cast<unsigned>(width);
        pictures.pic_params.h = static_cast<unsigned>(height);
        pictures.pic_params.bpc = static_cast<unsigned>(bit_depth);
        pictures.pic_params.pix_fmt = VMAF_PIX_FMT_YUV420P;
        pictures.pic_prealloc_method = VMAF_CUDA_PICTURE_PREALLOCATION_METHOD_DEVICE;
        check_libvmaf(library_.cuda_preallocate_pictures(context_, pictures), "Allocating pictures");
        if (!on_device) {
            upload_ = std::make_unique<CudaUpload>(width, height, static_cast<int>(bytes_per_sample(bit_depth)),
                                                   device_);
        }
    } catch (...) {
        close();
        throw;
    }
    // Packed YUV420 frame size matching FFmpeg's odd-dimension chroma rounding.
    frame_bytes_ = PackedFrame(width, height, bit_depth).bytes();
}

CudaScorer::~CudaScorer() { close(); }

void CudaScorer::close() {
    upload_.reset();
    for (const auto& [name, model] : models_) {
        library_.model_destroy(model);
    }
    models_.clear();
    if (context_ != nullptr) {
        library_.close(context_);
        context_ = nullptr;
    }
    if (device_context_ != nullptr) {
        cuda_driver().primary_release(device_handle_);
        device_context_ = nullptr;
    }
}

void CudaScorer::add_pictures(const std::function<void(VmafPicture&, VmafPicture&)>& fill) {
    PooledPair pair(library_, context_, library_.cuda_fetch_preallocated_picture);
    fill(pair.reference, pair.distorted);
    pair.score(count_);
    ++count_;
}

void CudaScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    if (!upload_) {
        throw LibvmafError("this scorer takes pictures in GPU memory only");
    }
    const CudaUpload& upload = *upload_;
    for (const std::span<const std::uint8_t> frame : {reference, distorted}) {
        if (frame.size() < upload.luma_bytes()) {
            throw LibvmafError("a frame of " + std::to_string(frame.size()) + " bytes, where its luma alone is " +
                               std::to_string(upload.luma_bytes()));
        }
    }
    const auto packed = [&upload](std::span<const std::uint8_t> frame) {
        return FramePlanes{Plane{frame.data(), static_cast<std::ptrdiff_t>(upload.row_bytes())}};
    };
    add_planes(packed(reference), packed(distorted));
}

void CudaScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    if (!upload_) {
        throw LibvmafError("this scorer takes pictures in GPU memory only");
    }
    CudaUpload& upload = *upload_;
    const CudaUpload::Current current(upload);
    add_pictures([&](VmafPicture& source, VmafPicture& test) {
        // Queue both async uploads, then synchronize once; wait quietly on throw before releasing pictures.
        try {
            upload.send(0, reference[0], luma_address(source), source.stride[0]);
            upload.send(1, distorted[0], luma_address(test), test.stride[0]);
        } catch (...) {
            upload.wait_quietly();
            throw;
        }
        upload.wait();
    });
}

void CudaScorer::add_decoded(const Decoded& reference, const Decoded& distorted) {
    if (reference.copy && distorted.copy) {
        // Both frames are already on GPU; NVDEC manages its own CUDA context.
        add_pictures([&](VmafPicture& source, VmafPicture& test) {
            reference.copy(luma_address(source), source.stride[0]);
            distorted.copy(luma_address(test), test.stride[0]);
        });
        return;
    }
    if (!upload_) {
        throw LibvmafError("this scorer takes pictures in GPU memory only");
    }
    CudaUpload& upload = *upload_;
    // Either copy directly on GPU or stage into pinned host memory and upload.
    const auto give = [&upload](const Decoded& side, int index, VmafPicture& picture) {
        if (side.copy) {
            side.copy(luma_address(picture), picture.stride[0]);
        } else {
            side.write(upload.staging(index));
            upload.send_staged(index, luma_address(picture), picture.stride[0]);
        }
    };
    const CudaUpload::Current current(upload);
    add_pictures([&](VmafPicture& source, VmafPicture& test) {
        try {
            give(reference, 0, source);
            give(distorted, 1, test);
        } catch (...) {
            upload.wait_quietly();
            throw;
        }
        upload.wait();
    });
}

PairScores CudaScorer::finish() {
    PairScores result;
    if (count_ == 0) {
        for (const auto& [name, model] : models_) {
            result.by_metric.emplace_back(name, std::vector<double>());
        }
        return result;
    }
    check_libvmaf(library_.read_pictures(context_, nullptr, nullptr, 0), "Finishing");
    for (unsigned frame = 0; frame < count_; frame += step_) {
        result.frames.push_back(frame);
    }
    for (const auto& [name, model] : models_) {
        std::vector<double> scores;
        scores.reserve(result.frames.size());
        for (const unsigned frame : result.frames) {
            double value = 0.0;
            const int error = library_.score_at_index(context_, model, &value, frame);
            if (error != 0) {
                check_libvmaf(error, "Reading " + name + " for frame " + std::to_string(frame));
            }
            if (scores.empty()) {
                app_log::Logger("vml.benchmark").info("First VMAF prediction available");
            }
            scores.push_back(to_6_decimals(value));
        }
        result.by_metric.emplace_back(name, std::move(scores));
    }
    return result;
}

CudaProbe probe_cuda() {
    std::error_code missing;
    if (!std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), missing)) {
        return {false, "libvmaf with CUDA is not bundled"};
    }
    try {
        const char* version = libvmaf().version();
        // Reuse the Vulkan probe's synthetic test frames (flat, smooth, and textured regions).
        constexpr int width = 256, height = 144;
        const VulkanProbeFrames frames = vulkan_probe_frames(8, 3, width, height);
        CudaScorer scorer(width, height, 8, {{"vmaf", "vmaf_v0.6.1"}});
        for (std::size_t i = 0; i < frames.reference.size(); ++i) {
            scorer.add(frames.reference[i], frames.distorted[i]);
        }
        const PairScores scored = scorer.finish();
        const std::vector<double>& vmaf = scored.by_metric.at(0).second;
        if (vmaf.size() != frames.reference.size() ||
            !std::all_of(vmaf.begin(), vmaf.end(), [](double score) { return std::isfinite(score); })) {
            return {false, "libvmaf's GPU test scored nothing"};
        }
        return {true, "libvmaf " + std::string(version != nullptr ? version : "")};
    } catch (const LibvmafError& error) {
        return {false, error.what()};
    }
}

}  // namespace vml

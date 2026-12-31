// Internal helpers shared across direct_builtin*.cpp translation units.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "structural_native.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/direct_builtin.h"
#include "vml/frame_range.h"
#include "vml/gpu_frames.h"
#include "vml/score_identity.h"
#include "vml/structural.h"
#include "vml/structural_gpu.h"

namespace vml::direct_builtin_parts {

inline constexpr app_log::Logger logger("vml.direct_builtin");

// The version of a 3-SSIM or HDR score made from the decoder's own planes (`native`) or from FFmpeg's pictures.
inline std::string_view structural_version(std::string_view key, bool gpu, bool native) {
    if (key == "3ssim") {
        return native ? score_identity::structural_v2 : score_identity::structural_v3;
    }
    // GPU RGB48 now uses the same inverse PQ table as the CPU. Keep the
    // native YUV and CPU provenance so those saved scores stay reusable.
    return gpu && !native ? score_identity::structural_v2 : score_identity::structural_v1;
}

// Thread-safe collector for per-pair CPU metric scores, progress reporting, and first failure.
class ScoreBook {
public:
    // Minimum interval between progress updates after the first scored pair.
    static constexpr std::chrono::milliseconds progress_interval{250};

    ScoreBook(const std::vector<std::string>& keys, int step, long long total_units, ProgressCallback on_progress)
        : step_(step), total_units_(total_units), on_progress_(std::move(on_progress)), scores_(keys) {}
    ScoreBook(const ScoreBook&) = delete;
    ScoreBook& operator=(const ScoreBook&) = delete;

    // Stores scores for pair `number` (in metric key order) and throttles progress updates.
    void keep(long long number, const auto& values) {
        const std::lock_guard lock(mutex_);
        scores_.keep(static_cast<std::size_t>(number), values);
        ++finished_;
        const auto now = std::chrono::steady_clock::now();
        if (on_progress_ && (finished_ == 1 || now - reported_ >= progress_interval)) {
            reported_ = now;
            const long long units = finished_ * step_;
            on_progress_(units, whole_so_far(units, total_units_));
        }
    }

    // Records the first exception and signals all workers to stop.
    void fail(std::exception_ptr error) {
        const std::lock_guard lock(mutex_);
        if (!failure_) {
            failure_ = std::move(error);
        }
        stop_ = true;
    }

    // True once a worker has recorded a failure.
    const std::atomic<bool>& stopping() const { return stop_; }

    std::exception_ptr failure() const {
        const std::lock_guard lock(mutex_);
        return failure_;
    }

    // Transfers collected per-pair scores once all workers have joined.
    DirectScores take() { return std::move(scores_); }

private:
    const int step_;
    const long long total_units_;
    const ProgressCallback on_progress_;
    mutable std::mutex mutex_;
    DirectScores scores_;
    long long finished_ = 0;
    std::exception_ptr failure_;
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point reported_{};
};

inline void keep_structural(ScoreBook& book, long long number, const StructuralScores& result) {
    if (!number)
        logger.mark("Structural frame zero scored");
    book.keep(number, result);
}

// Native decoder plane scoring paths (direct_builtin_planes.cpp).
DirectScores score_cpu_planes(GpuFrameStream& a, GpuFrameStream& b, const std::vector<std::string>& keys,
                              const FrameRange& range, int step, long long total_units,
                              const ProgressCallback& on_progress, const CancelToken& cancel, StructuralOptions config,
                              std::array<StructuralYuv, 2> layout, std::size_t width, std::size_t height,
                              std::size_t workers);

DirectScores score_planes(GpuFrameStream& a, GpuFrameStream& b, std::future<std::unique_ptr<StructuralGpu>>& setup,
                          const std::vector<std::string>& keys, const FrameRange& range, int step,
                          long long total_units, const ProgressCallback& on_progress, const CancelToken& cancel);

}  // namespace vml::direct_builtin_parts

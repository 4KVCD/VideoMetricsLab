// Native decoder plane scoring paths for structural metrics (3-SSIM and HDR PU21),
// reading 4:2:0 YUV directly from GpuFrameStream on CPU SIMD or Vulkan GPU.
#include "direct_builtin_parts.h"
#include "submission_fence.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vml/frame_sync.h"
#include "vml/joining_thread.h"
#include "vml/python_text.h"

namespace vml::direct_builtin_parts {

// Each worker holds at most one picture from each decoder. Software frames
// stay borrowed until scoring ends. Hardware downloads reuse the worker's
// two native-size buffers and release the decoder slots immediately.
DirectScores score_cpu_planes(GpuFrameStream& a, GpuFrameStream& b, const std::vector<std::string>& keys,
                              const FrameRange& range, int step, long long total_units,
                              const ProgressCallback& on_progress, const CancelToken& cancel, StructuralOptions config,
                              std::array<StructuralYuv, 2> layout, std::size_t width, std::size_t height,
                              std::size_t workers) {
    ScoreBook book(keys, step, total_units, on_progress);
    std::mutex input, down_a, down_b;
    long long number = 0;
    bool ended = false;
    auto skipA = source_frames(range).decode_start, skipB = test_frames(range).decode_start;
    const bool luma = config.luma_only();
    const bool borrow_a = a.gives_planes(), borrow_b = b.gives_planes();
    const auto packing = [&](const StructuralYuv& frame) {
        return PackedFrame(static_cast<int>(width), static_cast<int>(height), frame.wide ? 10 : 8);
    };
    const auto packed_a = packing(layout[0]), packed_b = packing(layout[1]);
    struct Download {
        GpuFrameStream& stream;
        std::mutex& mutex;
        const PackedFrame& packed;
        std::unique_ptr<std::uint8_t[]> data{};
        bool pinned = false;

        void take(int slot, StructuralYuv& frame, bool luma_only) {
            const auto bytes = packed.bytes(luma_only);
            {
                const std::lock_guard lock(mutex);
                if (!data) {
                    data = std::make_unique_for_overwrite<std::uint8_t[]>(bytes);
                    pinned = stream.pin(data.get(), bytes);
                }
                stream.download(slot, {data.get(), bytes});
                stream.release(slot);
            }
            point_at(frame, packed.planes(data.get(), luma_only), luma_only);
        }
        ~Download() {
            if (pinned) {
                const std::lock_guard lock(mutex);
                stream.unpin(data.get());
            }
        }
    };
    auto run = [&, layout, config]() mutable {
        try {
            StructuralScratch scratch;
            Download left_data{a, down_a, packed_a}, right_data{b, down_b, packed_b};
            while (!book.stopping()) {
                std::unique_lock lock(input);
                if (ended || book.stopping() ||
                    (range.decode_end && number * step >= *range.decode_end - range.decode_start))
                    return;
                if ((skipA && !a.skip(skipA, cancel)) || (skipB && !b.skip(skipB, cancel))) {
                    ended = true;
                    return;
                }
                skipA = skipB = step - 1;
                const auto pair = next_slots(a, b, cancel);
                if (!pair) {
                    ended = true;
                    return;
                }
                const auto [left, right] = *pair;
                const auto index = number++;
                if (!index)
                    logger.mark("Structural first decoded pair ready");
                if (borrow_a)
                    point_at(layout[0], a.slot_planes(left), luma);
                if (borrow_b)
                    point_at(layout[1], b.slot_planes(right), luma);
                lock.unlock();
                if (!borrow_a)
                    left_data.take(left, layout[0], luma);
                if (!borrow_b)
                    right_data.take(right, layout[1], luma);
                const auto result = structural_yuv420(config, layout, width, height, scratch);
                if (borrow_a)
                    a.release(left);
                if (borrow_b)
                    b.release(right);
                keep_structural(book, index, result);
            }
        } catch (...) {
            book.fail(std::current_exception());
        }
    };
    logger.info("Structural CPU native YUV420: " + a.backend() + " / " + b.backend() + ", " + std::to_string(workers) +
                " workers");
    a.start();
    b.start();
    {
        std::vector<JoiningThread> threads;
        for (std::size_t i = 1; i < workers; ++i)
            threads.emplace_back(run);
        run();
    }
    if (auto failure = book.failure())
        std::rethrow_exception(failure);
    return book.take();
}

// The streams stay open until the scorer has released both imported buffers.
DirectScores score_planes(GpuFrameStream& a, GpuFrameStream& b, std::future<std::unique_ptr<StructuralGpu>>& setup,
                          const std::vector<std::string>& keys, const FrameRange& range, int step,
                          long long total_units, const ProgressCallback& on_progress, const CancelToken& cancel) {
    ScoreBook book(keys, step, total_units, on_progress);
    long long count = 0, completed = 0;
    std::unique_ptr<StructuralGpu> scorer;
    auto skipA = source_frames(range).decode_start, skipB = test_frames(range).decode_start;
    // With full-rate, phase-aligned inputs both FIFO pools advance in lockstep.
    // Keep the copy path when skipping could exhaust or desynchronize the slots.
    const bool direct = synchronized_slots(step, skipA, skipB) && a.accepts_output_slots() && b.accepts_output_slots();
    if (direct) {
        scorer = setup.get();
        scorer->bind(a, b, true);
    }
    a.start();
    b.start();
    for (auto at = range.decode_start; !range.decode_end || at < *range.decode_end; at += step) {
        if ((skipA && !a.skip(skipA, cancel)) || (skipB && !b.skip(skipB, cancel)))
            break;
        skipA = skipB = step - 1;
        const auto pair = next_slots(a, b, cancel);
        if (!pair) break;
        if (!count) {
            logger.mark("Structural first decoded pair ready");
            if (!direct) {
                scorer = setup.get();
                scorer->bind(a, b);
            }
            logger.info("Structural Vulkan scoring on " + scorer->name() + " for " + join(keys, ", "));
        }
        const auto [left, right] = *pair;
        const auto result = scorer->push_planes(left, right);
        if (!direct) {
            a.release(left);
            b.release(right);
        }
        ++count;
        if (result)
            keep_structural(book, completed++, *result);
    }
    if (scorer) {
        if (auto result = scorer->drain())
            keep_structural(book, completed++, *result);
        if (completed != count)
            throw DirectRunError("Incomplete structural plane scores");
        auto scores = book.take();
        scores.adapter = scorer->adapter();
        return scores;
    }
    return {};
}

}  // namespace vml::direct_builtin_parts

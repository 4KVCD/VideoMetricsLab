// Lightweight work-stealing thread pool for parallel row-band passes over a single
// frame (used by Butteraugli/SSIMULACRA2). Rows are split into bands claimed dynamically
// by the caller and worker threads; each row's computation is independent of band
// boundaries, keeping results bit-identical regardless of thread count.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace vml {

class RowPool {
public:
    // `threads` includes the calling thread (1 runs synchronously on the caller).
    explicit RowPool(std::size_t threads);
    ~RowPool();
    RowPool(const RowPool&) = delete;
    RowPool& operator=(const RowPool&) = delete;

    std::size_t threads() const { return workers_.size() + 1; }

    // Tells the CPU that this thread is waiting in a loop.
    static void relax();

    // Invokes fn(y0, y1) across bands covering [0, rows) and waits for completion.
    // Every band except possibly the last is a multiple of `align` rows (avoiding
    // false sharing on transposed writes).
    template <class F>
    void run(std::size_t rows, F&& fn, std::size_t align = 1) {
        if (rows == 0) return;
        const std::size_t band_rows = band_size(rows, align);
        if (workers_.empty() || band_rows >= rows) {
            fn(std::size_t{0}, rows);
            return;
        }
        using Fn = std::remove_reference_t<F>;
        dispatch(rows, band_rows, [](void* f, std::size_t y0, std::size_t y1) { (*static_cast<Fn*>(f))(y0, y1); },
                 const_cast<void*>(static_cast<const void*>(&fn)));
    }

    // Invokes fn(i) for every i in [0, count) across threads (chunked if count > kMaxBands).
    template <class F>
    void run_each(std::size_t count, F&& fn) {
        if (count == 0) return;
        const auto items = [&fn](std::size_t i0, std::size_t i1) {
            for (std::size_t i = i0; i < i1; ++i) fn(i);
        };
        if (workers_.empty() || count == 1) {
            items(0, count);
            return;
        }
        using Items = decltype(items);
        dispatch(count, (count + kMaxBands - 1) / kMaxBands,
                 [](void* f, std::size_t i0, std::size_t i1) { (*static_cast<const Items*>(f))(i0, i1); },
                 const_cast<void*>(static_cast<const void*>(&items)));
    }

private:
    using Call = void (*)(void* fn, std::size_t y0, std::size_t y1);

    static constexpr std::size_t kMaxBands = 0xFFFF;  // max value fitting in claim_'s 16-bit band fields

    std::size_t band_size(std::size_t rows, std::size_t align) const;
    void dispatch(std::size_t rows, std::size_t band_rows, Call call, void* fn);
    void take_bands(std::uint32_t pass) noexcept;  // callbacks must not throw (shared across threads)
    void worker();
    void stop_workers() noexcept;  // signals exit and joins all worker threads

    std::vector<std::thread> workers_;

    // Current pass parameters published before updating claim_ and pass_; atomic so
    // a straggling worker from a prior pass avoids data races before its CAS fails.
    std::atomic<Call> call_{nullptr};
    std::atomic<void*> fn_{nullptr};
    std::atomic<std::size_t> rows_{0};
    std::atomic<std::size_t> band_rows_{0};

    // Packed work-stealing word: [pass:32 | total_bands:16 | next_band:16].
    // CAS checks the pass number so late-waking threads cannot claim from a newer pass.
    std::atomic<std::uint64_t> claim_{0};
    std::atomic<std::uint32_t> pending_{0};   // unfinished bands in the current pass
    std::atomic<std::uint32_t> pass_{0};      // incremented per pass; idle workers wait on this
    std::atomic<std::uint32_t> sleepers_{0};  // workers currently sleeping on pass_ (skips notify when 0)
    std::atomic<bool> stop_{false};
};

}  // namespace vml

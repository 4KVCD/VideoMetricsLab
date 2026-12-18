// Persistent worker pool for scaling horizontal row bands in parallel (`scale_rows`), matching
// FFmpeg's slice-threaded scaler so CPU scaling does not bottleneck multithreaded decoders.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// Owns `count - 1` persistent worker threads; the calling thread executes the final band.
// `run()` dispatches bands `0 .. count() - 1` in parallel and blocks until all finish.
class BandWorkers {
public:
    explicit BandWorkers(int count) {
        for (int band = 0; band + 1 < count; band++) {
            threads_.emplace_back([this, band] { serve(band); });
        }
    }

    ~BandWorkers() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        started_.notify_all();
        for (std::thread &thread : threads_) thread.join();
    }

    BandWorkers(const BandWorkers &) = delete;
    BandWorkers &operator=(const BandWorkers &) = delete;

    int count() const { return static_cast<int>(threads_.size()) + 1; }

    // Executes `work(band)` concurrently for every `band` in `[0, count())` and waits for completion.
    void run(const std::function<void(int band)> &work) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_ = &work;
            busy_ = static_cast<int>(threads_.size());
            generation_++;
        }
        started_.notify_all();
        work(count() - 1);
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [this] { return busy_ == 0; });
        work_ = nullptr;
    }

private:
    void serve(int band) {
        unsigned long long seen = 0;
        for (;;) {
            const std::function<void(int)> *work;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                started_.wait(lock, [this, seen] { return stopping_ || generation_ != seen; });
                if (stopping_) return;
                seen = generation_;
                work = work_;
            }
            (*work)(band);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_--;
            }
            finished_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable started_, finished_;
    const std::function<void(int)> *work_ = nullptr;
    unsigned long long generation_ = 0;
    int busy_ = 0;
    bool stopping_ = false;
};

// Returns the starting output row for `band` out of `bands` partitioning `rows`
// (the first `rows % bands` bands receive one extra row).
inline int band_start(int rows, int bands, int band) {
    return band * (rows / bands) + std::min(band, rows % bands);
}

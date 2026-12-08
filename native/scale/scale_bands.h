// Threads that scale a picture's planes in bands of rows side by side
// (scale_rows): FFmpeg's scale filter scales in slices on threads too, and
// on one thread the CPU scaler holds back a decoder that decodes on many.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// `count` - 1 threads of its own, kept for the decoder's life; the caller's
// thread is the last band's. run() hands every thread one band and returns
// once all are done.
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

    // work(band) for every band from 0 to count() - 1, side by side.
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

// The first output row of `band` of `bands` over `rows` rows: equal bands,
// the first ones a row longer.
inline int band_start(int rows, int bands, int band) {
    return band * (rows / bands) + std::min(band, rows % bands);
}

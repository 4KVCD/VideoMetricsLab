// Tracks winding-down Video Compare worker threads (stopped decoders and presenter/audio
// teardown threads), scheduling deleteLater() once each finishes and supporting wait() on exit.
#pragma once

#include <QObject>
#include <QPointer>
#include <QThread>

#include <algorithm>
#include <iterator>
#include <set>
#include <vector>

namespace vml::app {

// UI-thread only.
class StoppingThreads {
public:
    // `owner` receives queued QThread::finished signals so lambdas disconnect on destruction.
    explicit StoppingThreads(QObject& owner) : owner_(owner) {}

    // Tracks a stopping decoder thread (counted against the concurrent-decoder cap until exited).
    void take_decoder(QThread* decoder) {
        decoders_.insert(decoder);
        take(decoder);
    }
    void take(QThread* thread) {
        threads_.insert(thread);
        QObject::connect(thread, &QThread::finished, &owner_,
                         [this, thread, alive = QPointer<QThread>(thread)] { let_go(thread, alive); });
        // Handle threads that already finished before connect() (guarding against double release via QPointer).
        if (thread->isFinished()) {
            let_go(thread, thread);
        }
    }

    // Counts or lists tracked threads that are still running.
    int decoders() const { return static_cast<int>(std::ranges::count_if(decoders_, &QThread::isRunning)); }
    std::vector<QThread*> running() const {
        std::vector<QThread*> found;
        std::ranges::copy_if(threads_, std::back_inserter(found), &QThread::isRunning);
        return found;
    }
    void wait() const {
        for (QThread* thread : threads_) {
            thread->wait();
        }
    }

private:
    void let_go(QThread* thread, const QPointer<QThread>& alive) {
        if (!alive) {
            return;  // Already deleted; avoid erasing a reused pointer address
        }
        decoders_.erase(thread);
        threads_.erase(thread);
        alive->deleteLater();
    }

    QObject& owner_;
    std::set<QThread*> threads_;
    std::set<QThread*> decoders_;  // Subset of threads_ that are video decoders
};

}  // namespace vml::app

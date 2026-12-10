// Video Compare's threads that are ending: the decoders no longer played, and
// what ends native playback's presenter and sound. Each is deleted, once,
// after it has ended; nothing waits for one but the view, as it goes.
#pragma once

#include <QObject>
#include <QPointer>
#include <QThread>

#include <algorithm>
#include <iterator>
#include <set>
#include <vector>

namespace vml::app {

// On the window's thread.
class StoppingThreads {
public:
    // `owner`: what holds this, for the threads' finished to come to.
    explicit StoppingThreads(QObject& owner) : owner_(owner) {}

    // A decoder told to stop (or ended by itself): it counts against the
    // limit of decoders until its thread has ended.
    void take_decoder(QThread* decoder) {
        decoders_.insert(decoder);
        take(decoder);
    }
    void take(QThread* thread) {
        threads_.insert(thread);
        QObject::connect(thread, &QThread::finished, &owner_,
                         [this, thread, alive = QPointer<QThread>(thread)] { let_go(thread, alive); });
        // Its finished can have come before, or be on its way: isFinished()
        // is true a moment before it is sent, and then finds the thread gone.
        if (thread->isFinished()) {
            let_go(thread, thread);
        }
    }

    // Those still running.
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
            return;  // gone already: another thread can have its address by now
        }
        decoders_.erase(thread);
        threads_.erase(thread);
        alive->deleteLater();
    }

    QObject& owner_;
    std::set<QThread*> threads_;
    std::set<QThread*> decoders_;  // those of them
};

}  // namespace vml::app

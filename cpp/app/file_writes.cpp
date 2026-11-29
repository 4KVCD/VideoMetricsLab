#include "file_writes.h"

#include <string>
#include <utility>

namespace vml::app {

FileWrites::FileWrites(WriteQueue& queue, QObject* parent) : QObject(parent), queue_(queue) {}

FileWrites::~FileWrites() {
    // The queue's thread still calls into this object until its last write
    // has ended (submit's done).
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return pending_ == 0; });
}

void FileWrites::submit(QString description, std::function<void()> write) {
    submit(std::move(description), std::move(write), {});
}

void FileWrites::submit(QString description, std::function<void()> write,
                        std::function<void(const QString& error)> done) {
    {
        const std::lock_guard lock(mutex_);
        ++pending_;
    }
    queue_.submit(std::move(write), [this, description = std::move(description),
                                     done = std::move(done)](const std::string& error) {
        // Posted to this object's thread, and dropped if it is gone: the
        // write's end first, then, after its last, became_idle.
        QMetaObject::invokeMethod(
            this,
            [this, description, done, failure = QString::fromStdString(error)] {
                if (done) {
                    done(failure);
                } else if (!failure.isEmpty()) {
                    emit write_failed(description, failure);
                }
            },
            Qt::QueuedConnection);
        // Under the lock, the last of this object's use here: the destructor
        // goes on only once it is released.
        const std::lock_guard lock(mutex_);
        if (--pending_ == 0) {
            QMetaObject::invokeMethod(this, [this] { emit became_idle(); }, Qt::QueuedConnection);
            idle_.notify_all();
        }
    });
}

bool FileWrites::wait_until_idle(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return idle_.wait_for(lock, timeout, [this] { return pending_ == 0; });
}

bool FileWrites::idle() {
    const std::lock_guard lock(mutex_);
    return pending_ == 0;
}

}  // namespace vml::app

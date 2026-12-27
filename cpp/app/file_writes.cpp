#include "file_writes.h"

#include <exception>
#include <string>
#include <utility>

namespace vml::app {

FileWrites::FileWrites(WriteQueue& queue, QObject* parent) : QObject(parent), queue_(queue) {}

FileWrites::~FileWrites() {
    // Wait for all queued callbacks to finish before destroying `this`.
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return pending_ == 0; });
}

void FileWrites::submit(QString description, std::function<void()> write) {
    submit(std::move(description), std::move(write), {});
}

void FileWrites::submit(QString description, std::function<void()> write,
                        std::function<void(const QString& error)> done) {
    auto finish = [this, description = std::move(description), done = std::move(done)](const std::string& error) mutable {
        // Post completion to this object's thread (auto-dropped if destroyed), then became_idle if empty.
        QMetaObject::invokeMethod(
            this,
            [this, description = std::move(description), done = std::move(done),
             failure = QString::fromStdString(error)] {
                if (done) {
                    done(failure);
                } else if (!failure.isEmpty()) {
                    emit write_failed(description, failure);
                }
            },
            Qt::QueuedConnection);
        // Decrement under mutex_ as the final access to `this` so ~FileWrites() can safely proceed.
        const std::lock_guard lock(mutex_);
        if (--pending_ == 0) {
            QMetaObject::invokeMethod(this, [this] { emit became_idle(); }, Qt::QueuedConnection);
            idle_.notify_all();
        }
    };
    {
        const std::lock_guard lock(mutex_);
        ++pending_;
    }
    // A rejected worker never calls back. Report it just like an unsuccessful write
    // so the window can finish the operation and shutdown can drain pending writes.
    try {
        queue_.submit(std::move(write), finish);
    } catch (const std::exception& error) {
        finish(*error.what() ? error.what() : "an unknown error");
    } catch (...) {
        finish("an unknown error");
    }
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

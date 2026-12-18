// Qt bridge over WriteQueue (Session::writes) for off-thread file writes (saved scores, run files,
// exports). Marshals completion/failure notifications and became_idle() back to the GUI thread.
#pragma once

#include <QObject>
#include <QString>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>

#include "vml/write_queue.h"

namespace vml::app {

class FileWrites : public QObject {
    Q_OBJECT

public:
    explicit FileWrites(WriteQueue& queue, QObject* parent = nullptr);
    // Blocks until all writes queued through this instance finish so no results are lost.
    ~FileWrites() override;

    // Queues `write` on the background WriteQueue; failures emit write_failed().
    void submit(QString description, std::function<void()> write);
    // Queues `write` and invokes `done(error)` on this object's thread (empty error = success).
    void submit(QString description, std::function<void()> write, std::function<void(const QString& error)> done);

    bool wait_until_idle(std::chrono::milliseconds timeout);
    bool idle();

signals:
    void write_failed(const QString& description, const QString& error);
    // Emitted after the last pending write completes; recheck idle() in case new writes were queued.
    void became_idle();

private:
    WriteQueue& queue_;
    std::mutex mutex_;
    std::condition_variable idle_;
    int pending_ = 0;  // queued by this object, not yet run
};

}  // namespace vml::app

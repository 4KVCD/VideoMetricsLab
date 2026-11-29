// The window's file writes (saved scores, a saved run, exports), run on the
// process's write queue (vml/write_queue.h, Session::writes) off the
// window's thread: a feature-length video's scores take seconds to write,
// and written in the handler that shows a finished video they would freeze
// the window just as its result arrives. Each write's end, and the moment
// the writes this object queued have all run, are told on the window's
// thread, in the order they came.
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
    // Waits for the writes it queued: one cut short would lose a result.
    ~FileWrites() override;

    // Queues a write, to run after those already queued (by any FileWrites).
    // It runs on another thread, so it must not touch a widget: give it
    // plain data. A failure is told by write_failed.
    void submit(QString description, std::function<void()> write);
    // The same, then `done` called on this object's thread with the error
    // (empty: written) in place of write_failed: an export, which says how
    // it went on the window's indicator.
    void submit(QString description, std::function<void()> write, std::function<void(const QString& error)> done);

    // Waits until every write this object queued has run, for at most
    // `timeout`; whether they all have.
    bool wait_until_idle(std::chrono::milliseconds timeout);

    // Whether every write this object queued has run.
    bool idle();

signals:
    // A write failed: what it was writing, and why.
    void write_failed(const QString& description, const QString& error);
    // The last write this object queued has run (after its `done`, or its
    // write_failed). By the time a receiver hears it, another may have been
    // queued: check idle().
    void became_idle();

private:
    WriteQueue& queue_;
    std::mutex mutex_;
    std::condition_variable idle_;
    int pending_ = 0;  // queued by this object, not yet run
};

}  // namespace vml::app

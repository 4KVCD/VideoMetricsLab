// Tracks file scan state for BitratePanel: queued files, the active scan, and files awaiting a
// user-entered frame rate. Stores BitratePanel keys only; the panel drives the scans and UI.
#pragma once

#include <QString>

#include <optional>
#include <set>
#include <vector>

#include "vml/cancel.h"

namespace vml::app {

class BitrateQueue {
public:
    // Only one scan runs at a time; `stopping` is true after Stop until the active scan exits.
    bool reading() const { return scan_.has_value(); }
    bool stopping() const { return scan_ && scan_->stopping; }

    // Returns true if the active scan has not yet finished reading `key`.
    bool to_be_read(const QString& key) const { return scan_ && scan_->unread.contains(key); }
    // Queues `key` for the next scan. Returns false if the active scan will already read it or is stopping.
    bool add(const QString& key);
    // Remove waiting files together. The active scan keeps its own copy.
    void drop(const std::set<QString>& keys);
    bool waiting() const { return !waiting_.empty(); }
    // Moves and returns all queued keys to start the next scan.
    std::vector<QString> take_waiting();

    // Records that a scan of `keys` started with `cancel`; `failed` carries the last failed file from earlier scans.
    void started(const std::vector<QString>& keys, CancelToken cancel, const QString& failed);
    void read(const QString& key);
    void failed(const QString& key);
    // Marks `key` as needing a user-supplied frame rate (kept unread so Stop reports it as unfinished).
    void wants_frame_rate(const QString& key) { frame_rates_wanted_.push_back(key); }
    bool frame_rates_wanted() const { return !frame_rates_wanted_.empty(); }
    std::vector<QString> take_frame_rates_wanted();

    // Cancels the active scan (if any) and clears/returns all queued keys.
    std::vector<QString> stop();

    struct Ended {
        bool stopped = false;
        std::vector<QString> unread;  // Keys left unread because the scan was stopped
        QString failed;               // Last failed file, or empty if none failed
    };
    // Marks the active scan as finished and returns its summary.
    Ended finish();

private:
    struct Scan {
        CancelToken cancel;
        std::set<QString> unread;
        bool stopping = false;
        QString failed;
    };
    std::vector<QString> waiting_;  // Submission order.
    std::set<QString> queued_;
    std::vector<QString> frame_rates_wanted_;
    std::optional<Scan> scan_;
};

}  // namespace vml::app

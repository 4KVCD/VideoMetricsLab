// The Bitrate Viewer's reading of files: those waiting, those of the scan under way, and those whose frame rate the
// user is to be asked for. Holds names only (BitratePanel's keys); the panel starts the scans and shows the files.
#pragma once

#include <QString>

#include <optional>
#include <set>
#include <vector>

#include "vml/cancel.h"

namespace vml::app {

class BitrateQueue {
public:
    // One scan runs at a time; `stopping` from Stop until it has ended.
    bool reading() const { return scan_.has_value(); }
    bool stopping() const { return scan_ && scan_->stopping; }

    // Whether the scan under way is still to read `key`.
    bool to_be_read(const QString& key) const { return scan_ && scan_->unread.contains(key); }
    // Has `key` wait for the next scan. False where it does not: the scan under way is still to read it, or is
    // being stopped.
    bool add(const QString& key);
    // `key` waits no longer. One the scan under way is to read is still read.
    void drop(const QString& key);
    bool waiting() const { return !waiting_.empty(); }
    // Those waiting, to start a scan with.
    std::vector<QString> take_waiting();

    // A scan of `keys` runs, stopped by `cancel`. `failed`: the file that failed last in the scans before it.
    void started(const std::vector<QString>& keys, CancelToken cancel, const QString& failed);
    void read(const QString& key);
    void failed(const QString& key);
    // `key` needs a frame rate from the user first. It counts as unread, so that Stop says so.
    void wants_frame_rate(const QString& key) { frame_rates_wanted_.push_back(key); }
    bool frame_rates_wanted() const { return !frame_rates_wanted_.empty(); }
    std::vector<QString> take_frame_rates_wanted();

    // Stops the scan under way, if any, and lets go of those waiting, which it returns.
    std::vector<QString> stop();

    struct Ended {
        bool stopped = false;
        std::vector<QString> unread;  // left unread by a scan stopped
        QString failed;               // the file that failed last, or empty
    };
    // The scan has ended.
    Ended finish();

private:
    struct Scan {
        CancelToken cancel;
        std::set<QString> unread;
        bool stopping = false;
        QString failed;
    };
    std::vector<QString> waiting_;
    std::vector<QString> frame_rates_wanted_;
    std::optional<Scan> scan_;
};

}  // namespace vml::app

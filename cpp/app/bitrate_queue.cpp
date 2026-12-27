#include "bitrate_queue.h"

#include <algorithm>
#include <utility>

namespace vml::app {

bool BitrateQueue::add(const QString& key) {
    if (stopping() || to_be_read(key)) {
        return false;
    }
    if (queued_.insert(key).second) waiting_.push_back(key);
    return true;
}

void BitrateQueue::drop(const std::set<QString>& keys) {
    std::erase_if(waiting_, [&](const QString& key) { return keys.contains(key); });
    for (const QString& key : keys) queued_.erase(key);
}

std::vector<QString> BitrateQueue::take_waiting() {
    queued_.clear();
    return std::exchange(waiting_, {});
}

void BitrateQueue::started(const std::vector<QString>& keys, CancelToken cancel, const QString& failed) {
    scan_ = Scan{std::move(cancel), {keys.begin(), keys.end()}, false, failed};
}

void BitrateQueue::read(const QString& key) {
    if (scan_) {
        scan_->unread.erase(key);
    }
}

void BitrateQueue::failed(const QString& key) {
    read(key);
    if (scan_) {
        scan_->failed = key;
    }
}

std::vector<QString> BitrateQueue::take_frame_rates_wanted() { return std::exchange(frame_rates_wanted_, {}); }

std::vector<QString> BitrateQueue::stop() {
    if (scan_) {
        scan_->stopping = true;
        scan_->cancel.cancel();
    }
    return take_waiting();
}

BitrateQueue::Ended BitrateQueue::finish() {
    if (!scan_) {
        return {};
    }
    const Scan scan = *std::exchange(scan_, std::nullopt);
    if (!scan.stopping) {
        return {false, {}, scan.failed};
    }
    frame_rates_wanted_.clear();
    return {true, {scan.unread.begin(), scan.unread.end()}, scan.failed};
}

}  // namespace vml::app

// The still frames Video Compare extracted last, and why some could not be, by what each was made from.
#pragma once

#include <QImage>
#include <QString>

#include <compare>  // IWYU pragma: keep (the defaulted operator<=> below names nothing from it)
#include <deque>
#include <map>
#include <string>
#include <utility>

namespace vml::app {

// A frame kept: whose, which, and what it is made from. A pair keeps its
// identity while what its frames are made from changes (its black bars
// found, its scaling edited, another reference chosen), and a frame kept
// from before must not stand for the new one.
struct StillKey {
    std::string identity;  // the pair's
    long long frame = 0;
    int side = 0;
    std::string file;     // the side's video
    std::string timing;   // where its frames start, and the frame rate
    std::string colours;  // PreviewColorSettings::cache_token
    std::string filters;  // the crops, the scaling, the tone mapping
    std::string grain;    // what its film grain depends on (still_grain)
    auto operator<=>(const StillKey&) const = default;
};

class KeptStills {
public:
    // The frame kept for `key`, or null.
    const QImage* find(const StillKey& key) const;
    // Looks up `key` and marks it most-recently-used (evicted last).
    const QImage* use(const StillKey& key);
    // Keeps `image`, letting go of the oldest beyond 12 frames or 192 MB (the newest two are always kept: a pair's).
    void keep(const StillKey& key, const QImage& image);
    void forget_images() { images_.clear(); }

    void fail(const StillKey& key, const QString& error) { errors_[key] = error; }
    // Why `key` could not be extracted, or null.
    const QString* error(const StillKey& key) const;
    void forget_errors() { errors_.clear(); }

private:
    qsizetype bytes() const;

    std::deque<std::pair<StillKey, QImage>> images_;  // oldest first
    std::map<StillKey, QString> errors_;
};

}  // namespace vml::app

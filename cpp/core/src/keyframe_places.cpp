#include "keyframe_places.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <numeric>

namespace vml::alignment_parts {

namespace {

constexpr std::size_t print_pixels = static_cast<std::size_t>(keyframe_print_width) * keyframe_print_height;

// A place this like is worth proving: a true one has 0.96 or more, other films' pictures reached 0.87 (200 cuts of
// seven encodes of two films, 2026-12-10).
constexpr float worth_proving = 0.80F;
constexpr std::size_t most_proven = 3;

// A picture's spread in 8-bit levels: below the first it is flat (black, a plain card); between the two it has too
// little to tell that another is not it.
constexpr double flat_below = 3.0;
constexpr double tells_from = 6.0;

// Fingerprints with their means taken out and their spreads made `unit`: the product of two is their correlation,
// times unit squared. Whole numbers, which the compiler multiplies many at a time.
constexpr double unit = 256.0;
struct Pictures {
    std::vector<std::int16_t> values;
    std::vector<double> spread;

    std::size_t count() const { return spread.size(); }
    const std::int16_t* of(std::size_t i) const { return values.data() + i * print_pixels; }
    bool flat(std::size_t i) const { return spread[i] < flat_below; }
    bool tells(std::size_t i) const { return spread[i] >= tells_from; }
};

Pictures pictures_of(const std::vector<std::uint8_t>& luma) {
    Pictures pictures;
    const std::size_t count = luma.size() / print_pixels;
    pictures.values.resize(count * print_pixels);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t* print = luma.data() + i * print_pixels;
        const double mean = std::accumulate(print, print + print_pixels, 0.0) / static_cast<double>(print_pixels);
        double energy = 0;
        for (std::size_t k = 0; k < print_pixels; ++k) {
            energy += (print[k] - mean) * (print[k] - mean);
        }
        const double spread = std::sqrt(energy / static_cast<double>(print_pixels));
        pictures.spread.push_back(spread);
        if (spread >= flat_below) {
            std::int16_t* to = pictures.values.data() + i * print_pixels;
            for (std::size_t k = 0; k < print_pixels; ++k) {
                to[k] = static_cast<std::int16_t>(std::lround((print[k] - mean) * unit / spread));
            }
        }
    }
    return pictures;
}

// 0 to 1.
float likeness(const std::int16_t* a, const std::int16_t* b) {
    int sum = 0;  // at most print_pixels * unit squared: 151 million
    for (std::size_t k = 0; k < print_pixels; ++k) {
        sum += a[k] * b[k];
    }
    return std::clamp(static_cast<float>(sum / (unit * unit * static_cast<double>(print_pixels))), 0.0F, 1.0F);
}

// What the keyframes say of one place.
struct Said {
    float best = 0;
    float second = 0;
    int keyframes = 0;  // those that tell

    void add(float now) {
        second = std::max(second, std::min(best, now));
        best = std::max(best, now);
        ++keyframes;
    }
    float mean() const { return keyframes >= 2 ? (best + second) / 2 : best; }
};

// What one keyframe says of the clip's being at one place: whether it tells, and how like the two are.
struct Word {
    bool tells = false;
    float like = 0;
};

// Keyframe `j` against each of the clip's pictures: the likest within `near` of it, as the keyframes' times say only
// about which frame they are. Flat against flat says nothing, flat against a picture says no.
std::vector<Word> words_of(const Pictures& keyframes, std::size_t j, const Pictures& clip, long long near) {
    const auto count = static_cast<long long>(clip.count());
    std::vector<float> like(clip.count(), 0.0F);
    if (!keyframes.flat(j)) {
        for (std::size_t i = 0; i < clip.count(); ++i) {
            if (!clip.flat(i)) {
                like[i] = likeness(keyframes.of(j), clip.of(i));
            }
        }
    }
    std::vector<Word> words(clip.count());
    for (long long i = 0; i < count; ++i) {
        Word& word = words[static_cast<std::size_t>(i)];
        bool all_tell = true;
        for (long long n = std::max(0LL, i - near); n < std::min(count, i + near + 1); ++n) {
            word.like = std::max(word.like, like[static_cast<std::size_t>(n)]);
            all_tell = all_tell && clip.tells(static_cast<std::size_t>(n));
        }
        word.tells = keyframes.flat(j) ? all_tell : keyframes.tells(j) || clip.tells(static_cast<std::size_t>(i));
    }
    return words;
}

}  // namespace

KeyframePlaces::KeyframePlaces(const Fingerprints& clip, const KeyframePrints& keyframes, long long film_frames,
                               double fps)
    : fps_(fps), clip_frames_(clip.count()) {
    const long long places = film_frames - clip_frames_ + 1;
    if (places <= 0 || clip_frames_ <= 0) {
        return;
    }
    const Pictures film = pictures_of(keyframes.luma);
    const Pictures pictures = pictures_of(clip.luma);
    std::vector<Said> said(static_cast<std::size_t>(places));
    for (std::size_t j = 0; j < film.count(); ++j) {
        const long long frame = std::llround(keyframes.at[j] * fps);
        const std::vector<Word> words = words_of(film, j, pictures, std::llround(fps / 2));
        // The places that put one of the clip's frames, `i`, on this keyframe
        for (long long i = std::max(0LL, frame - places + 1); i < std::min(clip_frames_, frame + 1); ++i) {
            if (const Word& word = words[static_cast<std::size_t>(i)]; word.tells) {
                said[static_cast<std::size_t>(frame - i)].add(word.like);
            }
        }
    }
    likeness_.reserve(said.size());
    for (std::size_t place = 0; place < said.size(); ++place) {
        likeness_.push_back(said[place].mean());
        if (said[place].keyframes < 2 && likeness_.back() < worth_proving) {
            open_.push_back(static_cast<long long>(place));
        }
    }
}

std::vector<long long> KeyframePlaces::best(double apart) const {
    const auto like = [this](long long place) { return likeness_[static_cast<std::size_t>(place)]; };
    std::vector<long long> order;
    for (long long place = 0; place < static_cast<long long>(likeness_.size()); ++place) {
        if (like(place) >= worth_proving) {
            order.push_back(place);
        }
    }
    std::ranges::stable_sort(order, [&like](long long a, long long b) { return like(a) > like(b); });
    const long long nearest = std::llround(apart * fps_);
    std::vector<long long> best;
    for (const long long place : order) {
        if (best.size() < most_proven &&
            std::ranges::none_of(best, [&](long long other) { return std::llabs(other - place) <= nearest; })) {
            best.push_back(place);
        }
    }
    return best;
}

std::vector<double> KeyframePlaces::would_tell() const {
    const auto seconds = [this](long long frame) { return static_cast<double>(frame) / fps_; };
    std::vector<double> times;
    long long next = 0;  // the grid's first point not taken
    for (const long long place : open_) {
        next = std::max(next, std::llround(std::ceil(seconds(place) / finest)));
        for (; static_cast<double>(next) * finest <= seconds(place + clip_frames_); ++next) {
            times.push_back(static_cast<double>(next) * finest);
        }
    }
    return times;
}

}  // namespace vml::alignment_parts

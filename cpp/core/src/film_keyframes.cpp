#include "film_keyframes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "alignment_parts.h"
#include "crop_keyframes.h"
#include "packet_reader.h"
#include "small_reads.h"
#include "vml/colour.h"
#include "vml/ffmpeg_tools.h"
#include "vml/keyframe_previews.h"
#include "vml/platform/paths.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"

namespace vml::alignment_parts {

namespace {

using Print = std::vector<std::uint8_t>;

// Downsamples a cropped keyframe luma plane into a full-range fingerprint grid.
Print print_of(const KeyframePicture& picture, const std::optional<CropBox>& crop, bool limited) {
    const CropBox box = crop.value_or(CropBox{picture.width, picture.height, 0, 0});
    const bool deep = picture.depth > 8;
    Print print;
    print.reserve(static_cast<std::size_t>(keyframe_print_width) * keyframe_print_height);
    for (int y = 0; y < keyframe_print_height; ++y) {
        const int top = box.y + box.h * y / keyframe_print_height;
        const int bottom = std::max(top + 1, box.y + box.h * (y + 1) / keyframe_print_height);
        for (int x = 0; x < keyframe_print_width; ++x) {
            const int left = box.x + box.w * x / keyframe_print_width;
            const int right = std::max(left + 1, box.x + box.w * (x + 1) / keyframe_print_width);
            std::uint64_t sum = 0;
            for (int row = top; row < bottom; ++row) {
                const std::uint8_t* samples = picture.luma + static_cast<std::ptrdiff_t>(row) * picture.pitch;
                for (int column = left; column < right; ++column) {
                    sum += deep ? reinterpret_cast<const std::uint16_t*>(samples)[column] : samples[column];
                }
            }
            const double area = static_cast<double>(bottom - top) * (right - left) * (1 << (picture.depth - 8));
            print.push_back(full_range_level(static_cast<double>(sum) / area, limited));
        }
    }
    return print;
}

// Process-local cache for the most recently queried reference film's keyframes.
struct KeptFilm {
    std::string key;
    std::set<long long> asked;            // requested timestamps in milliseconds
    std::map<long long, Print> keyframes;  // decoded keyframes by PTS in microseconds
};
std::mutex kept_mutex;
KeptFilm& kept_film() {
    static KeptFilm film;
    return film;
}

// One reading of a film's keyframes: its workers and what they share.
class Reading {
public:
    Reading(const std::string& ffmpeg, const VideoInfo& film, const std::optional<CropBox>& crop,
            const std::vector<double>& times, const CancelToken& cancel, const std::function<void(double)>& progress)
        : ffmpeg_(ffmpeg), film_(film), crop_(crop), times_(times), cancel_(cancel), progress_(progress) {}

    std::map<long long, Print> run() {
        // Partition timestamps into contiguous slices so each worker seeks forward only.
        const std::size_t count = times_.size();
        const std::size_t workers = std::min<std::size_t>(crop_parts::keyframe_preview_jobs(film_), count);
        std::vector<std::future<void>> working;
        for (std::size_t i = 0; i < workers; ++i) {
            working.push_back(std::async(std::launch::async, [this, from = count * i / workers,
                                                              to = count * (i + 1) / workers] { read(from, to); }));
        }
        for (std::future<void>& worker : working) {
            worker.wait();
        }
        for (std::future<void>& worker : working) {
            worker.get();
        }
        cancel_.throw_if_cancelled();
        return std::move(got_);
    }
    bool no_index() const { return no_index_; }

private:
    void read(std::size_t from, std::size_t to) {
        if (crop_parts::is_av2(film_)) {
            read_av2(from, to);
            return;
        }
        std::string why;
        const std::vector<double> part(times_.begin() + static_cast<std::ptrdiff_t>(from),
                                       times_.begin() + static_cast<std::ptrdiff_t>(to));
        const SampledKeyframes done = software_sampled_keyframes(
            film_.path, part, [this] { return cancel_.cancelled(); },
            [this](const KeyframePicture& picture) { add(picture); }, why);
        if (done == SampledKeyframes::no_index) {
            no_index_ = true;
            logger.info("Alignment: " + platform::path_text(film_.path.filename()) +
                        " has no index to find its keyframes by");
        } else if (done == SampledKeyframes::refused) {
            logger.info("Alignment: FFmpeg reads the keyframes of " + platform::path_text(film_.path.filename()) +
                        " (" + why + ")");
            for (const double time : part) {
                read_by_ffmpeg(time);
            }
        }
    }

    void read_av2(std::size_t from, std::size_t to) {
        const double fps = film_.fps;
        std::vector<std::uint8_t> luma;
        for (std::size_t i = from; i < to && !cancel_.cancelled(); ++i) {
            const auto unit = frames_parts::av2_keyframe_at_or_before(film_.path, std::llround(times_[i] * fps));
            if (!unit) {
                continue;
            }
            KeyframePicture picture;
            picture.at = static_cast<double>(unit->number) / fps;
            std::string why;
            const KeyframeLuma decoded = av2_keyframe_luma(
                film_, picture.at, [this] { return cancel_.cancelled(); },
                [&](int width, int height, std::string_view) {
                    picture.width = width;
                    picture.height = height;
                    luma.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
                    return luma.data();
                },
                why);
            if (decoded == KeyframeLuma::refused) {
                throw std::runtime_error(platform::path_text(film_.path.filename()) + ": " + why);
            }
            if (decoded == KeyframeLuma::picture) {
                picture.luma = luma.data();
                picture.pitch = picture.width;
                add(picture);
            }
        }
    }

    // Fallback: decode and downscale one keyframe via FFmpeg, reading PTS from showinfo.
    void read_by_ffmpeg(double time) {
        if (cancel_.cancelled()) {
            return;
        }
        const std::string filters = "showinfo," + (crop_ ? crop_->as_filter() + "," : std::string()) +
                                    own_luma_filter(film_) + "scale=" + std::to_string(keyframe_print_width) + ":" +
                                    std::to_string(keyframe_print_height) + ":flags=area,format=gray";
        std::vector<std::string> command = crop_parts::one_keyframe_command(ffmpeg_, input_path(film_.path),
                                                                            film_.input_options(), time, filters);
        command.insert(command.end(), {"-fps_mode", "passthrough", "-f", "rawvideo", "-"});
        platform::ChildProcess process = platform::ChildProcess::start(command);
        const CancelToken::Attached attached = cancel_.attach(process);
        Print print(static_cast<std::size_t>(keyframe_print_width) * keyframe_print_height);
        const bool whole = process.read_full(print.data(), print.size()) == print.size();
        process.wait();
        const std::string said = process.standard_error();
        constexpr std::string_view label = "pts_time:";
        const std::size_t at = said.find(label);
        if (whole && at != std::string::npos) {  // after `time`, where FFmpeg sets its zero
            keep(time + std::strtod(said.c_str() + at + label.size(), nullptr), std::move(print));
        }
    }

    void add(const KeyframePicture& picture) {
        if (picture.width == film_.width && picture.height == film_.height) {  // (a size change: another picture)
            keep(picture.at, print_of(picture, crop_, !film_.full_range()));
        }
    }

    void keep(double at, Print print) {
        const std::lock_guard lock(mutex_);
        got_.insert_or_assign(std::llround(at * 1e6), std::move(print));
        if (progress_) {
            progress_(std::min(1.0, static_cast<double>(got_.size()) / static_cast<double>(times_.size())));
        }
    }

    const std::string& ffmpeg_;
    const VideoInfo& film_;
    const std::optional<CropBox>& crop_;
    const std::vector<double>& times_;
    const CancelToken& cancel_;
    const std::function<void(double)>& progress_;
    std::atomic<bool> no_index_ = false;
    std::mutex mutex_;
    std::map<long long, Print> got_;
};

}  // namespace

KeyframePrints film_keyframes(const std::string& ffmpeg, const VideoInfo& film, const std::optional<CropBox>& crop,
                              const std::vector<double>& times, const CancelToken& cancel,
                              const std::function<void(double)>& progress) {
    const auto milliseconds = [](double time) { return std::llround(time * 1000); };
    const std::string key = platform::file_key(film.path) + "|" + (crop ? crop->as_filter() : std::string());
    std::vector<double> missing;
    {
        const std::lock_guard lock(kept_mutex);
        KeptFilm& kept = kept_film();
        if (kept.key != key) {
            kept = KeptFilm{key, {}, {}};
        }
        std::ranges::copy_if(times, std::back_inserter(missing),
                             [&](double time) { return !kept.asked.contains(milliseconds(time)); });
    }
    std::map<long long, Print> got;
    KeyframePrints prints;
    if (!missing.empty()) {
        Reading reading(ffmpeg, film, crop, missing, cancel, progress);
        got = reading.run();
        prints.no_index = reading.no_index();
    }
    const std::lock_guard lock(kept_mutex);
    KeptFilm& kept = kept_film();
    if (kept.key == key) {  // (not another film's check meanwhile)
        if (!prints.no_index) {  // (else asked for again by the next clip, which is told so too)
            for (const double time : missing) {
                kept.asked.insert(milliseconds(time));
            }
        }
        kept.keyframes.merge(got);
        got = kept.keyframes;
    }
    for (const auto& [at, print] : got) {
        prints.at.push_back(static_cast<double>(at) / 1e6);
        prints.luma.insert(prints.luma.end(), print.begin(), print.end());
    }
    return prints;
}

}  // namespace vml::alignment_parts

// The pictures of a video its black bars are found from (crop_detect.h): its ten
// previews taken and judged, how far that has got, and the pictures a test
// video's place is found by.

#include "crop_detect_parts.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <list>
#include <mutex>
#include <optional>
#include <semaphore>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "crop_keyframes.h"
#include "crop_previews.h"
#include "vml/app_decoders.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/colour.h"
#include "vml/crop_detect.h"
#include "vml/geometry.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/seek_timing.h"
#include "vml/size_changes.h"

namespace vml {

using namespace crop_parts;

namespace {

// How many videos may be detected at once in the whole app: a video's
// previews on the GPU's decoder run in turn (its keyframe previews, in
// software, several at once: keyframe_preview_jobs), so this limits two jobs
// detecting both their videos to two GPU decoders (2.5 GB of GPU memory for
// 4K).
std::counting_semaphore<2> decoder_slots(2);

// The detections under way in this process, for detection_progress: one
// entry each (a file whose size changes keeps no answer, so two tasks may
// detect it at once).
class Underway {
public:
    // One detection's entry, kept while this lives.
    class Entry {
    public:
        Entry(Underway& underway, const std::filesystem::path& path, int total) : underway_(underway) {
            const std::lock_guard lock(underway_.mutex_);
            at_ = underway_.entries_.insert(underway_.entries_.end(),
                                            {platform::path_text(path), {0, total, std::chrono::steady_clock::now()}});
        }
        ~Entry() {
            const std::lock_guard lock(underway_.mutex_);
            underway_.entries_.erase(at_);
        }
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;

        // One more preview decoded, or failed.
        void advance() {
            const std::lock_guard lock(underway_.mutex_);
            at_->second.done = std::min(at_->second.done + 1, at_->second.total);
        }

    private:
        Underway& underway_;
        std::list<std::pair<std::string, DetectionProgress>>::iterator at_;
    };

    std::optional<DetectionProgress> furthest(const std::filesystem::path& path) {
        const std::string text = platform::path_text(path);
        const std::lock_guard lock(mutex_);
        std::optional<DetectionProgress> found;
        for (const auto& [entry_path, progress] : entries_) {
            if (entry_path == text && (!found || progress.done > found->done)) {
                found = progress;
            }
        }
        return found;
    }

private:
    std::mutex mutex_;
    std::list<std::pair<std::string, DetectionProgress>> entries_;
};

Underway& underway() {
    static Underway kept;
    return kept;
}

// The previews' times: HandBrake's ten, at i / 11 of the video for i = 0 to
// 9, as its scan takes a stream's (the first at its start, which a dark
// opening leaves out as too dark to say anything). None for a video of
// unknown duration (a file still being written): its first pictures stand
// for them (unknown_duration_pictures).
std::vector<double> preview_times(double duration) {
    std::vector<double> times;
    if (duration > 0) {
        for (int i = 0; i < preview_count; ++i) {
            times.push_back(duration * i / (preview_count + 1));
        }
    }
    return times;
}

// A detection decoder slot (decoder_slots), held while this lives. Waiting
// for one ends with a Cancel (Cancelled), and one that comes as the run is
// cancelled is not kept.
class DecoderSlot {
public:
    explicit DecoderSlot(const CancelToken& cancel) {
        while (!decoder_slots.try_acquire_for(100ms)) {
            cancel.throw_if_cancelled();
        }
        if (cancel.cancelled()) {
            decoder_slots.release();
            cancel.throw_if_cancelled();
        }
    }
    ~DecoderSlot() { decoder_slots.release(); }
    DecoderSlot(const DecoderSlot&) = delete;
    DecoderSlot& operator=(const DecoderSlot&) = delete;
};

// How a video's keyframe previews went (take_keyframe).
struct KeyframeSampling {
    std::set<std::size_t> judged;  // the digests of the keyframes taken so far
    std::size_t last = 0;          // the last one's, an earlier preview's or not
    bool keyframes = true;         // false once a keyframe preview failed or found no picture
};

// The keyframe at or before `start` of a video (decoded ahead by `prefetch`
// as its preview `index`); nothing where the
// preview takes the frames at `start` themselves instead: where that keyframe
// is an earlier preview's too (a video with few keyframes, or a file that
// marks only its first: its previews stay ten pictures), and for the rest of
// the video's previews once a keyframe preview failed or found no picture (a
// seek that lands off a keyframe; a stream with none after its first, as
// x264's intra refresh, would be read to its end each time).
std::optional<Pictures> take_keyframe(const VideoInfo& info, double start, std::size_t index,
                                      KeyframePrefetch& prefetch, KeyframeSampling& sampling) {
    if (!sampling.keyframes) {
        return std::nullopt;
    }
    const std::string about = "Black bars in " + platform::path_text(info.path.filename()) + ": ";
    const std::string at = format_fixed(start, 3) + " s";
    try {
        Pictures keyframe = prefetch.take(index);
        if (keyframe.digests.empty()) {
            sampling.keyframes = false;
            logger.info(about + "no keyframe from " + at + "; each preview's own frame from here");
        } else {
            sampling.last = keyframe.digests.front();
            if (sampling.judged.insert(sampling.last).second) {
                return keyframe;
            }
            logger.info(about + "the keyframe before " + at +
                        " is an earlier preview's; this preview's own frame instead");
        }
    } catch (const CropDetectError& error) {
        sampling.keyframes = false;
        logger.info(about + error.what() + " for the keyframe before " + at + "; each preview's own frame from here");
    }
    if (!sampling.keyframes) {
        prefetch.stop_after(index);
    }
    return std::nullopt;
}

// A video of unknown duration's first pictures (unknown_duration_pictures)
// as the previews they stand for: each two, in order.
std::vector<Pictures> as_previews(const Pictures& first) {
    std::vector<Pictures> previews;
    for (std::size_t at = 0; at < first.edges.size(); at += 2) {
        Pictures preview{first.width, first.height, {}, {}, {}};
        preview.edges.assign(first.edges.begin() + static_cast<std::ptrdiff_t>(at),
                             first.edges.begin() + static_cast<std::ptrdiff_t>(std::min(at + 2, first.edges.size())));
        previews.push_back(std::move(preview));
    }
    return previews;
}

// The picture HandBrake judges of a preview: its second (a stream's first
// may be a dummy picture), or its first where it gave one alone; nothing for
// a preview that decoded none.
std::optional<std::optional<JudgedPicture>> judged(const Pictures& preview) {
    if (preview.edges.empty()) {
        return std::nullopt;
    }
    return preview.edges.size() >= 2 ? preview.edges[1] : preview.edges[0];
}

// Whether only the app reads the video (AV2: splot and its own reader), so
// that no preview of it can be decoded by FFmpeg's libraries.
bool reads_only_through_the_app(const VideoInfo& info) {
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    return codec != nullptr && !codec->ffmpeg_decodes;
}

// The previews of the frames at `times` themselves, of a video whose codec
// the app decodes (samples_through_the_app): its decoder's pictures, all fed
// at once, else one by one.
std::vector<Pictures> app_decoder_previews(const std::string& ffmpeg, const VideoInfo& info,
                                           const std::vector<double>& times, const CancelToken& cancel,
                                           std::optional<std::string>& hwaccel, const BeforeSampling& before,
                                           Underway::Entry& progress, std::vector<std::string>& failures) {
    if (std::optional<std::vector<Pictures>> fed = fed_previews_at(ffmpeg, info, times, 2, cancel, Keep::edges)) {
        for (std::size_t preview = 0; preview < fed->size(); ++preview) {
            progress.advance();
        }
        return std::move(*fed);
    }
    std::vector<Pictures> previews;
    for (const double time : times) {
        try {
            previews.push_back(exact_preview(ffmpeg, info, time, 2, cancel, hwaccel, before));
        } catch (const CropDetectError& error) {
            failures.emplace_back(error.what());
        }
        progress.advance();
    }
    return previews;
}

// The previews at `times` of a video: the keyframe before each, several
// decoded at once (take_keyframe), whatever its codec;
// else the frames at the time themselves, those of a codec the app decodes
// fed to its decoder together after the keyframes (app_decoder_previews: one
// reading, not one each). `gpu_pictures` as detect_uncached's.
std::vector<Pictures> keyframe_previews(const std::string& ffmpeg, const VideoInfo& info,
                                        const std::vector<double>& times, const CancelToken& cancel,
                                        std::optional<std::string>& hwaccel, const BeforeSampling& before,
                                        Underway::Entry& progress, std::vector<std::string>& failures,
                                        bool& gpu_pictures) {
    const bool app_decodes = samples_through_the_app(info);
    gpu_pictures = false;
    std::vector<Pictures> previews;
    std::vector<double> for_the_app;  // the times whose own frames the app's decoder gives
    KeyframeSampling sampling;
    // Own frames decoded beside the other previews (queue_own_frames), each
    // at its number: their time, and places in previews (held by an empty
    // one) and failures
    struct Queued {
        double time;
        std::size_t preview;
        std::size_t failure;
    };
    std::vector<Queued> queued;
    std::size_t taken = 0;  // those before have their pictures
    // Those of the last keyframe, not queued yet: queued together, or each
    // alone where a seek lands on any packet
    std::vector<KeyframePrefetch::Wanted> group;
    std::size_t group_keyframe = 0;
    const auto queue_group = [&](KeyframePrefetch& prefetch) {
        if (!group.empty()) {
            prefetch.queue_own_frames(std::exchange(group, {}));
        }
    };
    // Their pictures put in their places, in order: those no worker decoded
    // (the GPU's decoder asked for) decoded here, as run_preview decodes them
    const auto take_queued = [&](KeyframePrefetch& prefetch) {
        queue_group(prefetch);
        std::vector<std::size_t> failed;  // the places of those that failed, in order
        for (; taken < queued.size(); ++taken) {
            const Queued& own = queued[taken];
            try {
                std::optional<Pictures> pictures = prefetch.own_frames(taken);
                if (!pictures) {
                    const bool on_gpu = hwaccel.has_value();
                    pictures = run_preview(ffmpeg, info, own.time, 2, cancel, hwaccel, before);
                    gpu_pictures = gpu_pictures || (on_gpu && hwaccel.has_value());  // none if it fell back
                }
                previews[own.preview] = std::move(*pictures);
            } catch (const CropDetectError& error) {
                const std::size_t place = own.failure + failed.size();  // after the earlier ones inserted
                failures.insert(failures.begin() + static_cast<std::ptrdiff_t>(place), error.what());
                failed.push_back(own.preview);
            }
            progress.advance();
        }
        for (auto place = failed.rbegin(); place != failed.rend(); ++place) {
            previews.erase(previews.begin() + static_cast<std::ptrdiff_t>(*place));
        }
    };
    try {
        KeyframePrefetch prefetch(ffmpeg, info, times, cancel, before);  // ended before a pass from the start
        for (std::size_t at = 0; at < times.size(); ++at) {
            try {
                if (std::optional<Pictures> keyframe = take_keyframe(info, times[at], at, prefetch, sampling)) {
                    previews.push_back(std::move(*keyframe));
                } else if (app_decodes) {
                    for_the_app.push_back(times[at]);
                    continue;  // counted when fed
                } else if (sampling.keyframes) {
                    // Its keyframe is an earlier preview's: its own frames decoded beside the next previews (by
                    // ffmpeg.exe in software where no GPU decoder is asked for, else here, with it)
                    std::vector<std::string> software;
                    if (!hwaccel) {
                        software = preview_command(ffmpeg, platform::path_text(info.path), info.input_options(),
                                                   times[at], 2, std::nullopt, before);
                    }
                    if (sampling.last != group_keyframe || seeks_to_any_packet(info)) {
                        queue_group(prefetch);
                        group_keyframe = sampling.last;
                    }
                    group.push_back({times[at], std::move(software)});
                    queued.push_back({times[at], previews.size(), failures.size()});
                    previews.emplace_back();
                    continue;  // counted when taken
                } else {
                    take_queued(prefetch);  // first: the check below counts them
                    const bool on_gpu = hwaccel.has_value();
                    previews.push_back(run_preview(ffmpeg, info, times[at], 2, cancel, hwaccel, before));
                    gpu_pictures = gpu_pictures || (on_gpu && hwaccel.has_value());  // none if it fell back
                }
            } catch (const CropDetectError& error) {
                failures.emplace_back(error.what());
            }
            progress.advance();
            // A frame of its own that found no picture, too few found before
            // it: the video cannot be seeked to a picture (each such preview
            // reads it to its end), so it is sampled from its start instead
            // (sample_from_the_start_if_too_few)
            if (!sampling.keyframes && !previews.empty() && previews.back().edges.empty() &&
                decoded_previews(previews) < fewest_judged) {
                break;
            }
        }
        take_queued(prefetch);
    } catch (const CropDetectError& error) {
        failures.emplace_back(error.what());
    }
    if (!for_the_app.empty()) {  // after the keyframes: the order is not judged (handbrake_box)
        append(previews, app_decoder_previews(ffmpeg, info, for_the_app, cancel, hwaccel, before, progress, failures));
    }
    // A video FFmpeg cannot seek to a picture in (an MPEG-TS whose only
    // keyframe is its first), where FFmpeg decodes its codec
    const bool on_gpu = hwaccel.has_value();
    if (!app_decodes &&
        sample_from_the_start_if_too_few(ffmpeg, info, times, cancel, hwaccel, before, previews, failures)) {
        gpu_pictures = on_gpu && hwaccel.has_value();  // none if it fell back
    }
    return previews;
}

}  // namespace

namespace crop_parts {

// detect_crop's work, without the kept answers: HandBrake's previews
// (black_bars_rule.h), each a decoder's run of its own, one after another.
// `gpu_pictures` says whether any of the pictures judged came from the GPU's
// decoder.
CropBox detect_uncached(BarFindings& findings, bool& gpu_pictures, const std::string& ffmpeg,
                        const VideoInfo& info, double sampled_duration, const CancelToken& cancel,
                        const std::optional<std::string>& gpu_decoder, const std::string& scale_algorithm) {
    const std::string path = platform::path_text(info.path);
    const BeforeSampling before{hw_native_format(info.pix_fmt), size_change_scale(info, scale_algorithm),
                                is_rgb_format(info.pix_fmt), luma_in_its_own_depth(info.pix_fmt)};
    const std::vector<double> times = preview_times(sampled_duration);
    std::optional<std::string> hwaccel = seek_safe_decoder(gpu_decoder, info);  // dropped for the rest once it fails
    gpu_pictures = hwaccel.has_value();
    cancel.throw_if_cancelled();
    // One decoder slot for all of the video's previews: they run in turn
    const DecoderSlot slot(cancel);
    // Its progress from here (detection_progress); a video of unknown
    // duration has one pass for its previews
    Underway::Entry progress(underway(), info.path, times.empty() ? 1 : static_cast<int>(times.size()));
    std::vector<Pictures> previews;
    std::vector<std::string> failures;
    // A raw YUV file's pictures are all one size, so FFmpeg's -ss finds a
    // preview's first frame in it exactly, as in a container. (A raw stream
    // only the app reads, AV2's, is not sampled by FFmpeg: it is the app's
    // to seek in, as any file of its codec.)
    if (info.timed_raw && info.format_name != "rawvideo" && !reads_only_through_the_app(info)) {
        std::tie(previews, failures) = sample_raw_stream(ffmpeg, info, times, cancel, hwaccel, before);
    } else if (times.empty()) {
        try {
            previews = as_previews(exact_preview(ffmpeg, info, 0, unknown_duration_pictures, cancel, hwaccel, before));
        } catch (const CropDetectError& error) {
            failures.emplace_back(error.what());
        }
    } else {
        previews = keyframe_previews(ffmpeg, info, times, cancel, hwaccel, before, progress, failures, gpu_pictures);
    }
    cancel.throw_if_cancelled();  // a partial sampling is not an answer
    // Every preview's picture judged, at one size
    int width = 0;
    int height = 0;
    std::size_t decoded = 0;
    std::vector<BarEdges> counted;
    std::vector<BarEdges> passed_over;  // each counted picture's
    for (const Pictures& sampled : previews) {
        const std::optional<std::optional<JudgedPicture>> picture = judged(sampled);
        if (!picture) {
            continue;
        }
        if (decoded > 0 && (sampled.width != width || sampled.height != height)) {
            throw VideoSizeChanged(info.path);  // previews of two sizes: one box cannot cut both
        }
        width = sampled.width;
        height = sampled.height;
        ++decoded;
        if (*picture) {
            counted.push_back((*picture)->bars);
            passed_over.push_back((*picture)->passed_over);
        }
    }
    if (decoded == 0 && failures.empty()) {
        throw CropDetectError("Could not auto-detect black bars in " + path +
                              ": FFmpeg found no pictures in the parts of it that were sampled. The file may be "
                              "damaged or cut short.");
    }
    if (decoded == 0) {
        throw CropDetectError("Could not auto-detect black bars in " + path + ": " + failures.back() +
                              ". Choose 'None (use full frame)' for this video to continue without cropping.");
    }
    logger.info("Black bars in " + platform::path_text(info.path.filename()) + ": " + std::to_string(counted.size()) +
                " of " + std::to_string(decoded) + " previews judged" +
                (counted.size() < std::min(fewest_judged, decoded) ? " (too few: the whole frame)" : ""));
    return handbrake_box(counted, decoded, width, height, &findings, &passed_over);
}

// Pictures of a video for place_by_content, one at each of `times`: the
// second of a two-picture preview (a stream's first may be a dummy), decoded
// as its black bars are (detect_uncached). Nothing where one cannot be had.
std::vector<LumaPicture> content_pictures(const std::string& ffmpeg, const VideoInfo& info,
                                          const std::vector<double>& times, const CancelToken& cancel,
                                          const std::optional<std::string>& gpu_decoder,
                                          const std::string& scale_algorithm) {
    const BeforeSampling before{hw_native_format(info.pix_fmt), size_change_scale(info, scale_algorithm),
                                is_rgb_format(info.pix_fmt), luma_in_its_own_depth(info.pix_fmt)};
    std::optional<std::string> hwaccel = seek_safe_decoder(gpu_decoder, info);
    const DecoderSlot slot(cancel);
    // The app's decoder feeds them all at once where it can
    std::optional<std::vector<Pictures>> fed;
    if (samples_through_the_app(info) && !times.empty()) {
        fed = fed_previews_at(ffmpeg, info, times, 2, cancel, Keep::luma);
    }
    std::vector<LumaPicture> pictures;
    for (std::size_t at = 0; at < times.size(); ++at) {
        Pictures preview = fed ? std::move((*fed)[at])
                               : exact_preview(ffmpeg, info, times[at], 2, cancel, hwaccel, before, Keep::luma);
        if (preview.lumas.empty()) {
            return {};
        }
        pictures.push_back(std::move(preview.lumas.back()));
    }
    return pictures;
}

}  // namespace crop_parts

bool samples_through_the_app(const VideoInfo& info) { return windows_from_the_app(info); }

std::optional<DetectionProgress> detection_progress(const std::filesystem::path& path) {
    return underway().furthest(path);
}

}  // namespace vml

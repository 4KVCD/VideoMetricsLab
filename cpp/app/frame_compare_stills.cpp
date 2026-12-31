// Video Compare background still extraction, auto-crop detection,
// and missing-file watching.
#include "frame_compare_panel.h"
#include "frame_compare_parts.h"

#include <QImage>
#include <QLabel>
#include <QStackedWidget>

#include <algorithm>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "video_compare_view.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/black_bars.h"
#include "vml/number_format.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

namespace {

// Crop mode for a pair: source_only when the test video preserves its full
// frame (test_full_frame), otherwise automatic.
CropMode crop_mode(bool test_full_frame) { return test_full_frame ? CropMode::source_only : CropMode::automatic; }

// Resolves the compared crop boxes from each file's detected black bars.
// Pass ffmpeg (on a worker thread) when black_bars::crops_need_pictures() is true; omit it
// to compute from geometry alone.
DetectedCrops compared_crops(const VideoInfo& source, const VideoInfo& distorted, const DetectedCrops& files,
                             bool test_full_frame, const std::string* ffmpeg = nullptr,
                             const CancelToken* cancel = nullptr) {
    const auto [source_crop, distorted_crop] =
        black_bars::crops_of_files(crop_mode(test_full_frame), source, distorted, files.source, files.distorted, ffmpeg, cancel);
    return {source_crop, distorted_crop};
}

// Detects black bars for a single file, or returns nullopt if none/unreadable.
std::optional<CropBox> detect_bars(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel) {
    try {
        return black_bars::detect(ffmpeg, info, cancel, std::nullopt, "");  // No scaler needed: never scaled_to here.
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception&) {
        // Keep the preview usable when a file has no steady bars or cannot be sampled.
        return std::nullopt;
    }
}

}  // namespace

void FrameComparePanel::extract_frames(const FrameExtractJob& job, FrameComparePanel* panel,
                                       const BackgroundTasks::Post& post, const CancelToken& cancel) {
    for (const FrameSide side : job.sides) {
        if (cancel.cancelled()) {
            return;
        }
        std::string png;
        try {
            png = extract_frame_png(job.ffmpeg, job.comparison, side, job.frame, cancel, job.colors);
        } catch (const Cancelled&) {
            return;
        } catch (const std::exception& error) {
            if (!cancel.cancelled()) {
                post([panel, generation = job.generation, side, error = QString::fromUtf8(error.what())] {
                    panel->on_frame_failed(generation, static_cast<int>(side), error);
                });
            }
            continue;
        }
        if (!cancel.cancelled()) {
            // Decode PNG on the worker thread so a 4K frame does not stall the UI thread (~64-104 ms).
            // Produces a null QImage if the bytes are unreadable.
            QImage image =
                QImage::fromData(reinterpret_cast<const uchar*>(png.data()), static_cast<int>(png.size()), "PNG");
            post([panel, generation = job.generation, side, image = std::move(image)] {
                panel->on_frame_ready(generation, static_cast<int>(side), image);
            });
        }
    }
}

void FrameComparePanel::detect_crops(const PairKey& key, const CropDetectJob& job, FrameComparePanel* panel,
                                     const BackgroundTasks::Post& post, const CancelToken& cancel) {
    try {
        const bool same_file = job.distorted.path == job.source.path;
        DetectedCrops crops;
        if (!job.known_source && !job.known_distorted && !same_file) {
            // Detect both files concurrently to cut wait time roughly in half.
            std::future<std::optional<CropBox>> distorted =
                std::async(std::launch::async, [&] { return detect_bars(job.ffmpeg, job.distorted, cancel); });
            crops.source = detect_bars(job.ffmpeg, job.source, cancel);
            crops.distorted = distorted.get();
        } else {
            crops.source = job.known_source ? *job.known_source : detect_bars(job.ffmpeg, job.source, cancel);
            crops.distorted = same_file             ? crops.source
                              : job.known_distorted ? *job.known_distorted
                                                    : detect_bars(job.ffmpeg, job.distorted, cancel);
        }
        DetectedCrops compared =
            compared_crops(job.source, job.distorted, crops, job.test_full_frame, &job.ffmpeg, &cancel);
        if (!cancel.cancelled()) {
            post([panel, key, source = job.source, distorted = job.distorted, crops, compared = std::move(compared)] {
                panel->on_auto_crop_ready(key, source, distorted, crops, compared);
            });
        }
    } catch (const Cancelled&) {
    }
}


std::optional<StillKey> FrameComparePanel::still_key(FrameSide side) const {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return std::nullopt;
    }
    const FrameComparison& comparison = entry->comparison;
    const PreviewColorSettings colors = color_settings();
    const VideoInfo& info = frame_video_info(comparison, side);
    // Key by the video's own aligned frame index so changing lead-in offsets invalidates the cache.
    return StillKey{entry->identity,
                    std::max(0LL, video_frame(comparison, side, frame_)),
                    static_cast<int>(side),
                    platform::path_text(info.path),
                    python_repr(info.start_offset) + " " + python_repr(comparison.fps) +
                        (seeks_to_any_packet(info) ? " any packet" : ""),
                    colors.cache_token(),
                    frame_filter(comparison, side, colors),
                    still_grain(info)};
}

const QImage* FrameComparePanel::current_image() const {
    const std::optional<StillKey> key = still_key(shown_side());
    return key ? stills_.find(*key) : nullptr;
}

void FrameComparePanel::reload_current_pair() {
    if (is_video_mode()) load_current_video();
    else show_still();
}

void FrameComparePanel::show_or_request() {
    // Displays the current frame (or requests extraction if uncached); delegates playable pairs to video_view.
    if (is_video_mode()) {
        if (video_view != nullptr) {
            video_view->set_color_settings(color_settings());
            video_view->show_source(showing_source_);
        }
    } else {
        show_still();
    }
}

void FrameComparePanel::show_still() {
    if (video_view != nullptr) {
        video_view->set_playing(false);
    }
    content_stack_->setCurrentWidget(viewer);
    watch_missing_files();
    const FrameComparisonEntry* entry = current_entry();
    if (entry != nullptr) {
        if (const std::optional<std::string> problem =
                untimed_pair_problem(entry->comparison.source_info, entry->comparison.distorted_info)) {
            // Do not extract frames using a guessed frame rate; show the same error runs report.
            viewer->set_message(tr_message(qt_text(*problem)));
            return;
        }
    }
    ensure_auto_crop(entry);
    const std::optional<StillKey> key = still_key(shown_side());
    if (key) {
        if (show_kept_frame(*key)) {
            return;
        }
        if (stills_.error(*key) == nullptr) {
            // Omit the key guide on transient loading messages so it does not flash between frames.
            viewer->set_message(shown_side() == FrameSide::source
                                    ? app::tr("Loading source frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}})
                                    : app::tr("Loading test frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}}),
                                false);
        }
    }
    seek_timer_->start();
}

bool FrameComparePanel::show_kept_frame(const StillKey& key) {
    // Displays the cached frame (promoting it to MRU) or cached error for key; returns true if an image was shown.
    if (const QImage* image = stills_.use(key)) {
        viewer->set_image(*image);
        return true;
    }
    if (const QString* error = stills_.error(key)) {
        viewer->set_message(app::tr("Could not load frame:\n{error}", {{"error", tr_message(*error)}}));
    }
    return false;
}

void FrameComparePanel::request_current_frames() {
    // Extracts uncached sides for the current frame, prioritizing the visible side.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || !on_screen_ || is_video_mode()) {
        return;
    }
    if (untimed_pair_problem(entry->comparison.source_info, entry->comparison.distorted_info)) {
        show_or_request();  // Display the error message; nothing to extract.
        return;
    }
    refresh_display_hdr();
    std::vector<FrameSide> sides;
    const FrameSide preferred = shown_side();
    for (const FrameSide side :
         {preferred, preferred == FrameSide::source ? FrameSide::distorted : FrameSide::source}) {
        const std::optional<StillKey> key = still_key(side);
        if (stills_.find(*key) == nullptr && stills_.error(*key) == nullptr) {
            sides.push_back(side);
        }
    }
    if (sides.empty() || sides.front() != preferred) {
        // Show the cached image or error directly. Re-entering show_or_request
        // would rearm the seek timer indefinitely for a cached failure.
        show_kept_frame(*still_key(preferred));
        if (sides.empty()) return;
    }
    cancel_frame_extracts();
    // `this` is only dereferenced in callbacks posted to the UI thread via tasks_,
    // which drops callbacks if the panel is destroyed.
    const auto rejected = [this, generation = generation_, sides](const std::string& reason) {
        const auto error = QString::fromStdString(reason);
        for (const auto side : sides) on_frame_failed(generation, static_cast<int>(side), error);
    };
    frame_extract_ = tasks_.run_or_report(
        pool_, TaskPool::When::now,
        [this, job = FrameExtractJob{generation_, host_.ffmpeg(), entry->comparison, frame_, std::move(sides),
                                     color_settings()}](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            extract_frames(job, this, post, cancel);
        },
        {}, rejected);
}

// ------------------------------------------------------------------ Black-bar detection

void FrameComparePanel::apply_auto_crop(FrameComparisonEntry& entry) const {
    if (!entry.comparison.auto_crop_pending) return;
    if (const DetectedCrops* crops = black_bars_.compared(pair_key(entry))) {
        entry.comparison.source_crop = crops->source;
        entry.comparison.distorted_crop = crops->distorted;
        entry.comparison.auto_crop_pending = false;
    }
}

void FrameComparePanel::ensure_auto_crop(const FrameComparisonEntry* entry) {
    // Starts black-bar detection for the shown pair unless already cached or
    // in flight. Cancels detections for other pairs so rapid stepping does not
    // saturate the task pool with stale work.
    if (entry == nullptr) {
        black_bars_.cancel_detections();
        return;
    }
    const PairKey key = pair_key(*entry);
    black_bars_.cancel_detections(key);
    if (!entry->comparison.auto_crop_pending) {
        return;
    }
    if (black_bars_.compared(key) != nullptr) {
        // Normally applied in set_runs(), but the entry may have been replaced while a result arrived.
        for (FrameComparisonEntry& current : entries_) {
            if (current.identity == entry->identity) {
                apply_auto_crop(current);
                break;
            }
        }
        return;
    }
    if (black_bars_.detecting(key)) {
        return;
    }
    const VideoInfo& source = entry->comparison.source_info;
    const VideoInfo& distorted = entry->comparison.distorted_info;
    if (!found_(source.path) || !found_(distorted.path)) {
        return;
    }
    const KnownBlackBars::OfFile source_crop = black_bars_.of_file(key.source_file);
    const KnownBlackBars::OfFile distorted_crop = black_bars_.of_file(key.distorted_file);
    // Both per-file crops are cached: resolve compared crops synchronously unless
    // picture decoding is required (in which case run on the worker pool).
    if (source_crop && distorted_crop &&
        !black_bars::crops_need_pictures(crop_mode(key.test_full_frame), source, distorted, *source_crop, *distorted_crop)) {
        black_bars_.set_compared(
            key, compared_crops(source, distorted, {*source_crop, *distorted_crop}, key.test_full_frame));
        for (FrameComparisonEntry& current : entries_) {
            apply_auto_crop(current);
        }
        update_labels();
        return;
    }
    const std::uint64_t number = black_bars_.new_detection();
    CancelToken cancel = tasks_.run_or_report(
        pool_, TaskPool::When::later,
        [this, key,
         job = CropDetectJob{host_.ffmpeg(), source, distorted, source_crop, distorted_crop, key.test_full_frame}](
            const BackgroundTasks::Post& post, const CancelToken& cancel) {
            detect_crops(key, job, this, post, cancel);
        },
        [this, key, number] {
            black_bars_.ended(key, number);
            const auto* current = current_entry();
            if (current && current->comparison.auto_crop_pending && pair_key(*current) == key) update_labels();
        });
    black_bars_.started(key, number, std::move(cancel));
    update_labels();
}

PairKey FrameComparePanel::pair_key(const FrameComparisonEntry& entry) const {
    return {entry.identity, file_checks_.facts(entry.comparison.source_info.path).identity,
            file_checks_.facts(entry.comparison.distorted_info.path).identity, entry.comparison.test_full_frame};
}

void FrameComparePanel::reread_file(const std::filesystem::path& path) {
    // Run FileChecks disk stat on the worker pool so slow network shares do not stall the UI.
    auto facts = std::make_shared<std::optional<FileChecks::Facts>>();
    tasks_.run_or_report(
        pool_, TaskPool::When::now,
        [path, facts](const BackgroundTasks::Post&, const CancelToken& cancel) {
            if (!cancel.cancelled()) {
                *facts = FileChecks::read_from_disk(path);
            }
        },
        [this, path, facts] {
            file_checks_.read_done(path, *facts);
            missing_files_looked_at();
        });
}

bool FrameComparePanel::current_files_known() const {
    // Non-blocking check against cached FileChecks state (resolution tests skip file checks for stills).
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || entry->comparison.resample_target) {
        return true;
    }
    return file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::source)) &&
           file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::watch_missing_files() {
    // Poll while visible so a restored file is detected without requiring a tab switch.
    if (!on_screen_ || current_files_known()) {
        missing_timer_->stop();
        return;
    }
    missing_watched_ = current_entry()->identity;
    if (!missing_timer_->isActive()) {
        missing_timer_->start();
    }
}

void FrameComparePanel::look_for_missing_files() {
    const FrameComparisonEntry* entry = current_entry();
    if (!on_screen_ || entry == nullptr || entry->identity != missing_watched_) {
        missing_timer_->stop();  // Switched pairs; the new pair starts its own watch if needed.
        return;
    }
    if (current_files_known()) {
        missing_files_looked_at();  // Already found by another lookup.
        return;
    }
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::source));
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::missing_files_looked_at() {
    // Reload the pair once both previously missing files are back on disk.
    const FrameComparisonEntry* entry = current_entry();
    if (!missing_timer_->isActive() || !on_screen_ || entry == nullptr || entry->identity != missing_watched_ ||
        !current_files_known()) {
        return;
    }
    missing_timer_->stop();
    app_log::write(app_log::Level::info, "vml.playback", "Video Compare: the pair's missing file is there again");
    reload_current_pair();
}

void FrameComparePanel::on_auto_crop_ready(const PairKey& key, const VideoInfo& source, const VideoInfo& distorted,
                                           const DetectedCrops& files, const std::optional<DetectedCrops>& compared) {
    // Caches per-file and compared crop boxes, and reloads the pair if it is still active.
    black_bars_.set_files(key, files);
    black_bars_.set_compared(key, compared ? *compared
                                           : compared_crops(source, distorted, files, key.test_full_frame));
    std::optional<FrameComparison> previous;
    for (FrameComparisonEntry& entry : entries_) {
        if (pair_key(entry) == key) {
            previous = entry.comparison;
            apply_auto_crop(entry);
            break;
        }
    }
    const FrameComparisonEntry* current = current_entry();
    if (current != nullptr && pair_key(*current) == key) {
        const bool playing = video_view != nullptr && (video_view->is_playing() || video_view->playback_requested());
        ++generation_;
        update_labels();
        if (is_video_mode()) {
            // Skip reloading playback if the detected crops do not change the visible frame,
            // avoiding an unnecessary ~1s decoder restart mid-playback.
            if (previous && previous->auto_crop_pending &&
                VideoCompareView::crops_change_nothing(*previous, current->comparison)) {
                return;  // Current playback already matches the detected crops.
            }
            load_current_video(playing);
        } else {
            show_still();
        }
    }
}

void FrameComparePanel::on_frame_ready(int generation, int side, const QImage& image) {
    // Caches an extracted still frame and displays it if it belongs to the active side.
    if (generation != generation_) {
        return;
    }
    if (image.isNull()) {
        on_frame_failed(generation, side, app::tr("FFmpeg returned an unreadable image."));
        return;
    }
    const std::optional<StillKey> key = still_key(static_cast<FrameSide>(side));
    if (!key) {
        return;
    }
    stills_.keep(*key, image);
    if (static_cast<FrameSide>(side) == shown_side()) {
        viewer->set_image(image);
    }
}

void FrameComparePanel::on_frame_failed(int generation, int side, const QString& error) {
    // Records and displays a frame-extraction error for the active side.
    if (generation != generation_) {
        return;
    }
    if (const std::optional<StillKey> key = still_key(static_cast<FrameSide>(side))) {
        stills_.fail(*key, error);
    }
    if (static_cast<FrameSide>(side) == shown_side()) {
        viewer->set_message(app::tr("Could not load frame:\n{error}", {{"error", tr_message(error)}}));
    }
}

void FrameComparePanel::cancel_frame_extracts() { frame_extract_.cancel(); }

}  // namespace vml::app

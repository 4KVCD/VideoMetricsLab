// Run status formatting, JSON IPC serialization, fallback notes, and black-bar
// detection progress reporting (run_status.h).
#include "vml/run_status.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/isolated.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Shares the "vml.vmaf_runner" logger name with ffmpeg_run.cpp.
const app_log::Logger logger("vml.vmaf_runner");

}  // namespace

ProgressCallback PartsInSequence::next() {
    --left_;
    if (!on_progress_) {
        return nullptr;
    }
    return [this, before = reached_.load(), left = left_](long long done, long long whole) {
        reached_ = before + done;
        on_progress_(before + done, whole > 0 ? before + left * whole : 0);
    };
}

RunStatus low_memory_status(const std::string& reason) {
    return {.text = "Not enough memory for all the metrics at once (" + reason +
                    "); calculating them in two passes\xE2\x80\xA6",
            .restart = Restart::low_memory};
}

RunStatus gpu_retry_alone_status(const std::vector<std::string>& metrics, bool waits) {
    const bool one = metrics.size() == 1;
    return {.text = metric_labels(metrics, " and ") + " failed beside other GPU metrics; calculating " +
                    (one ? "it again on its own" : "them again on their own") +
                    (waits ? " once the others finish" : "") + "\xE2\x80\xA6",
            .kind = StatusKind::gpu_retry_alone,
            .activity = waits ? Activity::waiting : Activity::none,
            .restart = Restart::gpu_error,
            .restarting = metrics};
}

std::optional<FallbackNote> note_of(const RunStatus& status) {
    if (const std::optional<std::string> code = fallback_note_code(status.kind)) {
        return FallbackNote{*code, fallback_note(status.text), status.backup.value_or(BackupUsed{})};
    }
    return std::nullopt;
}

std::optional<std::string> fallback_note_code(StatusKind kind) {
    if (is_gpu_fallback(kind)) {
        return "gpu_fallback";
    }
    if (kind == StatusKind::decoder_fallback) {
        return "decoder_fallback";
    }
    return std::nullopt;
}

std::string fallback_note(const std::string& status_text) {
    constexpr std::string_view ellipsis = "\xE2\x80\xA6";
    return status_text.ends_with(ellipsis) ? status_text.substr(0, status_text.size() - ellipsis.size())
                                           : status_text;
}

std::optional<std::string> opened_decoder(std::string_view backend) {
    if (backend == software_decoder) return std::nullopt;
    if (backend == vvdec_decoder) return std::string(vvdec_decoder);
    return std::string(gpu_decoder(backend).hwaccel);
}

RunStatus vvdec_opening_status() {
    return {"Opening vvdec-vulkan for GPU VVC decoding", StatusKind::vvdec_used};
}

RunStatus decoding_status(const std::string& doing, const HardwareDecoding& decoding, Restart restart,
                          std::string_view ending) {
    const HardwareDecoding now = decoding_now(decoding);
    return {doing + " (GPU decode: " + now.describe() + ")" + std::string(ending), StatusKind::step, Activity::none,
            restart, now};
}

RunStatus decoding_why_status(const HardwareDecoding& plan, const VideoInfo& source, const VideoInfo& distorted) {
    RunStatus status{"", StatusKind::decoding_why};
    status.decoding_why = software_decoding_why(plan, source, distorted, true, std::nullopt);
    return status;
}

void distrust_failed_decoder(const GpuDecodeFailedError& error, const StatusCallback& on_status) {
    if (!error.gpu_decoder()) {
        return;  // container/file read or software decode error: do not blame GPU decoding
    }
    distrust_gpu_decoding(error.what());
    if (on_status) {
        on_status({error.what(), StatusKind::gpu_decoder_failed});
    }
}

void note_ffmpeg_gpu_decoding(const HardwareDecoding& decoding, const StatusCallback& on_status) {
    if (on_status) {
        on_status({.text = "FFmpeg's decoding", .kind = StatusKind::ffmpeg_gpu_decoding, .decoding = decoding});
    }
}

void turn_off_vvdec(const std::string& reason, const StatusCallback& on_status) {
    turn_off_vvdec_vulkan(reason);
    if (on_status) {
        on_status({reason, StatusKind::vvdec_off});
    }
}

void turn_off_vulkan_prores(const std::string& reason, const StatusCallback& on_status) {
    note_vulkan_prores_failed(reason);
    if (on_status) {
        on_status({reason, StatusKind::vulkan_prores_off});
    }
}

void take_child_status(const RunStatus& status, const StatusCallback& on_status, bool& vvdec_used) {
    if (status.kind == StatusKind::gpu_decoder_failed) {
        distrust_gpu_decoding(status.text);
    } else if (status.kind == StatusKind::vvdec_off) {
        turn_off_vvdec_vulkan(status.text);
    } else if (status.kind == StatusKind::vulkan_prores_off) {
        note_vulkan_prores_failed(status.text);
    } else if (status.kind == StatusKind::app_decoding_refused) {
        const std::size_t line = status.text.find('\n');
        if (line != std::string::npos) {
            note_app_decoding_refused(platform::path_from_text(status.text.substr(0, line)),
                                      platform::path_from_text(status.text.substr(line + 1)));
        }
    } else if (status.kind == StatusKind::vvdec_used) {
        vvdec_used = true;
    }
    if (on_status) {
        on_status(status);
    }
}

VmafOptions child_options(VmafOptions options) {
    options.vvc_on_gpu = options.vvc_on_gpu && !vvdec_turned_off();
    return options;
}

RunStatus decoding_again_status(const std::string& reason) {
    return {"Decoding the videos again: " + reason, StatusKind::step, Activity::none, Restart::decoding};
}

RunStatus other_decoder_status(const GpuDecodeFailedError& error, std::string_view instead) {
    return {.text = decoding_failed_status(error, instead),
            .kind = StatusKind::decoder_fallback,
            .restart = Restart::other_decoder,
            .backup = BackupUsed{Backup::other_decoder, {}, std::string(without_full_stop(error.what()))}};
}

RunStatus gpu_decoding_off_status(const std::string& reason, Restart restart) {
    return {.text = "The GPU's video decoding failed (" + std::string(without_full_stop(reason)) +
                "); the videos were decoded on the CPU\xE2\x80\xA6",
            .kind = StatusKind::gpu_decoding_off,
            .restart = restart,
            .backup = BackupUsed{Backup::cpu_decoding, {}, std::string(without_full_stop(reason))}};
}

void send_child_progress(long long done, long long whole) {
    send_isolated_message({{"progress", {done, whole}}});
}

void send_child_status(const RunStatus& status) { send_isolated_message({{"status", status_json(status)}}); }

void take_child_report(const nlohmann::json& message, const ProgressCallback& on_progress,
                       const StatusCallback& on_status, bool& vvdec_used) {
    if (message.contains("progress") && on_progress) {
        const nlohmann::json& counts = message["progress"];
        on_progress(counts.at(0).get<long long>(), counts.at(1).get<long long>());
    } else if (message.contains("status")) {
        take_child_status(status_from_json(message["status"]), on_status, vvdec_used);
    }
}

HardwareDecoding decoding_now(HardwareDecoding decoding) {
    for (std::optional<std::string>* hwaccel : {&decoding.source, &decoding.distorted}) {
        if (*hwaccel == vulkan_prores_hwaccel && vulkan_prores_turned_off()) {
            hwaccel->reset();
        }
    }
    return decoding;
}

nlohmann::json decoding_json(const HardwareDecoding& decoding) {
    const auto hwaccel = [](const std::optional<std::string>& name) {
        return name ? nlohmann::json(*name) : nlohmann::json();
    };
    const HardwareDecoding now = decoding_now(decoding);
    return {{"source", hwaccel(now.source)}, {"distorted", hwaccel(now.distorted)}};
}

HardwareDecoding decoding_from(const nlohmann::json& text) {
    const auto hwaccel = [&text](const char* side) {
        const nlohmann::json& name = text.at(side);
        return name.is_null() ? std::nullopt : std::optional(name.get<std::string>());
    };
    return {hwaccel("source"), hwaccel("distorted")};
}

nlohmann::json status_json(const RunStatus& status) {
    nlohmann::json json{{"text", status.text},
                        {"kind", static_cast<int>(status.kind)},
                        {"activity", static_cast<int>(status.activity)},
                        {"restart", static_cast<int>(status.restart)},
                        {"restarting", status.restarting},
                        {"to_cpu", status.to_cpu}};
    if (status.decoding) {
        json["decoding"] = decoding_json(*status.decoding);
    }
    if (const std::optional<StepProgress>& progress = status.progress) {
        json["progress"] = {{"done", progress->done},
                            {"total", progress->total},
                            {"seconds_left", progress->seconds_left ? nlohmann::json(*progress->seconds_left)
                                                                      : nlohmann::json(nullptr)}};
    }
    if (const std::optional<BackupUsed>& backup = status.backup) {
        json["backup"] = {{"what", static_cast<int>(backup->what)},
                          {"metrics", backup->metrics},
                          {"reason", backup->reason}};
    }
    return json;
}

RunStatus status_from_json(const nlohmann::json& json) {
    RunStatus status{json.at("text").get<std::string>(), static_cast<StatusKind>(json.at("kind").get<int>()),
                     static_cast<Activity>(json.at("activity").get<int>()),
                     static_cast<Restart>(json.at("restart").get<int>())};
    status.restarting = json.at("restarting").get<std::vector<std::string>>();
    status.to_cpu = json.at("to_cpu").get<std::vector<std::string>>();
    if (const auto decoding = json.find("decoding"); decoding != json.end()) {
        status.decoding = decoding_from(*decoding);
    }
    if (const auto progress = json.find("progress"); progress != json.end()) {
        const nlohmann::json& left = progress->at("seconds_left");
        status.progress = StepProgress{progress->at("done").get<long long>(), progress->at("total").get<long long>(),
                                       left.is_null() ? std::nullopt : std::optional(left.get<double>())};
    }
    if (const auto backup = json.find("backup"); backup != json.end()) {
        status.backup = BackupUsed{static_cast<Backup>(backup->at("what").get<int>()),
                                   backup->at("metrics").get<std::vector<std::string>>(),
                                   backup->at("reason").get<std::string>()};
    }
    return status;
}

std::optional<double> step_seconds_left(double elapsed, long long done, long long total) {
    if (done <= 0 || total <= 0) {
        return std::nullopt;
    }
    return elapsed * static_cast<double>(std::max(0LL, total - done)) / static_cast<double>(done);
}

struct DetectionStatus::Ticker {
    StatusCallback on_status;
    std::string step;
    std::vector<std::filesystem::path> videos;
    std::vector<std::optional<DetectionProgress>> seen;   // last progress observed per video
    std::optional<std::pair<long long, long long>> said;  // last emitted (previews_done, whole_seconds_left)
    std::mutex mutex;
    std::condition_variable woken;
    bool stopping = false;
    std::thread thread;

    // Polls per-video detection progress and emits a status update whenever counts or ETA change.
    void tick() {
        long long done = 0;
        long long total = 0;
        std::optional<std::chrono::steady_clock::time_point> began;
        for (std::size_t at = 0; at < videos.size(); ++at) {
            if (const std::optional<DetectionProgress> now = detection_progress(videos[at])) {
                seen[at] = now;
            } else if (seen[at]) {
                seen[at]->done = seen[at]->total;  // detection for this video finished
            }
            if (const std::optional<DetectionProgress>& progress = seen[at]) {
                done += progress->done;
                total += progress->total;
                began = began ? std::min(*began, progress->began) : progress->began;
            }
        }
        std::optional<double> left;
        if (total > 0) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - *began).count();
            left = step_seconds_left(elapsed, done, total);
        }
        const std::pair<long long, long long> shown{done, left ? static_cast<long long>(*left) : -1};
        if (shown != said) {
            said = shown;
            RunStatus status{step, StatusKind::step, Activity::black_bars};
            status.progress = StepProgress{done, total, left};
            on_status(status);
        }
    }

    void run() {
        std::unique_lock lock(mutex);
        while (!woken.wait_for(lock, std::chrono::milliseconds(250), [this] { return stopping; })) {
            lock.unlock();
            try {
                tick();
            } catch (const std::exception& error) {  // catch on worker thread to avoid std::terminate
                logger.warning("Black-bar detection's progress is no longer said: " + std::string(error.what()));
                return;
            }
            lock.lock();
        }
    }
};

std::optional<DetectionStatus> DetectionStatus::for_crop(const StatusCallback& on_status, CropMode mode,
                                                         const VideoInfo& source, const VideoInfo* distorted,
                                                         std::string_view ending) {
    if (!on_status || !detects_black_bars(mode)) {
        return std::nullopt;
    }
    const bool both = distorted && mode != CropMode::source_only;
    std::string step = both ? "Detecting black bars in source and distorted" : "Detecting black bars in source";
    step += ending;
    return std::optional<DetectionStatus>(std::in_place, on_status, std::move(step),
                                          both ? std::vector{source.path, distorted->path} : std::vector{source.path});
}

DetectionStatus::DetectionStatus(const StatusCallback& on_status, std::string step,
                                 std::vector<std::filesystem::path> videos) {
    if (!on_status) {
        return;
    }
    on_status({step});
    ticker_ = std::make_unique<Ticker>();
    ticker_->on_status = on_status;
    ticker_->step = std::move(step);
    ticker_->seen.resize(videos.size());
    ticker_->videos = std::move(videos);
    ticker_->thread = std::thread([ticker = ticker_.get()] {
        app_log::set_thread_name("crop-progress");
        ticker->run();
    });
}

DetectionStatus::~DetectionStatus() {
    if (!ticker_) {
        return;
    }
    {
        const std::lock_guard lock(ticker_->mutex);
        ticker_->stopping = true;
    }
    ticker_->woken.notify_all();
    ticker_->thread.join();  // ensure final progress tick finishes before caller emits next status
    if (!ticker_->said) {
        return;
    }
    try {  // clear the black-bar status line while the scoring pass starts
        ticker_->on_status({"The check for black bars has ended"});
    } catch (const std::exception& error) {  // never throw from destructor
        logger.warning("The end of the check for black bars was not said: " + std::string(error.what()));
    }
}

std::string metrics_on_gpu_text(const std::vector<std::string>& metrics, const std::vector<std::string>& on_gpu) {
    const auto joined = [](const std::vector<std::string>& keys) {
        std::string text;
        for (const std::string& key : keys) {
            text += (text.empty() ? "" : ",") + key;
        }
        return text;
    };
    return joined(metrics) + ";" + joined(on_gpu);
}

std::pair<std::vector<std::string>, std::vector<std::string>> metrics_on_gpu_from(std::string_view text) {
    const auto keys = [](std::string_view list) {
        std::vector<std::string> found;
        while (!list.empty()) {
            const std::size_t comma = list.find(',');
            if (const std::string_view key = list.substr(0, comma); !key.empty()) {
                found.emplace_back(key);
            }
            list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
        }
        return found;
    };
    const std::size_t semicolon = text.find(';');
    return {keys(text.substr(0, semicolon)),
            keys(semicolon == std::string_view::npos ? std::string_view() : text.substr(semicolon + 1))};
}

}  // namespace vml

#include "vml/video_words.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "vml/append.h"
#include "vml/python_text.h"
#include "vml/time_format.h"

namespace vml {

namespace {

using Doing = MetricGroup::Doing;

// Formats percent to 1 decimal, truncated down so 99.96% never displays as "100.0%" while running.
std::string percent_text(double percent) {
    const long long tenths = std::clamp(std::llround(std::floor(percent * 10.0 + 1e-6)), 0LL, 1000LL);
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + "%";
}

// Clamp remaining time to at least 1 s while work is still active.
std::string time_text(double seconds) { return format_hms(std::max(1.0, seconds)); }

std::string remaining(double seconds, const Wording& wording) {
    return wording.text("{time} remaining", {{"time", time_text(seconds)}});
}

std::string speed_text(double fps, const Wording& wording) {
    const double shown = std::max(0.01, fps);
    return shown < 1.0 ? wording.text("{fps:.2f} fps", {{"fps", shown}}) : wording.text("{fps:.1f} fps", {{"fps", shown}});
}

std::string listed(const std::vector<std::string>& names, const Wording& wording) {
    const std::string separator = wording.text(", ", {});
    std::string text;
    for (const std::string& name : names) {
        text += (text.empty() ? "" : separator) + name;
    }
    return text;
}

std::string in_brackets(const std::string& text, const std::string& more, const Wording& wording) {
    return wording.text("{kind} ({step})", {{"kind", text}, {"step", more}});
}

std::string after_colon(const std::string& head, const std::string& text, const Wording& wording) {
    return wording.text("{kind}: {labels}", {{"kind", head}, {"labels", text}});
}

// Formats a restart reason as a standalone sentence (exhaustive switch, no default).
std::string starts_over_sentence(const StartOver& over, const Wording& wording) {
    const auto& say = wording.text;
    switch (over.why) {
    case Restart::none:
        return say("Starting", {});
    case Restart::other_decoder:
        return say("Starting over with another decoder", {});
    case Restart::decoding:
        return say("Starting over after a decoding problem", {});
    case Restart::read_problem:
        return say("Starting over after a problem reading a video", {});
    case Restart::low_memory:
        return say("Low on memory, starting over in two parts", {});
    case Restart::gpu_error:
        return over.on_cpu ? say("Starting over on the CPU after a GPU error", {})
                           : say("Starting over after a GPU error", {});
    case Restart::no_gpu:
        return say("Starting on the CPU instead of the GPU", {});
    case Restart::error:
        return say("Starting over after an error", {});
    }
    return {};
}

// Formats a restart reason for parenthetical display after metric names (separate strings for i18n).
std::string starts_over_after_names(const StartOver& over, const Wording& wording) {
    const auto& say = wording.text;
    switch (over.why) {
    case Restart::none:
        return say("starting", {});
    case Restart::other_decoder:
        return say("starting over with another decoder", {});
    case Restart::decoding:
        return say("starting over after a decoding problem", {});
    case Restart::read_problem:
        return say("starting over after a problem reading a video", {});
    case Restart::low_memory:
        return say("low on memory, starting over in two parts", {});
    case Restart::gpu_error:
        return over.on_cpu ? say("starting over on the CPU after a GPU error", {})
                           : say("starting over after a GPU error", {});
    case Restart::no_gpu:
        return say("starting on the CPU instead of the GPU", {});
    case Restart::error:
        return say("starting over after an error", {});
    }
    return {};
}

// Formats black-bar detection progress; omits its own percent once overall video percent is shown.
std::string black_bar_words(const VideoView& view, const Wording& wording) {
    const auto& say = wording.text;
    if (view.percent || !view.check || view.check->total <= 0) {
        return say("Checking for black bars", {});
    }
    const double percent = 100.0 * static_cast<double>(view.check->done) / static_cast<double>(view.check->total);
    const std::string text = say("Checking for black bars {percent}", {{"percent", percent_text(percent)}});
    if (!view.check->seconds_left || view.check->done >= view.check->total) {
        return text;
    }
    return in_brackets(text, remaining(*view.check->seconds_left, wording), wording);
}

// Formats the headline status beside the overall percent (exhaustive switch, no default).
std::string beside_words(const VideoView& view, const Wording& wording) {
    const auto& say = wording.text;
    switch (view.happens) {
    case Happens::time_left:
        return view.seconds_left ? remaining(*view.seconds_left, wording) : std::string();
    case Happens::waits_first:
        return say("Waiting for its turn", {});
    case Happens::waits_for_gpu:
        return say("Waiting for the GPU", {});
    case Happens::waits_for_cpu:
        return say("Waiting for the CPU", {});
    case Happens::starts:
        return say("Starting", {});
    case Happens::checks_black_bars:
        return black_bar_words(view, wording);
    case Happens::starts_over:
        return starts_over_sentence(*view.start_over, wording);
    case Happens::goes_on_longer:
        return say("More frames than expected", {});
    case Happens::finishes:
        return say("Finishing", {});
    case Happens::counts_frames:
        return say("Counting the video's frames ({time} so far)", {{"time", format_hms(view.counting_seconds)}});
    case Happens::is_paused:
        return say("Paused", {});
    case Happens::is_canceled:
        return say("Canceling...", {});
    }
    return {};
}

// Formats 1-based metric indices as a contiguous range ("1–3") or comma list ("1, 3").
std::string numbers_text(std::vector<int> numbers) {
    std::sort(numbers.begin(), numbers.end());
    if (numbers.size() > 1 && numbers.back() - numbers.front() == static_cast<int>(numbers.size()) - 1) {
        return std::to_string(numbers.front()) + "–" + std::to_string(numbers.back());
    }
    std::string text;
    for (const int number : numbers) {
        text += (text.empty() ? "" : ", ") + std::to_string(number);
    }
    return text;
}

std::string place_name(Device place, const Wording& wording) {
    return place == Device::cpu ? wording.text("CPU metrics", {}) : wording.text("GPU metrics", {});
}

// Formats a device group heading: "CPU metrics: PSNR, SSIM" when all run together, or
// "GPU metrics 1–2 of 4: VMAF NEG, SSIMULACRA2" when running in turns.
std::string heading(const PlaceView& place, const MetricGroup& group, const Wording& wording) {
    const std::string kind = place_name(place.place, wording);
    const std::string names = listed(group.names, wording);
    if (!place.in_turns || static_cast<int>(group.names.size()) == place.metrics) {
        return after_colon(kind, names, wording);
    }
    return wording.text("{kind} {numbers} of {count}: {labels}", {{"kind", kind},
                                                                   {"numbers", numbers_text(group.numbers)},
                                                                   {"count", static_cast<long long>(place.metrics)},
                                                                   {"labels", names}});
}

// Formats active progress figures: "52.0% (212.4 fps, 0:00:20 remaining)".
std::string playing_words(const MetricGroup& group, const Wording& wording) {
    std::vector<std::string> details;
    if (group.fps > 0) {
        details.push_back(speed_text(group.fps, wording));
    }
    if (group.seconds_left) {
        details.push_back(remaining(*group.seconds_left, wording));
    }
    const std::string percent = group.percent ? percent_text(*group.percent) : "";
    if (details.empty()) {
        return percent;
    }
    const std::string figures = listed(details, wording);
    return percent.empty() ? figures : in_brackets(percent, figures, wording);
}

// Returns true if every group's activity is already stated in the headline status, avoiding duplication.
bool said_beside(const VideoView& view) {
    const auto is_said = [&view](const MetricGroup& group) {
        switch (group.doing) {
        case Doing::starts:
            return view.happens == Happens::starts;
        case Doing::checks_black_bars:
            return view.happens == Happens::checks_black_bars;
        case Doing::starts_over:
            return view.happens == Happens::starts_over && group.start_over == view.start_over;
        case Doing::waits_for_video:  // Wait details are still shown per group in group_words().
            return true;
        default:
            return false;
        }
    };
    return std::all_of(view.places.begin(), view.places.end(), [&is_said](const PlaceView& place) {
        return std::all_of(place.groups.begin(), place.groups.end(), is_said);
    });
}

// Formats one metric group's status line (exhaustive switch, no default).
std::string group_words(const PlaceView& place, const MetricGroup& group, bool is_said, const Wording& wording) {
    const auto& say = wording.text;
    const std::string head = heading(place, group, wording);
    switch (group.doing) {
    case Doing::waits_for_video:
        return say("{kind} queued (waiting for this video's {other} to finish)",
                   {{"kind", head}, {"other", listed(group.waits_for, wording)}});
    case Doing::waits_for_gpu:
        return say("{kind} queued (another video is using the GPU)", {{"kind", head}});
    case Doing::waits_for_cpu:
        return say("{kind} queued (waiting for a free CPU slot)", {{"kind", head}});
    case Doing::starts:
        return is_said ? head : say("{kind} starting", {{"kind", head}});
    case Doing::checks_black_bars:
        return is_said ? head : in_brackets(head, say("checking for black bars", {}), wording);
    case Doing::starts_over:
        return is_said ? head : in_brackets(head, starts_over_after_names(*group.start_over, wording), wording);
    case Doing::plays: {
        const std::string figures = playing_words(group, wording);
        return figures.empty() ? head : head + "   " + figures;
    }
    case Doing::failed:  // Failure details appear in the row tooltip after the run finishes.
        return say("{kind} failed", {{"kind", head}});
    }
    return head;
}

std::string decoded_on(bool gpu) { return gpu ? "GPU" : "CPU"; }

// Formats decoder location for one video, annotating per-metric when concurrent passes differ.
std::string decoded_where(const std::vector<DecodingView>& decoding, bool DecodingView::*on_gpu,
                          const Wording& wording) {
    const bool gpu = decoding.front().*on_gpu;
    if (std::all_of(decoding.begin(), decoding.end(), [&](const DecodingView& one) { return one.*on_gpu == gpu; })) {
        return decoded_on(gpu);
    }
    std::string text;
    // The opposite video can change decoder independently. Group each
    // side by its own device, keeping the first device and metric order.
    for (const bool device : {gpu, !gpu}) {
        std::vector<std::string> names;
        for (const DecodingView& one : decoding) {
            if (one.*on_gpu == device) {
                for (const auto& name : one.metrics) {
                    if (std::find(names.begin(), names.end(), name) == names.end()) {
                        names.push_back(name);
                    }
                }
            }
        }
        text += (text.empty() ? "" : " / ") + in_brackets(decoded_on(device), listed(names, wording), wording);
    }
    return text;
}

std::string decoder_words(const VideoView& view, bool source_only, const Wording& wording) {
    if (view.decoding.empty()) {
        return {};
    }
    const std::string source = decoded_where(view.decoding, &DecodingView::reference_on_gpu, wording);
    if (source_only) {
        return wording.text("Decoder: Source: {source}", {{"source", source}});
    }
    const std::string test = decoded_where(view.decoding, &DecodingView::test_video_on_gpu, wording);
    return wording.text("Decoder: Source: {source}, test video: {test}", {{"source", source}, {"test", test}});
}

std::string joined(const std::vector<std::string>& parts, const std::string& between) {
    std::string text;
    for (const std::string& part : parts) {
        if (!part.empty()) {
            text += (text.empty() ? "" : between) + part;
        }
    }
    return text;
}

std::vector<std::string> place_lines(const VideoView& view, const Wording& wording) {
    const bool is_said = said_beside(view);
    std::vector<std::string> lines;
    for (const PlaceView& place : view.places) {
        std::vector<std::string> parts;
        for (const MetricGroup& group : place.groups) {
            parts.push_back(group_words(place, group, is_said, wording));
        }
        if (parts.empty()) {
            parts.push_back(wording.text("{kind} done", {{"kind", place_name(place.place, wording)}}));
        }
        if (!place.failed.empty()) {
            parts.push_back(wording.text("failed: {metrics}", {{"metrics", listed(place.failed, wording)}}));
        }
        lines.push_back(joined(parts, "   ·   "));
    }
    return lines;
}

// Compact English per-device figures for narrow CLI lines (e.g., "CPU 52.0% (212.4 fps)").
std::string short_places(const VideoView& view) {
    std::vector<std::string> parts;
    for (const PlaceView& place : view.places) {
        for (MetricGroup group : place.groups) {
            if (group.doing == Doing::plays) {
                group.seconds_left.reset();
                parts.push_back(joined({decoded_on(place.place == Device::gpu), playing_words(group, english())}, " "));
            }
        }
    }
    return joined(parts, "  ");
}

// Elides the middle of `text` with "..." if it exceeds `width` characters.
std::string shortened_in_the_middle(const std::string& text, std::size_t width) {
    if (python_length(text) <= width) {
        return text;
    }
    const std::string gap = "...";
    if (width <= gap.size()) {
        return first_characters(text, width);
    }
    const std::size_t kept = width - gap.size();
    return first_characters(text, kept - kept / 2) + gap + (kept / 2 == 0 ? "" : last_characters(text, kept / 2));
}

}  // namespace

VideoWords video_words(const VideoView& view, bool source_only, const Wording& wording) {
    VideoWords words;
    if (view.percent) {
        words.percent = percent_text(*view.percent);
    } else if (view.frames_done) {
        words.percent = wording.text("{frames:,} frames done", {{"frames", *view.frames_done}});
    }
    words.beside = beside_words(view, wording);
    words.places = place_lines(view, wording);
    words.decoder = decoder_words(view, source_only, wording);
    return words;
}

std::string backup_words(const BackupUsed& backup, const Wording& wording) {
    const auto& say = wording.text;
    const auto text = [&backup, &say, &wording]() -> std::string {  // Exhaustive switch, no default.
        const std::string metrics = listed(shown_names(backup.metrics), wording);
        switch (backup.what) {
        case Backup::cpu_after_gpu_error:
            return say("{metrics}: calculated on the CPU because of a GPU error", {{"metrics", metrics}});
        case Backup::cpu_without_gpu:
            return say("{metrics}: calculated on the CPU because no GPU could be used", {{"metrics", metrics}});
        case Backup::gpu_another_way:
            return say("{metrics}: calculated another way on the GPU because of an error", {{"metrics", metrics}});
        case Backup::other_decoder:
            return say("Decoded with another decoder", {});
        case Backup::cpu_decoding:
            return say("Decoded on the CPU because of a GPU decoding error", {});
        }
        return {};
    }();
    return backup.reason.empty() ? text : in_brackets(text, backup.reason, wording);
}

std::string video_line(const std::string& name, const VideoView& view, std::size_t width, bool source_only) {
    constexpr std::size_t shortest_name = 20;
    const VideoWords words = video_words(view, source_only);
    const std::string all = joined({name, words.percent, words.beside, joined(words.places, "  "), words.decoder}, "  ");
    if (python_length(all) <= width) {
        return all;
    }
    const std::string video = joined({words.percent, words.beside}, "  ");
    const auto room_for_name = [width](const std::string& rest) {
        const std::size_t taken = python_length(rest) + 2;
        return width > taken ? width - taken : 0;
    };
    const std::string with_places = joined({video, short_places(view)}, "  ");
    const std::string& rest =
        room_for_name(with_places) >= std::min(shortest_name, python_length(name)) ? with_places : video;
    return joined({shortened_in_the_middle(name, room_for_name(rest)), rest}, "  ");
}

}  // namespace vml

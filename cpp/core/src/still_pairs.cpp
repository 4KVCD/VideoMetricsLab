#include "vml/still_pairs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "vml/export_csv.h"
#include "vml/ffmpeg_run.h"
#include "vml/platform/system.h"
#include "vml/temp_files.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// "  0:12:03  " without the spaces around it.
std::string_view trimmed(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

}  // namespace

long long whole_video_frames(const FrameComparison& comparison, VmafOptions options) {
    options.range_start = 0;
    options.range_end = 0;
    options.range_in_frames = false;
    options.range_in_milliseconds = false;
    const bool resample = comparison.resample_target.has_value();
    // The reference first: each video's lead is taken from its own frames. Frames are the reference's
    // (frame_range.h): the pairs start at its lead, so the last is that many past their count.
    const long long lead = resample ? 0 : std::max(0LL, options.source_lead_frames);
    return lead +
           estimate_total_frames(comparison.source_info, options, resample ? nullptr : &comparison.distorted_info);
}

StillPair still_pair_of(const FrameComparison& comparison, long long pair_frame) {
    StillPair pair;
    pair.pair_frame = pair_frame;
    pair.reference_frame = video_frame(comparison, FrameSide::source, pair_frame);
    pair.test_frame = std::max(0LL, video_frame(comparison, FrameSide::distorted, pair_frame));
    if (comparison.fps > 0) {
        pair.reference_seconds = static_cast<double>(pair.reference_frame) / comparison.fps;
        pair.test_seconds = static_cast<double>(pair.test_frame) / comparison.fps;
    }
    return pair;
}

namespace {

// The pair frame at `seconds`, as a number not yet cut to an integer (a huge
// time must not wrap round below 0): the nearest, a half to the even frame;
// in the last half frame, the last.
double pair_frame_at(const FrameComparison& comparison, double seconds) {
    const double exact = seconds * comparison.fps;
    const double frame = std::nearbyint(exact);
    const auto count = static_cast<double>(comparison.frame_count);
    return frame >= count && exact < count ? count - 1 : frame;
}

}  // namespace

double test_start_seconds(const FrameComparison& comparison) {
    // The pair frame whose test frame is the test video's first: video_frame's inverse at 0.
    const long long first = std::max(0LL, -side_lead(comparison, FrameSide::distorted));
    return comparison.fps > 0 ? static_cast<double>(first) / comparison.fps : 0.0;
}

PairTimeProblem pair_time_problem(const FrameComparison& comparison, double seconds) {
    if (comparison.fps <= 0 || !std::isfinite(seconds) || seconds < 0) {
        return PairTimeProblem::past_end;
    }
    const double frame = pair_frame_at(comparison, seconds);
    if (!(frame < static_cast<double>(comparison.frame_count))) {
        return PairTimeProblem::past_end;
    }
    if (video_frame(comparison, FrameSide::distorted, static_cast<long long>(frame)) < 0) {
        return PairTimeProblem::before_test;
    }
    return PairTimeProblem::none;
}

std::optional<StillPair> still_pair_at(const FrameComparison& comparison, double seconds) {
    if (pair_time_problem(comparison, seconds) != PairTimeProblem::none) {
        return std::nullopt;
    }
    return still_pair_of(comparison, static_cast<long long>(pair_frame_at(comparison, seconds)));
}

std::string still_file_name(const std::string& video, long long frame, double seconds, const std::string& metric_score,
                            std::string_view side) {
    const long long ms = std::llround(std::max(0.0, seconds) * 1000);
    char time[48];
    std::snprintf(time, sizeof(time), "%lldh%02lldm%02lld.%03llds", ms / 3'600'000, ms / 60'000 % 60, ms / 1000 % 60,
                  ms % 1000);
    char number[32];
    std::snprintf(number, sizeof(number), "%06lld", frame);
    std::string name = video + " - frame " + number + " - " + time;
    if (!metric_score.empty()) {
        name += " - " + metric_score;
    }
    name += " - ";
    name += side;
    return file_name_of(name) + ".png";
}

std::filesystem::path unused_path(const std::filesystem::path& file) {
    std::error_code error;
    std::filesystem::path candidate = file;
    for (int number = 2; std::filesystem::exists(candidate, error); ++number) {
        candidate = file.parent_path() / platform::path_from_text(platform::path_text(file.stem()) + " (" +
                                                                  std::to_string(number) + ")" +
                                                                  platform::path_text(file.extension()));
    }
    return candidate;
}

std::vector<std::filesystem::path> unused_paths(const std::vector<std::filesystem::path>& files) {
    std::error_code error;
    const auto any_taken = [&error](const std::vector<std::filesystem::path>& names) {
        return std::any_of(names.begin(), names.end(), [&error](const std::filesystem::path& name) {
            return std::filesystem::exists(name, error);
        });
    };
    if (!any_taken(files)) {
        return files;
    }
    for (int number = 2;; ++number) {
        std::vector<std::filesystem::path> numbered;
        for (const std::filesystem::path& file : files) {
            numbered.push_back(file.parent_path() / platform::path_from_text(platform::path_text(file.stem()) + " (" +
                                                                             std::to_string(number) + ")" +
                                                                             platform::path_text(file.extension())));
        }
        if (!any_taken(numbered)) {
            return numbered;
        }
    }
}

std::vector<std::filesystem::path> write_still_pair(const std::string& ffmpeg, const FrameComparison& comparison,
                                                    const StillPair& pair, const std::filesystem::path& folder,
                                                    StillSize size, const PreviewColorSettings& colors,
                                                    const std::string& metric_score, const CancelToken& cancel) {
    // Both pictures first, then both files: a picture that cannot be made
    // leaves no file behind.
    std::vector<std::string> pictures;
    for (const FrameSide side : {FrameSide::source, FrameSide::distorted}) {
        pictures.push_back(extract_frame_png(ffmpeg, comparison, side, pair.pair_frame, cancel, colors,
                                             PngEncoding::compressed, size));
    }
    const auto stem = [](const VideoInfo& info) { return platform::path_text(info.path.stem()); };
    // One number for both where either name is taken: the pair's files stay together.
    const std::vector<std::filesystem::path> files = unused_paths(
        {folder / platform::path_from_text(still_file_name(stem(comparison.source_info), pair.reference_frame,
                                                           pair.reference_seconds, metric_score, "reference")),
         folder / platform::path_from_text(
                      still_file_name(stem(comparison.distorted_info), pair.test_frame, pair.test_seconds, metric_score,
                                      "test"))});
    for (std::size_t index = 0; index < files.size(); ++index) {
        try {
            write_file_whole(files[index], pictures[index]);
        } catch (const std::runtime_error&) {
            std::error_code ignored;
            for (std::size_t made = 0; made <= index; ++made) {
                std::filesystem::remove(files[made], ignored);
            }
            throw std::runtime_error("Could not write " + platform::path_text(files[index]));
        }
    }
    return files;
}

TimeReading read_time(std::string_view text) {
    TimeReading reading;
    std::vector<double> numbers;
    std::size_t start = 0;
    while (true) {
        const std::size_t colon = text.find(':', start);
        const std::string_view part =
            trimmed(text.substr(start, colon == std::string_view::npos ? colon : colon - start));
        const std::optional<double> number = part.empty() ? std::nullopt : python_float(std::string(part));
        if (!number) {
            return reading;  // format
        }
        numbers.push_back(*number);
        if (colon == std::string_view::npos) {
            break;
        }
        start = colon + 1;
    }
    if (numbers.size() > 3) {
        return reading;
    }
    const auto any = [&numbers](std::size_t count, auto test) {
        return std::any_of(numbers.begin(), numbers.begin() + static_cast<std::ptrdiff_t>(count), test);
    };
    if (any(numbers.size(), [](double number) { return number < 0; })) {
        reading.error = TimeError::negative;
    } else if (any(numbers.size(), [](double number) { return !std::isfinite(number); })) {
        reading.error = TimeError::not_finite;
    } else if (any(numbers.size() - 1, [](double number) { return number != std::floor(number); })) {
        reading.error = TimeError::not_whole;
    } else if (numbers.size() > 1 && numbers.back() >= 60) {
        reading.error = TimeError::seconds_too_large;
    } else if (numbers.size() > 2 && numbers[numbers.size() - 2] >= 60) {
        reading.error = TimeError::minutes_too_large;
    } else {
        double seconds = 0;
        for (const double number : numbers) {
            seconds = seconds * 60 + number;
        }
        reading.seconds = seconds;
    }
    return reading;
}

std::string time_error_text(TimeError error) {
    switch (error) {
    case TimeError::negative:
        return "a time cannot be negative";
    case TimeError::not_finite:
        return "a time must be a finite number";
    case TimeError::not_whole:
        return "hours and minutes must be whole numbers";
    case TimeError::seconds_too_large:
        return "seconds must be below 60";
    case TimeError::minutes_too_large:
        return "minutes must be below 60";
    case TimeError::format:
        break;
    }
    return "use seconds, M:SS or H:MM:SS.sss";
}

std::optional<double> parse_time(std::string_view text) { return read_time(text).seconds; }

std::vector<std::string> split_time_list(std::string_view text) {
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);  // UTF-8's byte order mark
    }
    std::vector<std::string> entries;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find_first_of(",;\n", start);
        const std::string_view entry = trimmed(text.substr(start, end == std::string_view::npos ? end : end - start));
        if (!entry.empty()) {
            entries.emplace_back(entry);
        }
        if (end == std::string_view::npos) {
            break;
        }
        start = end + 1;
    }
    return entries;
}

std::optional<std::string> times_file_text(std::string_view bytes) {
    if (bytes.starts_with("\xFF\xFE") || bytes.starts_with("\xFE\xFF")) {
        return std::nullopt;
    }
    if (bytes.starts_with("\xEF\xBB\xBF")) {
        bytes.remove_prefix(3);
    }
    return std::string(bytes);
}

std::vector<double> parse_time_list(std::string_view text) {
    std::vector<double> times;
    for (const std::string& entry : split_time_list(text)) {
        const TimeReading reading = read_time(entry);
        if (!reading.seconds) {
            throw std::invalid_argument("Not a time: \"" + entry + "\" (" + time_error_text(reading.error) + ")");
        }
        times.push_back(*reading.seconds);
    }
    return times;
}

}  // namespace vml

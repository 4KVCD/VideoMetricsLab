// Parsers for FFmpeg score logs (streaming SAX parser for libvmaf JSON and regex parser
// for XPSNR stats) plus frame-range trimming (ffmpeg_run_parts.h).
#include "ffmpeg_run_parts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <limits>
#include <map>
#include <regex>

#include "vml/python_text.h"

namespace vml {

namespace {

using namespace run_parts;

// Streaming SAX parser for libvmaf JSON logs that retains only 4 bytes per score
// (avoiding multi-GB DOM trees on feature-length films). Uses last-wins for duplicate keys.
class LogReader final : public nlohmann::json::json_sax_t {
public:
    explicit LogReader(const std::map<int, double>& xpsnr) : xpsnr_(xpsnr) {}

    std::vector<int> frames;
    std::map<std::string, std::vector<float>> scores;  // metric key -> per-frame scores

    bool null() override { return value(std::nullopt); }
    bool boolean(bool) override { return value(std::nullopt); }
    bool number_integer(number_integer_t number) override { return value(static_cast<double>(number)); }
    bool number_unsigned(number_unsigned_t number) override { return value(static_cast<double>(number)); }
    bool number_float(number_float_t number, const string_t&) override { return value(number); }
    bool string(string_t&) override { return value(std::nullopt); }
    bool binary(binary_t&) override { return value(std::nullopt); }

    bool key(string_t& name) override {
        next_ = Next::other;
        switch (open_.empty() ? Place::other : open_.back()) {
            case Place::root:
                next_ = name == "frames" ? Next::frames : Next::other;
                break;
            case Place::frame:
                if (name == "frameNum") {
                    next_ = Next::frame_number;
                } else if (name == "metrics") {
                    next_ = Next::metrics;
                    frame_.metrics_is_object = false;  // set true when start_object() enters "metrics"
                    frame_.present.fill(false);
                    frame_.number_of.fill(std::nullopt);
                }
                break;
            case Place::metrics:
                metric_ = index_of(name);
                if (metric_) {
                    frame_.present[*metric_] = true;
                    frame_.number_of[*metric_].reset();
                }
                break;
            default:
                break;
        }
        return true;
    }

    bool start_object(std::size_t) override {
        Place place = Place::other;
        if (open_.empty()) {
            place = Place::root;
        } else if (open_.back() == Place::frames) {
            place = Place::frame;
            frame_ = Frame{};
        } else if (open_.back() == Place::frame && next_ == Next::metrics) {
            place = Place::metrics;
            frame_.metrics_is_object = true;
        }
        open_.push_back(place);
        next_ = Next::other;
        return true;
    }

    bool start_array(std::size_t) override {
        const bool frames_array = !open_.empty() && open_.back() == Place::root && next_ == Next::frames;
        if (frames_array) {
            // Match DOM last-key-wins semantics if "frames" appears more than once.
            frames.clear();
            scores.clear();
        }
        open_.push_back(frames_array ? Place::frames : Place::other);
        next_ = Next::other;
        return true;
    }

    bool end_object() override { return close(); }
    bool end_array() override { return close(); }

    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& error) override {
        throw std::runtime_error(error.what());
    }

private:
    // Parser nesting state for open JSON objects/arrays.
    enum class Place { root, frames, frame, metrics, other };
    // Expected role of the upcoming JSON value after a key.
    enum class Next { other, frames, frame_number, metrics };

    // Metric keys extracted from each frame's "metrics" object.
    static constexpr std::array<const char*, 7> metric_keys{"vmaf",   "vmaf_neg",   "vmaf_v1", "psnr_y",
                                                            "psnr",   "float_ssim", "ssim"};
    enum Metric { vmaf, vmaf_neg, vmaf_v1, psnr_y, psnr, float_ssim, ssim };

    static std::optional<std::size_t> index_of(const std::string& name) {
        for (std::size_t i = 0; i < metric_keys.size(); ++i) {
            if (name == metric_keys[i]) {
                return i;
            }
        }
        return std::nullopt;
    }

    struct Frame {
        std::optional<int> number;
        bool metrics_is_object = false;
        std::array<bool, metric_keys.size()> present{};
        std::array<std::optional<double>, metric_keys.size()> number_of{};
    };

    bool value(std::optional<double> number) {
        constexpr double int_min = std::numeric_limits<int>::min();
        constexpr double int_max = std::numeric_limits<int>::max();
        if (!open_.empty() && open_.back() == Place::frame && next_ == Next::frame_number && number &&
            *number >= int_min && *number <= int_max) {
            frame_.number = static_cast<int>(*number);
        } else if (!open_.empty() && open_.back() == Place::metrics && metric_ && number) {
            frame_.number_of[*metric_] = number;
        }
        next_ = Next::other;
        return true;
    }

    bool close() {
        const Place closed = open_.back();
        open_.pop_back();
        if (closed == Place::frame) {
            finish_frame();
        }
        return true;
    }

    // Commits the finished frame's scores if its "metrics" object contained any known key.
    void finish_frame() {
        const bool has_any =
            frame_.metrics_is_object && std::any_of(frame_.present.begin(), frame_.present.end(), [](bool p) { return p; });
        if (!has_any) {
            return;
        }
        const int frame_number = frame_.number.value_or(static_cast<int>(frames.size()));
        // Preserve exact 0.0 scores: only fall back from psnr_y/float_ssim when absent.
        const auto first = [this](Metric a, Metric b) {
            return frame_.number_of[a] ? frame_.number_of[a] : frame_.number_of[b];
        };
        const auto at = xpsnr_.find(frame_number);
        frames.push_back(frame_number);
        keep("vmaf", frame_.number_of[vmaf]);
        keep("psnr", first(psnr_y, psnr));
        keep("ssim", first(float_ssim, ssim));
        keep("xpsnr", at == xpsnr_.end() ? std::nullopt : std::optional<double>(at->second));
        keep("vmaf_neg", frame_.number_of[vmaf_neg]);
        keep("vmaf_v1", frame_.number_of[vmaf_v1]);
    }

    // Appends `score` (or NaN if missing) to `scores[key]`, backfilling prior frames with NaN.
    void keep(const std::string& key, const std::optional<double>& score) {
        auto kept = scores.find(key);
        if (kept == scores.end()) {
            if (!score) {
                return;  // metric not present in this log so far
            }
            kept = scores.emplace(key, std::vector<float>(frames.size() - 1, std::nanf(""))).first;
        }
        kept->second.push_back(score ? static_cast<float>(*score) : std::nanf(""));
    }

    const std::map<int, double>& xpsnr_;
    std::vector<Place> open_;            // stack of open JSON containers (outermost first)
    Next next_ = Next::other;
    std::optional<std::size_t> metric_;  // active metric key inside "metrics" object
    Frame frame_;
};

}  // namespace

namespace run_parts {

std::vector<std::string> in_column_order(const std::map<std::string, std::vector<float>>& scores) {
    std::vector<std::string> keys;
    for (const char* key : column_keys) {
        if (scores.contains(key)) {
            keys.emplace_back(key);
        }
    }
    return keys;
}

std::map<int, double> parse_xpsnr_log(const std::filesystem::path& path) {
    std::map<int, double> scores;
    std::ifstream file(path, std::ios::binary);
    static const std::regex line_pattern(
        R"(^n:\s*(\d+)\s+XPSNR y:\s*([+-]?(?:inf|nan|(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)))", std::regex::icase);
    for (std::string line; std::getline(file, line);) {
        std::smatch match;
        if (std::regex_search(line, match, line_pattern)) {
            int frame = 0;
            const auto& digits = match[1];
            const auto [ptr, ec] = std::from_chars(&*digits.first, &*digits.first + digits.length(), frame);
            if (ec == std::errc{} && ptr == &*digits.first + digits.length() && frame >= 1) {
                scores[frame - 1] = python_float(match[2].str()).value_or(std::nan(""));
            }
        }
    }
    return scores;
}

std::vector<double> times_of(const std::vector<int>& frames, double fps) {
    std::vector<double> times;
    times.reserve(frames.size());
    for (const int frame : frames) {
        times.push_back(fps > 0 ? frame / fps : 0.0);
    }
    return times;
}

void keep_range(ParsedScores& scores, const FrameRange& range, double fps) {
    if (range.whole()) return;
    // Keep the original frame indices until every score column has used them.
    const auto compact = [&](auto& values, auto missing) {
        std::size_t kept = 0, present = 0;
        for (std::size_t i = 0; i < scores.frame.size(); ++i) {
            const long long frame = scores.frame[i] + range.decode_start;
            if (frame < range.start || (range.end && frame >= *range.end)) continue;
            if (i < values.size()) values[present++] = values[i];
            ++kept;
        }
        values.resize(present);
        values.resize(kept, missing);  // Pad a short column only for retained frames.
    };
    for (auto& [key, values] : scores.metrics) compact(values, std::nanf(""));
    for (auto& [key, values] : scores.exact) compact(values, std::nan(""));
    compact(scores.frame, 0);
    for (int& frame : scores.frame) frame = static_cast<int>(frame + range.decode_start);
    if (scores.frame.empty()) {
        scores.metrics.clear();
        scores.exact.clear();
    }
    scores.failed.clear();
    scores.time = times_of(scores.frame, fps);
}

ParsedScores parse_log(const std::filesystem::path& log_path, double fps,
                       const std::optional<std::filesystem::path>& xpsnr_log_path) {
    const std::map<int, double> xpsnr = xpsnr_log_path ? parse_xpsnr_log(*xpsnr_log_path) : std::map<int, double>{};
    LogReader reader(xpsnr);
    std::ifstream log(log_path, std::ios::binary);
    nlohmann::json::sax_parse(log, &reader);
    ParsedScores parsed;
    if (reader.frames.empty()) {
        return parsed;
    }
    parsed.frame = std::move(reader.frames);
    parsed.time = times_of(parsed.frame, fps);
    parsed.metrics = std::move(reader.scores);
    parsed.order = in_column_order(parsed.metrics);
    return parsed;
}

}  // namespace run_parts

}  // namespace vml

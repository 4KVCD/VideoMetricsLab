#include "arguments.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <regex>
#include <set>

#include "argument_parser.h"
#include "argument_texts.h"
#include "exit_codes.h"
#include "file_names.h"
#include "rules.h"
#include "vml/append.h"
#include "vml/crop_detect.h"
#include "vml/ffprobe.h"
#include "vml/gpu_decoders.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"

namespace vml::cli {

// The usage and help texts, and argparse's way of reading the strings.
using namespace argument_texts;
using argparse::Action;
using argparse::ArgumentError;
using argparse::Nargs;
using argparse::Parser;
using argparse::OptionStrings;
using argparse::OptionTuple;
using argparse::Printed;
using argparse::parse_known;
using argparse::parse_optional;

namespace {

// ---------------------------------------------------------------- the values

// Every metric's key, in the registry's order: "vmaf, vmaf_neg, ...".
std::string metric_keys_text() {
    std::string keys;
    for (const MetricDefinition& metric : metrics()) {
        keys += (keys.empty() ? "" : ", ") + std::string(metric.key);
    }
    return keys;
}

// The metric keys named in a --metrics value, in the registry's order. "all"
// is every metric but HDR VMAF, which refuses all but PQ videos (with it, a
// run of SDR videos asked for "all" would fail), and the planes, which are
// named one by one.
std::vector<std::string> metric_list(const std::string& text) {
    std::vector<std::string> keys;
    if (ascii_lower(python_strip(text)) == "all") {
        for (const MetricDefinition& metric : metrics()) {
            if (metric.key != "vmaf_hdr" && !metric.is_plane()) {
                keys.emplace_back(metric.key);
            }
        }
        return keys;
    }
    std::vector<std::string> named;
    std::string unknown;
    for (std::size_t start = 0; start <= text.size();) {
        std::size_t end = text.find(',', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string part = ascii_lower(python_strip(text.substr(start, end - start)));
        if (!part.empty() && std::find(named.begin(), named.end(), part) == named.end()) {
            named.push_back(part);
            if (find_metric(part) == nullptr) {
                unknown += (unknown.empty() ? "" : ", ") + part;
            }
        }
        start = end + 1;
    }
    if (!unknown.empty() || named.empty()) {
        throw ArgumentError{"unknown metric " + (unknown.empty() ? text : unknown) +
                            "; choose from: all, " + metric_keys_text()};
    }
    for (const MetricDefinition& metric : metrics()) {
        if (std::find(named.begin(), named.end(), metric.key) != named.end()) {
            keys.emplace_back(metric.key);
        }
    }
    return keys;
}

// A whole number above 0, read as Python's int() reads it (the app's
// _positive types).
long long positive_int(const std::string& text) {
    const std::optional<long long> value = python_int(text);
    if (!value) {
        throw ArgumentError{"invalid parse value: " + python_string_repr(text)};
    }
    if (*value <= 0) {
        throw ArgumentError{"must be above 0"};
    }
    return *value;
}

// The conditions of a --segments value ("vmaf<90,ssimulacra2<70"), each
// naming a metric.
std::vector<WeakCondition> weak_conditions(const std::string& text) {
    std::vector<WeakCondition> conditions;
    for (std::size_t start = 0; start <= text.size();) {
        std::size_t end = text.find(',', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string part = ascii_lower(python_strip(text.substr(start, end - start)));
        start = end + 1;
        if (part.empty()) {
            continue;
        }
        std::optional<WeakCondition> condition = parse_weak_condition(part);
        if (!condition) {
            throw ArgumentError{"invalid condition " + python_string_repr(part) +
                                ": write METRIC<VALUE or METRIC>VALUE, such as vmaf<90"};
        }
        condition->key = std::string(python_strip(condition->key));
        if (find_metric(condition->key) == nullptr) {
            throw ArgumentError{"unknown metric " + condition->key + "; choose from: " + metric_keys_text()};
        }
        conditions.push_back(std::move(*condition));
    }
    if (conditions.empty()) {
        throw ArgumentError{"no condition given: write METRIC<VALUE or METRIC>VALUE, such as vmaf<90"};
    }
    return conditions;
}

// --segments' value: conditions; or "saved", "profile:NAME" or "preset:KEY",
// with conditions after it, if any, that change it (take_saved_segments).
void read_segments(const std::string& value, CompareArguments& parsed) {
    std::optional<std::string> source;
    std::string conditions;
    for (std::size_t start = 0; start <= value.size();) {
        std::size_t end = value.find(',', start);
        if (end == std::string::npos) {
            end = value.size();
        }
        const std::string part(python_strip(value.substr(start, end - start)));
        start = end + 1;
        const std::string lower = ascii_lower(part);
        if (lower == "saved" || lower.starts_with("profile:") || lower.starts_with("preset:")) {
            if (source) {
                throw ArgumentError{"give one of saved, profile:NAME and preset:KEY, not " + *source + " and " + part};
            }
            source = part;
        } else {
            conditions += (conditions.empty() ? "" : ",") + part;
        }
    }
    const std::string lower = source ? ascii_lower(*source) : std::string();
    parsed.segments_saved = source.has_value();
    parsed.segments_profile = lower.starts_with("profile:")
                                  ? std::optional(std::string(python_strip(source->substr(8))))
                                  : std::nullopt;
    parsed.segments_preset = lower.starts_with("preset:")
                                 ? std::optional(std::string(python_strip(source->substr(7))))
                                 : std::nullopt;
    // Conditions alone must be some; after a profile, none is fine.
    parsed.segments = source && conditions.empty() ? std::vector<WeakCondition>() : weak_conditions(conditions);
}

// A whole number from 0 up, read as Python's int() reads it.
int int_from_zero(const std::string& text) {
    const std::optional<long long> value = python_int(text);
    if (!value) {
        throw ArgumentError{"invalid int value: " + python_string_repr(text)};
    }
    if (*value < 0 || *value > std::numeric_limits<int>::max()) {
        throw ArgumentError{"must be 0 or more"};
    }
    return static_cast<int>(*value);
}

// A whole number within `range`, the one the window's field takes too
// (option_values.h): --threads and --subsample.
int int_in(const std::string& text, IntRange range) {
    const long long value = range.min > 0 ? positive_int(text) : int_from_zero(text);
    if (value < range.min || value > range.max) {
        throw ArgumentError{"must be from " + std::to_string(range.min) + " to " + std::to_string(range.max)};
    }
    return static_cast<int>(value);
}

// A whole number from 1 to `most`.
int int_up_to(const std::string& text, int most) {
    const long long value = positive_int(text);
    if (value > most) {
        throw ArgumentError{"must be from 1 to " + std::to_string(most)};
    }
    return static_cast<int>(value);
}

// A time in milliseconds: "90", "1:30" or "1:01:30" (the minutes and
// seconds after the first part in two digits, under 60); with `fraction`,
// its seconds may have up to 3 decimals ("1.5", "1:30.25", as the window's
// range is to the millisecond). Nothing for other text.
std::optional<long long> time_ms(std::string_view text, bool fraction) {
    static const std::regex time(R"re(([0-9]{1,9})(?::([0-9]{2}))?(?::([0-9]{2}))?(?:\.([0-9]{1,3}))?)re");
    const std::string stripped(python_strip(text));
    std::smatch parts;
    if (!std::regex_match(stripped, parts, time) || (parts[4].matched && !fraction)) {
        return std::nullopt;
    }
    long long seconds = 0;  // no overflow: 9 digits of hours
    for (std::size_t part = 1; part <= 3 && parts[part].matched; ++part) {
        const long long value = std::stoll(parts[part].str());
        if (part > 1 && value >= 60) {
            return std::nullopt;
        }
        seconds = seconds * 60 + value;
    }
    std::string decimals = parts[4].str();  // "5" is 500 ms
    decimals.resize(3, '0');
    return seconds * 1000 + std::stoll(decimals);
}

// --timeout and --video-timeout: whole seconds, above 0.
long long duration_seconds(const std::string& text) {
    const std::optional<long long> ms = time_ms(text, false);
    if (!ms) {
        throw ArgumentError{"invalid time: " + python_string_repr(text) + " (whole seconds, or H:MM:SS)"};
    }
    if (*ms <= 0) {
        throw ArgumentError{"must be above 0"};
    }
    return *ms / 1000;
}

// --duration: the first milliseconds of the videos, above 0.
long long duration_ms(const std::string& text) {
    const std::optional<long long> ms = time_ms(text, true);
    if (!ms) {
        throw ArgumentError{"invalid time: " + python_string_repr(text) + " (seconds or H:MM:SS, to the millisecond)"};
    }
    if (*ms <= 0) {
        throw ArgumentError{"must be above 0"};
    }
    return *ms;
}

// --range: START-END in milliseconds, each as --duration reads it; no
// END: to the videos' end (0). An END written, 0 included, is after START.
std::pair<long long, long long> time_range_ms(const std::string& text) {
    const std::size_t dash = text.find('-');
    const std::optional<long long> start =
        dash == std::string::npos ? std::nullopt : time_ms(text.substr(0, dash), true);
    const std::string end_text = dash == std::string::npos ? std::string() : text.substr(dash + 1);
    const bool to_the_end = python_strip(end_text).empty();
    const std::optional<long long> end = to_the_end ? std::optional(0LL) : time_ms(end_text, true);
    if (!start || !end) {
        throw ArgumentError{"invalid time range: " + python_string_repr(text) +
                            " (START-END, each seconds or H:MM:SS, to the millisecond; no END: to the end)"};
    }
    if (!to_the_end && *end <= *start) {
        throw ArgumentError{"its end must be after its start"};
    }
    return {*start, *end};
}

// --frames: FIRST-LAST, whole frame numbers counted from 0, LAST included;
// no LAST: to the videos' end. As a range: the first frame and the one past
// the last (0: to the end).
// A resolution test's width and scaling algorithm (--resolution-test): "1280" or "1280:lanczos";
// none written: empty, for --scaler's (with_scalers).
std::pair<int, std::string> resolution_test(const std::string& text) {
    static const std::regex form(R"(\s*(\d{1,5})\s*(?::\s*([a-z]+)\s*)?)");
    std::smatch parts;
    if (!std::regex_match(text, parts, form) || std::stoi(parts[1].str()) == 0 ||
        (parts[2].matched && !is_scaler(parts[2].str()))) {
        // The scalers as a sentence: "bicubic, lanczos, bilinear or spline".
        std::string names;
        for (std::size_t index = 0; index < scalers.size(); ++index) {
            names += (index == 0 ? "" : index + 1 == scalers.size() ? " or " : ", ") + std::string(scalers[index]);
        }
        throw ArgumentError{"invalid resolution test: " + python_string_repr(text) +
                            " (WIDTH or WIDTH:SCALER, such as 1280 or 1280:lanczos; SCALER " + names + ")"};
    }
    return {std::stoi(parts[1].str()), parts[2].str()};
}

// The resolution tests once every argument is read: --scaler's algorithm
// for one given without its own, and each test once, in the order given.
void with_scalers(CompareArguments& parsed) {
    std::vector<std::pair<int, std::string>> tests;
    for (auto [width, scaler] : parsed.resolution_tests) {
        std::pair test{width, scaler.empty() ? parsed.scaler : scaler};
        if (std::ranges::count(tests, test) == 0) {
            tests.push_back(std::move(test));
        }
    }
    parsed.resolution_tests = std::move(tests);
}

std::pair<long long, long long> frame_span(const std::string& text) {
    static const std::regex form(R"(\s*(\d{1,15})\s*-\s*(\d{1,15})?\s*)");
    std::smatch parts;
    if (!std::regex_match(text, parts, form)) {
        throw ArgumentError{"invalid frame range: " + python_string_repr(text) +
                            " (FIRST-LAST, frame numbers from 0; no LAST: to the end)"};
    }
    const long long first = std::stoll(parts[1].str());
    if (!parts[2].matched) {
        return {first, 0};
    }
    const long long last = std::stoll(parts[2].str());
    if (last < first) {
        throw ArgumentError{"its last frame must not be before its first"};
    }
    return {first, last + 1};
}

// A video's lead (--source-lead, --test-lead): a number of frames from 0.
long long lead_frames(const std::string& text) {
    static const std::regex form(R"(\s*(\d{1,12})\s*)");
    std::smatch parts;
    if (!std::regex_match(text, parts, form)) {
        throw ArgumentError{"invalid lead: " + python_string_repr(text) +
                            " (the frames passed over at the video's start, from 0)"};
    }
    return std::stoll(parts[1].str());
}

// --source-lead, --test-lead: a whole number of frames (exact), or a time with a colon or a decimal point
// (8:00, 480.0: roughly where, in seconds above 0).
void lead_value(const std::string& text, std::optional<long long>& frames, std::optional<double>& near) {
    if (text.find_first_of(":.,") == std::string::npos) {
        frames = lead_frames(text);
        near.reset();
        return;
    }
    const std::optional<long long> ms = time_ms(text, true);
    if (!ms || *ms <= 0) {
        throw ArgumentError{"invalid lead: " + python_string_repr(text) +
                            " (frames, a whole number; or a time above 0, as 8:00 or 480.0)"};
    }
    near = static_cast<double>(*ms) / 1000.0;
    frames.reset();
}

// A crop entered by hand (--source-crop, --test-crop): top:bottom:left:right,
// each edge's lines taken up to an even number as the window takes them
// (even_crop_edge), with a note in `notes` when one was odd.
CropEdges crop_edges(const std::string& option, const std::string& text, std::vector<std::string>& notes) {
    const std::optional<CropEdges> edges = parse_crop_edges(text);
    if (!edges) {
        throw ArgumentError{"invalid crop: " + python_string_repr(text) +
                            " (TOP:BOTTOM:LEFT:RIGHT, lines cut from each edge, each 0 to " +
                            std::to_string(crop_edge_range.max) + ", as 22:22:0:0)"};
    }
    CropEdges even = *edges;
    bool rounded = false;
    for (int* lines : {&even.top, &even.bottom, &even.left, &even.right}) {
        const EvenCropEdge edge = even_crop_edge(*lines);
        *lines = edge.lines;
        rounded = rounded || edge.rounded;
    }
    if (rounded) {
        notes.push_back("note: " + option + " " + crop_edges_text(*edges) + " is cut as " + crop_edges_text(even) +
                        ": 4:2:0 video keeps its colour in pairs of lines");
    }
    return even;
}

// A frame rate (--fps): a fraction of whole numbers below 2^53, as many as a
// double holds exactly ("24000/1001"), or a number ("23.976"), above 0.
double frame_rate(const std::string& text) {
    const std::optional<double> value = typed_frame_rate(text);
    if (!value) {
        throw ArgumentError{"invalid parse value: " + python_string_repr(text)};
    }
    if (!(*value > 0) || !std::isfinite(*value)) {
        throw ArgumentError{"must be above 0"};
    }
    if (*value < lowest_typed_frame_rate || *value > highest_typed_frame_rate) {
        throw ArgumentError{"must be between 0.001 and 10000"};
    }
    return *value;
}

// A picture size (--size): a width and a height of 1 to 5 digits, above 0,
// given back as FFmpeg's -video_size reads it ("1920x1080").
std::string picture_size(const std::string& text) {
    static const std::regex size("([0-9]{1,5})x([0-9]{1,5})");
    const std::string stripped(python_strip(text));
    std::smatch parts;
    if (!std::regex_match(stripped, parts, size)) {
        throw ArgumentError{"invalid parse value: " + python_string_repr(text)};
    }
    const long long width = *python_int(parts[1].str());
    const long long height = *python_int(parts[2].str());
    if (width <= 0 || height <= 0) {
        throw ArgumentError{"must be above 0"};
    }
    return std::to_string(width) + "x" + std::to_string(height);
}

// A pixel format's name (--pix-fmt), as FFmpeg writes them: lower-case
// letters, digits and underscores ("yuv420p10le").
std::string pixel_format(const std::string& text) {
    static const std::regex name("[0-9a-z_]+");
    if (!std::regex_match(text, name)) {
        throw ArgumentError{"invalid parse value: " + python_string_repr(text)};
    }
    return text;
}

// A model option's words (--model-v1, --model-hdr): auto, then the bundled
// models' ids.
std::vector<std::string> model_words(const std::vector<ModelChoice>& choices) {
    std::vector<std::string> words;
    for (const ModelChoice& model : choices) {
        words.push_back(model.word);
    }
    return words;
}

std::string choice(const std::string& value, const std::vector<std::string>& choices);

// "on" or "off", with `old_on`, the word an option took before, read as on. A wrong word is
// refused naming on and off only.
std::string on_off(const std::string& value, const std::string& old_on) {
    return value == old_on ? "on" : choice(value, {"on", "off"});
}

std::string choice(const std::string& value, const std::vector<std::string>& choices) {
    if (std::find(choices.begin(), choices.end(), value) == choices.end()) {
        std::string listed;
        for (const std::string& c : choices) {
            listed += (listed.empty() ? "" : ", ") + c;
        }
        throw ArgumentError{"invalid choice: " + python_string_repr(value) + " (choose from " + listed + ")"};
    }
    return value;
}

// The command line's words of a list of choices, in its order.
template <class Value, std::size_t count>
std::vector<std::string> words_of(const std::array<Choice<Value>, count>& choices) {
    std::vector<std::string> words;
    for (const Choice<Value>& option : choices) {
        words.emplace_back(option.word);
    }
    return words;
}

// --black-bars' words: every crop mode's but manual, which a crop given
// (--source-crop, --test-crop) makes.
std::vector<std::string> black_bars_words() {
    std::vector<std::string> words = words_of(crop_mode_choices);
    std::erase(words, choice_of(crop_mode_choices, CropMode::manual)->word);
    return words;
}

// An action that converts its one value with `read`, its message prefixed
// with the action's name, as argparse reports a type's error.
Action option(std::vector<std::string> names, std::function<void(const std::string&)> read) {
    Action action{std::move(names), "", Nargs::one, false, nullptr};
    const std::string name = action.name();
    action.take = [name, read = std::move(read)](const std::vector<std::string>& values) {
        try {
            read(values.front());
        } catch (const ArgumentError& error) {
            throw ArgumentError{"argument " + name + ": " + error.message};
        }
    };
    return action;
}

Action flag(std::vector<std::string> names, bool& target) {
    return {std::move(names), "", Nargs::none, false, [&target](const std::vector<std::string>&) { target = true; }};
}

Action help(const std::string& text) {
    return {{"-h", "--help"}, "", Nargs::none, false, [text](const std::vector<std::string>&) { throw Printed{text}; }};
}

// `action`, marked as an option whose every value is kept when it is given
// more than once.
Action repeatable(Action action) {
    action.repeatable = true;
    return action;
}

// `command`'s help sections (`sections`), then its exit codes (exit_codes.h),
// and a blank line where `more` (its examples) follows.
std::string with_exit_codes(std::string_view sections, std::string_view command, bool more) {
    std::string text(sections);
    while (text.ends_with('\n')) {
        text.pop_back();
    }
    return text + "\n\n" + exit_codes_help(command) + (more ? "\n" : "");
}

// The options that choose the settings (--settings, --no-settings) and, with
// `cache`, the saved scores (--cache-dir, --no-save, --no-cache), added to
// `parser`, keeping what they read in `profile`.
void add_profile_options(Parser& parser, ProfileArguments& profile, bool cache) {
    parser.actions.push_back(option({"--settings"}, [&profile](const std::string& value) {
        profile.settings_file = value;
    }));
    parser.actions.push_back(flag({"--no-settings"}, profile.no_settings));
    parser.exclusive.emplace_back("--settings", "--no-settings");
    if (cache) {
        parser.actions.push_back(option({"--cache-dir"}, [&profile](const std::string& value) {
            profile.cache_dir = value;
        }));
        parser.actions.push_back(flag({"--no-save"}, profile.no_save));
        parser.actions.push_back(flag({"--no-cache"}, profile.no_cache));
        parser.exclusive.emplace_back("--no-save", "--no-cache");
        parser.exclusive.emplace_back("--cache-dir", "--no-cache");
    }
}

// The compare command's parser, keeping what it reads in `parsed`.
Parser compare_parser(CompareArguments& parsed) {
    const std::string help_text = std::string(compare_usage) + with_exit_codes(compare_sections, "compare", true) + examples;
    Parser parser;
    parser.actions = {
        help(help_text),
        // Required unless --batch or --list gives them: checked once read (rules.h).
        {{}, "REFERENCE", Nargs::one, false,
         [&parsed](const std::vector<std::string>& values) { parsed.reference = values.front(); }},
        {{}, "TEST", Nargs::one_or_more, false,
         [&parsed](const std::vector<std::string>& values) { parsed.tests = values; }},
        option({"-m", "--metrics"}, [&parsed](const std::string& value) { parsed.metrics = metric_list(value); }),
        option({"--model"}, [&parsed](const std::string& value) { parsed.model = value; }),
        option({"--model-v1"},
               [&parsed](const std::string& value) { parsed.model_v1 = choice(value, model_words(v1_model_choices())); }),
        option({"--model-hdr"},
               [&parsed](const std::string& value) {
                   parsed.model_hdr = choice(value, model_words(hdr_model_choices()));
               }),
        option({"--black-bars"},
               [&parsed](const std::string& value) { parsed.black_bars = choice(value, black_bars_words()); }),
        option({"--source-crop"},
               [&parsed](const std::string& value) {
                   parsed.source_crop = crop_edges("--source-crop", value, parsed.notes);
               }),
        // Frames, exactly; or a time, roughly, lined up by content around it (lead_value).
        option({"--source-lead"},
               [&parsed](const std::string& value) {
                   lead_value(value, parsed.source_lead, parsed.source_lead_near);
               }),
        option({"--test-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.test_lead, parsed.test_lead_near); }),
        option({"--test-crop"},
               [&parsed](const std::string& value) {
                   parsed.test_crop = crop_edges("--test-crop", value, parsed.notes);
               }),
        option({"--scale-to"},
               [&parsed](const std::string& value) {
                   std::vector<std::string> words = words_of(scale_direction_choices);
                   words.emplace_back(scale_both_word);
                   parsed.scale_to = choice(value, words);
               }),
        option({"--scaler"},
               [&parsed](const std::string& value) {
                   parsed.scaler = choice(value, std::vector<std::string>(scalers.begin(), scalers.end()));
               }),
        // on|off, as every setting's; auto (the word before) is on.
        option({"--align"},
               [&parsed](const std::string& value) { parsed.align = on_off(value, "auto"); }),
        option({"--align-whole-video"},
               [&parsed](const std::string& value) { parsed.align_whole_video = choice(value, {"on", "off"}); }),
        option({"--duration"}, [&parsed](const std::string& value) { parsed.duration_ms = duration_ms(value); }),
        option({"--range"}, [&parsed](const std::string& value) { parsed.range_ms = time_range_ms(value); }),
        option({"--frames"}, [&parsed](const std::string& value) { parsed.frames = frame_span(value); }),
        repeatable(option({"--resolution-test"},
               [&parsed](const std::string& value) { parsed.resolution_tests.push_back(resolution_test(value)); })),
        option({"--colour", "--color"},
               [&parsed](const std::string& value) {
                   parsed.colour = choice(value, {"pq-bt2020", "hlg-bt2020", "bt709"});
               }),
        option({"--film-grain"},
               [&parsed](const std::string& value) {
                   std::vector<std::string> words = words_of(film_grain_choices);
                   words.emplace_back(film_grain_both_word);
                   parsed.film_grain = choice(value, words);
               }),
        option({"--fps"}, [&parsed](const std::string& value) { parsed.fps = frame_rate(value); }),
        option({"--size"}, [&parsed](const std::string& value) { parsed.size = picture_size(value); }),
        option({"--pix-fmt"}, [&parsed](const std::string& value) { parsed.pix_fmt = pixel_format(value); }),
        repeatable(
            option({"--cvvdp-display"}, [&parsed](const std::string& value) { parsed.cvvdp_displays.push_back(value); })),
        flag({"--cvvdp-fill"}, parsed.cvvdp_fill),
        option({"--subsample"},
               [&parsed](const std::string& value) { parsed.subsample = int_in(value, subsample_range); }),
        option({"--threads"}, [&parsed](const std::string& value) { parsed.threads = int_in(value, threads_range); }),
        option({"--vmaf-on"}, [&parsed](const std::string& value) { parsed.vmaf_on = choice(value, {"gpu", "cpu"}); }),
        option({"--cambi-on"}, [&parsed](const std::string& value) { parsed.cambi_on = choice(value, {"gpu", "cpu"}); }),
        option({"--ciede2000-on"},
               [&parsed](const std::string& value) { parsed.ciede2000_on = choice(value, {"gpu", "cpu"}); }),
        option({"--ms-ssim-on"},
               [&parsed](const std::string& value) { parsed.ms_ssim_on = choice(value, {"gpu", "cpu"}); }),
        option({"--vship"},
               [&parsed](const std::string& value) {
                   std::vector<std::string> words;
                   for (const VshipBuild build : vship_builds) {
                       words.emplace_back(vship_build_value(build));
                   }
                   parsed.vship = choice(value, words);
               }),
        option({"--vship-pass"},
               [&parsed](const std::string& value) { parsed.vship_pass = choice(value, {"one", "each"}); }),
        option({"--more-gpu-at-once"},
               [&parsed](const std::string& value) { parsed.more_gpu_at_once = choice(value, {"on", "off"}); }),
        flag({"--cpu"}, parsed.cpu),
        flag({"--no-gpu-decode"}, parsed.no_gpu_decode),
        option({"--gpu-decode"},
               [&parsed](const std::string& value) {
                   std::vector<std::string> words = gpu_maker_words();
                   words.insert(words.begin(), "auto");
                   parsed.gpu_decode = choice(value, words);
               }),
        option({"--vvc-decoder"},
               [&parsed](const std::string& value) { parsed.vvc_decoder = choice(value, {"gpu", "cpu"}); }),
        option({"--gpu"}, [&parsed](const std::string& value) { parsed.gpu = value; }),
        // No longer used (the CPU's metrics run one video at a time), still
        // taken so scripts that give it keep working: compare says it is
        // ignored. Not in the usage or the help.
        [&parsed] {
            Action parallel = option({"--parallel"}, [&parsed](const std::string& value) {
                const std::optional<long long> number = python_int(value);
                if (!number) {
                    throw ArgumentError{"invalid int value: " + python_string_repr(value)};
                }
                parsed.parallel = static_cast<int>(std::clamp<long long>(
                    *number, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
            });
            parallel.hidden = true;
            return parallel;
        }(),
        // check and skip (the words before) are on and off.
        option({"--frame-counts"},
               [&parsed](const std::string& value) {
                   parsed.frame_counts = value == "check" ? "on"
                                         : value == "skip"  ? "off"
                                                            : choice(value, {"on", "off"});
               }),
        flag({"--recalculate"}, parsed.recalculate),
        option({"--test-remuxes"},
               [&parsed](const std::string& value) { parsed.test_remuxes = choice(value, {"on", "off"}); }),
        option({"--bitrate-stats"},
               [&parsed](const std::string& value) { parsed.bitrate_stats = choice(value, {"on", "off"}); }),
        flag({"--difference"}, parsed.difference),
        option({"--csv"}, [&parsed](const std::string& value) { parsed.csv = value; }),
        option({"--json"}, [&parsed](const std::string& value) { parsed.json_path = value; }),
        option({"--frames-json"}, [&parsed](const std::string& value) { parsed.frames_json = value; }),
        option({"--score-summary"}, [&parsed](const std::string& value) { parsed.score_summary = value; }),
        option({"--batch"}, [&parsed](const std::string& value) { parsed.batch = value; }),
        option({"--list"}, [&parsed](const std::string& value) { parsed.list = value; }),
        option({"--save-list"}, [&parsed](const std::string& value) { parsed.save_list = value; }),
        option({"--scores-csv"}, [&parsed](const std::string& value) { parsed.scores_csv = value; }),
        option({"--worst"}, [&parsed](const std::string& value) { parsed.worst = int_up_to(value, 1000); }),
        option({"--segments"}, [&parsed](const std::string& value) { read_segments(value, parsed); }),
        flag({"--segments-all"}, parsed.segments_all),
        flag({"--segments-any"}, parsed.segments_any),
        option({"--segment-min-frames"},
               [&parsed](const std::string& value) {
                   parsed.segment_min_frames = int_up_to(value, std::numeric_limits<int>::max());
               }),
        option({"--segment-merge-frames"},
               [&parsed](const std::string& value) { parsed.segment_merge_frames = int_from_zero(value); }),
        option({"--segments-dir"}, [&parsed](const std::string& value) { parsed.segments_dir = value; }),
        option({"--segments-report"}, [&parsed](const std::string& value) { parsed.segments_report = value; }),
        repeatable(option({"--require"},
               [&parsed](const std::string& value) {
                   try {
                       for (GateRule& rule : read_gate_rules(value)) {
                           parsed.require.push_back(std::move(rule));
                       }
                   } catch (const std::invalid_argument& error) {
                       throw ArgumentError{error.what()};
                   }
               })),
        flag({"--fail-on-segments"}, parsed.fail_on_segments),
        option({"--stills"}, [&parsed](const std::string& value) { parsed.stills = value; }),
        option({"--stills-from"},
               [&parsed](const std::string& value) { parsed.stills_from = choice(value, {"worst", "segments"}); }),
        option({"--stills-count"}, [&parsed](const std::string& value) { parsed.stills_count = int_up_to(value, 100); }),
        option({"--run-dir"}, [&parsed](const std::string& value) { parsed.run_dir = value; }),
        option({"--log-file"}, [&parsed](const std::string& value) { parsed.log_file = value; }),
        option({"--name"}, [&parsed](const std::string& value) { parsed.name = value; }),
        flag({"--notify"}, parsed.notify),
        flag({"-q", "--quiet"}, parsed.quiet),
        flag({"-v", "--verbose"}, parsed.verbose),
        option({"--progress"}, [&parsed](const std::string& value) { parsed.progress = choice(value, {"text", "jsonl"}); }),
        option({"--timeout"}, [&parsed](const std::string& value) { parsed.timeout = duration_seconds(value); }),
        option({"--video-timeout"},
               [&parsed](const std::string& value) { parsed.video_timeout = duration_seconds(value); }),
        flag({"--cancel-on-stdin-eof"}, parsed.cancel_on_stdin_eof),
    };
    parser.exclusive = {{"--duration", "--range"},
                        {"--duration", "--frames"},
                        {"--range", "--frames"},
                        {"--no-gpu-decode", "--gpu-decode"},
                        {"--segments-all", "--segments-any"},
                        {"--batch", "--save-list"},
                        {"--list", "-m"},
                        {"--list", "--model"},
                        {"--list", "--model-v1"},
                        {"--list", "--model-hdr"},
                        {"--list", "--black-bars"},
                        {"--list", "--source-crop"},
                        {"--list", "--test-crop"},
                        {"--list", "--scale-to"},
                        {"--list", "--scaler"},
                        {"--list", "--resolution-test"},
                        {"--list", "--duration"},
                        {"--list", "--range"},
                        {"--list", "--frames"},
                        {"--list", "--source-lead"},
                        {"--list", "--test-lead"},
                        {"--list", "--film-grain"},
                        {"--list", "--cvvdp-display"},
                        {"--list", "--cvvdp-fill"},
                        {"--list", "--subsample"},
                        {"--list", "--batch"},
                        {"--list", "--save-list"}};
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

// The bitrate command's parser, keeping what it reads in `parsed`.
Parser bitrate_parser(BitrateArguments& parsed) {
    Parser parser;
    parser.actions = {
        help(std::string(bitrate_usage) + with_exit_codes(bitrate_sections, "bitrate", true) + examples),
        {{}, "VIDEO", Nargs::one_or_more, true,
         [&parsed](const std::vector<std::string>& values) { parsed.videos = values; }},
        option({"--fps"}, [&parsed](const std::string& value) { parsed.fps = frame_rate(value); }),
        option({"--csv"}, [&parsed](const std::string& value) { parsed.csv = value; }),
        flag({"--no-adjust-start"}, parsed.no_adjust_start),
        flag({"--difference"}, parsed.difference),
        option({"--json"}, [&parsed](const std::string& value) { parsed.json_path = value; }),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

// The output options of saved show and report, in `parsed`'s own fields.
std::vector<Action> saved_output_options(CompareArguments& parsed) {
    return {
        option({"--json"}, [&parsed](const std::string& value) { parsed.json_path = value; }),
        option({"--csv"}, [&parsed](const std::string& value) { parsed.csv = value; }),
        option({"--frames-json"}, [&parsed](const std::string& value) { parsed.frames_json = value; }),
        option({"--score-summary"}, [&parsed](const std::string& value) { parsed.score_summary = value; }),
        option({"--run-dir"}, [&parsed](const std::string& value) { parsed.run_dir = value; }),
        option({"--worst"}, [&parsed](const std::string& value) { parsed.worst = int_up_to(value, 1000); }),
        option({"--segments"}, [&parsed](const std::string& value) { read_segments(value, parsed); }),
        flag({"--segments-all"}, parsed.segments_all),
        flag({"--segments-any"}, parsed.segments_any),
        option({"--segment-min-frames"},
               [&parsed](const std::string& value) {
                   parsed.segment_min_frames = int_up_to(value, std::numeric_limits<int>::max());
               }),
        option({"--segment-merge-frames"},
               [&parsed](const std::string& value) { parsed.segment_merge_frames = int_from_zero(value); }),
        option({"--segments-dir"}, [&parsed](const std::string& value) { parsed.segments_dir = value; }),
        option({"--segments-report"}, [&parsed](const std::string& value) { parsed.segments_report = value; }),
        option({"--stills"}, [&parsed](const std::string& value) { parsed.stills = value; }),
        option({"--stills-from"},
               [&parsed](const std::string& value) { parsed.stills_from = choice(value, {"worst", "segments"}); }),
        option({"--stills-count"}, [&parsed](const std::string& value) { parsed.stills_count = int_up_to(value, 100); }),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
}

// The saved command's parser, keeping what it reads in `parsed`.
Parser saved_parser(SavedArguments& parsed) {
    Parser parser;
    parser.actions = {
        help(std::string(saved_usage) + with_exit_codes(saved_sections, "saved", true) + examples),
        {{}, "{list,show,delete,rebuild,relocate,audit}", Nargs::one, true,
         [&parsed](const std::vector<std::string>& values) {
             parsed.action = choice(values.front(), {"list", "show", "delete", "rebuild", "relocate", "audit"});
         }},
        {{}, "ITEM", Nargs::one_or_more, false,
         [&parsed](const std::vector<std::string>& values) { parsed.items = values; }},
        option({"--filter"}, [&parsed](const std::string& value) { parsed.filter = value; }),
        flag({"--dry-run"}, parsed.dry_run),
        option({"--report"},
               [&parsed](const std::string& value) { parsed.report = choice(value, {"health", "card", "both"}); }),
        option({"-m", "--metrics"},
               [&parsed](const std::string& value) { parsed.output.metrics = metric_list(value); }),
    };
    for (Action& action : saved_output_options(parsed.output)) {
        parser.actions.push_back(std::move(action));
    }
    parser.exclusive = {{"--segments-all", "--segments-any"}};
    add_profile_options(parser, parsed.profile, false);
    parser.actions.push_back(option({"--cache-dir"}, [&parsed](const std::string& value) {
        parsed.profile.cache_dir = value;
    }));
    return parser;
}

// The settings command's parser.
Parser settings_parser(SettingsArguments& parsed) {
    Parser parser;
    parser.actions = {
        help(std::string(settings_usage) + with_exit_codes(settings_sections, "settings", true) + examples),
        {{}, "{export,profiles,import}", Nargs::one, true,
         [&parsed](const std::vector<std::string>& values) {
             parsed.action = choice(values.front(), {"export", "profiles", "import"});
         }},
        {{}, "FILE", Nargs::one_or_more, true,
         [&parsed](const std::vector<std::string>& values) { parsed.items = values; }},
        flag({"--complete"}, parsed.complete),
        flag({"--profiles-only"}, parsed.profiles_only),
        option({"--on-conflict"},
               [&parsed](const std::string& value) {
                   parsed.on_conflict = choice(value, {"replace", "keep-both", "skip"});
               }),
    };
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

// The report command's parser.
Parser report_parser(SavedArguments& parsed) {
    Parser parser;
    parser.actions = {
        help(std::string(report_usage) + with_exit_codes(report_sections, "report", true) + examples),
        {{}, "RUNFILE", Nargs::one_or_more, true,
         [&parsed](const std::vector<std::string>& values) { parsed.items = values; }},
    };
    for (Action& action : saved_output_options(parsed.output)) {
        parser.actions.push_back(std::move(action));
    }
    parser.exclusive = {{"--segments-all", "--segments-any"}};
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

// A number as Python's float() reads it, and finite.
double finite_float(const std::string& text) {
    const std::optional<double> value = python_float(text);
    if (!value) {
        throw ArgumentError{"invalid float value: " + python_string_repr(text)};
    }
    if (!std::isfinite(*value)) {
        throw ArgumentError{"must be a finite number"};
    }
    return *value;
}

// The target command's parser, keeping what it reads in `parsed`.
Parser target_parser(TargetArguments& parsed) {
    Action scores = repeatable(
        option({"--scores"}, [&parsed](const std::string& value) { parsed.scores.push_back(value); }));
    Action metric = option({"--metric"}, [&parsed](const std::string& value) {
        const std::string key = ascii_lower(python_strip(value));
        if (find_metric(key) == nullptr) {
            std::string keys;
            for (const MetricDefinition& each : metrics()) {
                keys += (keys.empty() ? "" : ", ") + std::string(each.key);
            }
            throw ArgumentError{"no metric has the key " + python_string_repr(value) + "; choose from: " + keys};
        }
        parsed.metric = key;
    });
    Action target = option({"--value"}, [&parsed](const std::string& value) { parsed.value = finite_float(value); });
    scores.required = metric.required = target.required = true;
    Parser parser;
    parser.actions = {
        help(std::string(target_usage) + with_exit_codes(target_sections, "target", true) + examples),
        std::move(scores),
        std::move(metric),
        std::move(target),
        option({"--by"}, [&parsed](const std::string& value) { parsed.by = ascii_lower(python_strip(value)); }),
        option({"--stat"}, [&parsed](const std::string& value) { parsed.stat = choice(value, summary_statistics()); }),
        option({"--sequence"}, [&parsed](const std::string& value) { parsed.sequence = value; }),
        option({"--json"}, [&parsed](const std::string& value) { parsed.json_path = value; }),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    return parser;
}

// The diff command's parser: OLD and NEW are `parsed`'s items, in order.
Parser diff_parser(SavedArguments& parsed) {
    CompareArguments& output = parsed.output;
    Parser parser;
    parser.actions = {
        help(std::string(diff_usage) + with_exit_codes(diff_sections, "diff", true) + examples),
        {{}, "OLD", Nargs::one, true,
         [&parsed](const std::vector<std::string>& values) { parsed.items.push_back(values.front()); }},
        {{}, "NEW", Nargs::one, true,
         [&parsed](const std::vector<std::string>& values) { parsed.items.push_back(values.front()); }},
        option({"--segments"}, [&output](const std::string& value) { read_segments(value, output); }),
        flag({"--segments-all"}, output.segments_all),
        flag({"--segments-any"}, output.segments_any),
        option({"--segment-min-frames"},
               [&output](const std::string& value) {
                   output.segment_min_frames = int_up_to(value, std::numeric_limits<int>::max());
               }),
        option({"--segment-merge-frames"},
               [&output](const std::string& value) { output.segment_merge_frames = int_from_zero(value); }),
        option({"--json"}, [&output](const std::string& value) { output.json_path = value; }),
        flag({"-q", "--quiet"}, output.quiet),
    };
    parser.exclusive = {{"--segments-all", "--segments-any"}};
    // A saved comparison's ID is looked for where saved finds it: the
    // settings' folder, or --cache-dir's.
    add_profile_options(parser, parsed.profile, false);
    parser.actions.push_back(option({"--cache-dir"}, [&parsed](const std::string& value) {
        parsed.profile.cache_dir = value;
    }));
    return parser;
}

// The bdrate command's parser, keeping what it reads in `parsed`.
Parser bdrate_parser(BdrateArguments& parsed) {
    Action anchor = option({"--anchor"}, [&parsed](const std::string& value) { parsed.anchor = value; });
    Action test = option({"--test"}, [&parsed](const std::string& value) { parsed.test = value; });
    anchor.required = test.required = true;
    Parser parser;
    parser.actions = {
        help(std::string(bdrate_usage) + with_exit_codes(bdrate_sections, "bdrate", true) + examples),
        std::move(anchor),
        std::move(test),
        option({"-m", "--metrics"}, [&parsed](const std::string& value) { parsed.metrics = metric_list(value); }),
        option({"--group-by"}, [&parsed](const std::string& value) { parsed.group_by = value; }),
        option({"--json"}, [&parsed](const std::string& value) { parsed.json_path = value; }),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    return parser;
}

// Reads a command's strings with its parser, then checks the command's rules
// (rules.h) with `action` the action given (saved's, settings'); their errors
// are its own (argparse's error() of the command's parser).
std::vector<std::string> parse_command(const Parser& parser, const std::string& usage, const std::string& prog,
                                       const std::vector<std::string>& strings, const std::string& command,
                                       const std::string* action = nullptr) {
    GivenArguments given;
    std::vector<std::string> extras;
    try {
        extras = parse_known(parser, strings, &given);
    } catch (const ArgumentError& error) {
        throw UsageError(usage, prog + ": error: " + error.message);
    }
    if (const std::optional<std::string> broken = broken_rule(command, given, action != nullptr ? *action : "")) {
        throw UsageError(usage, prog + ": error: " + *broken);
    }
    return extras;
}

}  // namespace

std::string top_help() {
    return std::string(top_usage) + "\n" + version_text + ": video quality metrics from the command line.\n" +
           top_sections + examples + "\n" + program + " compare --help lists every option.\n";
}

const std::string& version_line() { return version_text; }

namespace {

// The align command's parser, keeping what it reads in `align`.
Parser align_parser(AlignArguments& align) {
    Parser parser;
    parser.actions = {
        help(std::string(align_usage) + with_exit_codes(align_sections, "align", false)),
        {{}, "REFERENCE", Nargs::one, true,
         [&align](const std::vector<std::string>& values) { align.reference = values.front(); }},
        {{}, "TEST", Nargs::one, true,
         [&align](const std::vector<std::string>& values) { align.test = values.front(); }},
        option({"--black-bars"},
               [&align](const std::string& value) {
                   align.black_bars = choice(value, black_bars_words());
               }),
        option({"--align-whole-video"},
               [&align](const std::string& value) {
                   align.whole_video = choice(value, {"on", "off"});
               }),
        option({"--source-lead"},
               [&align](const std::string& value) {
                   lead_value(value, align.source_lead, align.source_lead_near);
               }),
        option({"--test-lead"},
               [&align](const std::string& value) {
                   lead_value(value, align.test_lead, align.test_lead_near);
               }),
        option({"--json"}, [&align](const std::string& value) { align.json_path = value; }),
        flag({"-q", "--quiet"}, align.quiet),
    };
    add_profile_options(parser, align.profile, true);
    return parser;
}

// The stills command's parser, keeping what it reads in `stills`.
Parser stills_parser(StillsArguments& stills) {
    Parser parser;
    parser.actions = {
        help(std::string(stills_usage) + with_exit_codes(stills_sections, "stills", false)),
        {{}, "REFERENCE", Nargs::one, true,
         [&stills](const std::vector<std::string>& values) { stills.reference = values.front(); }},
        {{}, "TEST", Nargs::one, true,
         [&stills](const std::vector<std::string>& values) { stills.test = values.front(); }},
        repeatable(option({"--at"}, [&stills](const std::string& value) { stills.at.push_back(value); })),
        option({"--at-file"}, [&stills](const std::string& value) { stills.at_file = value; }),
        [&stills] {
            Action out = option({"--out"}, [&stills](const std::string& value) { stills.out = value; });
            out.required = true;
            return out;
        }(),
        option({"--align"},
               [&stills](const std::string& value) { stills.align = on_off(value, "auto"); }),
        option({"--align-whole-video"},
               [&stills](const std::string& value) {
                   stills.whole_video = choice(value, {"on", "off"});
               }),
        option({"--source-lead"},
               [&stills](const std::string& value) { stills.source_lead = lead_frames(value); }),
        option({"--test-lead"},
               [&stills](const std::string& value) { stills.test_lead = lead_frames(value); }),
        option({"--size"},
               [&stills](const std::string& value) {
                   stills.size = choice(value, {"compared", "native"});
               }),
        option({"--black-bars"},
               [&stills](const std::string& value) {
                   stills.black_bars = choice(value, black_bars_words());
               }),
        flag({"-q", "--quiet"}, stills.quiet),
    };
    parser.one_required.push_back({"--at", "--at-file"});
    add_profile_options(parser, stills.profile, true);
    return parser;
}

// The inspect command's parser, keeping what it reads in `inspect`.
Parser inspect_parser(InspectArguments& inspect) {
    Parser parser;
    parser.actions = {
        help(std::string(inspect_usage) + with_exit_codes(inspect_sections, "inspect", false)),
        {{}, "VIDEO", Nargs::one_or_more, true,
         [&inspect](const std::vector<std::string>& values) { inspect.videos = values; }},
        option({"--keyframes"},
               [&inspect](const std::string& value) {
                   inspect.keyframes = int_in(value, IntRange{0, 1000, InspectArguments{}.keyframes});
               }),
        option({"--json"}, [&inspect](const std::string& value) { inspect.json_path = value; }),
    };
    add_profile_options(parser, inspect.profile, false);
    return parser;
}

// The describe command's parser, keeping what it reads in `describe`.
Parser describe_parser(DescribeArguments& describe) {
    Parser parser;
    parser.actions = {
        help(std::string(describe_usage) + with_exit_codes(describe_sections, "describe", false)),
        option({"--json"}, [&describe](const std::string& value) { describe.json_path = value; }),
    };
    return parser;
}

// The devices command's parser, keeping what it reads in `devices`.
Parser devices_parser(DevicesArguments& devices) {
    Parser parser;
    parser.actions = {
        help(std::string(devices_usage) + with_exit_codes(devices_sections, "devices", false)),
        option({"--json"}, [&devices](const std::string& value) { devices.json_path = value; }),
    };
    add_profile_options(parser, devices.profile, false);
    return parser;
}

// The parser of `command`, one of command_names, keeping what it reads in
// `parsed`.
Parser command_parser(const std::string& command, Arguments& parsed) {
    if (command == "compare") {
        return compare_parser(parsed.compare);
    }
    if (command == "devices") {
        return devices_parser(parsed.devices);
    }
    if (command == "bitrate") {
        return bitrate_parser(parsed.bitrate);
    }
    if (command == "bdrate") {
        return bdrate_parser(parsed.bdrate);
    }
    if (command == "saved") {
        return saved_parser(parsed.saved);
    }
    if (command == "report") {
        return report_parser(parsed.saved);
    }
    if (command == "target") {
        return target_parser(parsed.target);
    }
    if (command == "diff") {
        return diff_parser(parsed.saved);
    }
    if (command == "align") {
        return align_parser(parsed.align);
    }
    if (command == "stills") {
        return stills_parser(parsed.stills);
    }
    if (command == "inspect") {
        return inspect_parser(parsed.inspect);
    }
    if (command == "describe") {
        return describe_parser(parsed.describe);
    }
    if (command == "settings") {
        return settings_parser(parsed.settings);
    }
    throw std::invalid_argument("no command " + command);
}

}  // namespace

Arguments parse_arguments(const std::vector<std::string>& arguments) {
    Arguments parsed;
    std::vector<std::string> command_extras;
    Parser top;
    top.actions = {
        help(top_help()),
        {{"--version"}, "", Nargs::none, false,
         [](const std::vector<std::string>&) { throw Printed{version_text + "\n"}; }},
        {{}, "COMMAND", Nargs::command, false,
         [&](const std::vector<std::string>& values) {
             std::string command;
             try {
                 command = choice(values.front(), command_names());
             } catch (const ArgumentError& error) {
                 throw ArgumentError{"argument COMMAND: " + error.message};
             }
             const std::vector<std::string> rest(values.begin() + 1, values.end());
             if (command == "compare") {
                 parsed.command = Command::compare;
                 parsed.compare.command_line = arguments;
                 const Parser parser = compare_parser(parsed.compare);
                 const std::string prog = std::string(program) + " compare";
                 command_extras = parse_command(parser, compare_usage, prog, rest, command);
                 with_scalers(parsed.compare);
                 if (parsed.compare.name) {
                     if (const std::optional<std::string> wrong =
                             name_template_error(*parsed.compare.name, parsed.compare.batch.has_value())) {
                         throw UsageError(compare_usage, prog + ": error: argument --name: " + *wrong);
                     }
                 }
             } else if (command == "bitrate") {
                 parsed.command = Command::bitrate;
                 const Parser parser = bitrate_parser(parsed.bitrate);
                 const std::string prog = std::string(program) + " bitrate";
                 command_extras = parse_command(parser, bitrate_usage, prog, rest, command);
             } else if (command == "saved" || command == "report") {
                 const bool saved = command == "saved";
                 parsed.command = saved ? Command::saved : Command::report;
                 parsed.saved.action = saved ? "" : "report";
                 const Parser parser = saved ? saved_parser(parsed.saved) : report_parser(parsed.saved);
                 const char* usage = saved ? saved_usage : report_usage;
                 const std::string prog = std::string(program) + " " + command;
                 command_extras = parse_command(parser, usage, prog, rest, command, &parsed.saved.action);
             } else if (command == "target") {
                 parsed.command = Command::target;
                 const Parser parser = target_parser(parsed.target);
                 command_extras = parse_command(parser, target_usage, std::string(program) + " target", rest, command);
             } else if (command == "diff") {
                 parsed.command = Command::diff;
                 parsed.saved.action = "diff";
                 const Parser parser = diff_parser(parsed.saved);
                 const std::string prog = std::string(program) + " diff";
                 command_extras = parse_command(parser, diff_usage, prog, rest, command);
             } else if (command == "align") {
                 parsed.command = Command::align;
                 const Parser parser = align_parser(parsed.align);
                 command_extras = parse_command(parser, align_usage, std::string(program) + " align", rest, command);
             } else if (command == "stills") {
                 parsed.command = Command::stills;
                 StillsArguments& stills = parsed.stills;
                 const Parser parser = stills_parser(stills);
                 const std::string prog = std::string(program) + " stills";
                 command_extras = parse_command(parser, stills_usage, prog, rest, command);
                 if (stills.out.empty()) {  // given, but empty (an unset variable in a script)
                     throw UsageError(stills_usage, prog + ": error: the following arguments are required: --out");
                 }
             } else if (command == "inspect") {
                 parsed.command = Command::inspect;
                 const Parser parser = inspect_parser(parsed.inspect);
                 command_extras =
                     parse_command(parser, inspect_usage, std::string(program) + " inspect", rest, command);
             } else if (command == "describe") {
                 parsed.command = Command::describe;
                 const Parser parser = describe_parser(parsed.describe);
                 command_extras =
                     parse_command(parser, describe_usage, std::string(program) + " describe", rest, command);
             } else if (command == "settings") {
                 parsed.command = Command::settings;
                 const Parser parser = settings_parser(parsed.settings);
                 const std::string prog = std::string(program) + " settings";
                 command_extras = parse_command(parser, settings_usage, prog, rest, command, &parsed.settings.action);
             } else if (command == "bdrate") {
                 parsed.command = Command::bdrate;
                 const Parser parser = bdrate_parser(parsed.bdrate);
                 command_extras = parse_command(parser, bdrate_usage, std::string(program) + " bdrate", rest, command);
             } else {
                 parsed.command = Command::devices;
                 const Parser parser = devices_parser(parsed.devices);
                 command_extras =
                     parse_command(parser, devices_usage, std::string(program) + " devices", rest, command);
             }
         }},
    };
    try {
        std::vector<std::string> extras = parse_known(top, arguments);
        append(extras, command_extras);
        if (!extras.empty()) {
            std::string listed;
            for (const std::string& extra : extras) {
                listed += (listed.empty() ? "" : " ") + extra;
            }
            throw ArgumentError{"unrecognized arguments: " + listed};
        }
    } catch (const ArgumentError& error) {
        throw UsageError(top_usage, std::string(program) + ": error: " + error.message);
    } catch (const Printed& printed) {
        parsed.print_and_exit = printed.text;
    }
    return parsed;
}

bool progress_jsonl_asked(const std::vector<std::string>& arguments) {
    if (arguments.empty() || arguments.front() != "compare") {
        return false;
    }
    CompareArguments ignored;
    const Parser parser = compare_parser(ignored);
    OptionStrings options;
    for (const Action& action : parser.actions) {
        for (const std::string& option : action.option_strings) {
            options.emplace_back(option, &action);
        }
    }
    const Action* progress = parser.option("--progress");
    std::optional<std::string> value;  // the last --progress given, as its action would take it
    for (std::size_t at = 1; at < arguments.size() && arguments[at] != "--"; ++at) {
        const std::optional<std::vector<OptionTuple>> tuples = parse_optional(options, arguments[at]);
        if (!tuples || tuples->size() != 1 || tuples->front().action != progress) {
            continue;  // an argument, another option, or an abbreviation of more than one
        }
        if (tuples->front().explicit_argument) {
            value = tuples->front().explicit_argument;
        } else if (at + 1 < arguments.size() && arguments[at + 1] != "--" &&
                   !parse_optional(options, arguments[at + 1])) {
            value = arguments[++at];
        } else {
            value.reset();  // no value: --progress is the error
        }
    }
    return value == "jsonl";
}

const std::vector<std::string>& command_names() {
    static const std::vector<std::string> names{"compare", "devices", "bitrate", "bdrate", "saved",  "report",
                                                "target",  "diff",    "align",   "stills", "inspect", "describe",
                                                "settings"};
    return names;
}

CommandFacts command_facts(const std::string& command) {
    Arguments parsed;  // what a parser would keep: not used
    const Parser parser = command_parser(command, parsed);
    CommandFacts facts;
    facts.name = command;
    for (const Action& action : parser.actions) {
        ArgumentFacts argument;
        argument.positional = action.option_strings.empty();
        argument.names = argument.positional ? std::vector<std::string>{action.metavar} : action.option_strings;
        argument.takes_value = !argument.positional && action.nargs == Nargs::one;
        argument.many = action.nargs == Nargs::one_or_more;
        argument.required = action.required;
        argument.hidden = action.hidden;
        argument.repeatable = action.repeatable;
        if (argument.takes_value) {
            // The words it takes, as the parser says them when given one it does not: "argument --stat: invalid
            // choice: '\x01' (choose from score, median, ...)". Its other refusals (not a number) say none.
            try {
                (void)parse_arguments({command, action.option_strings.front(), "\x01"});
            } catch (const std::exception& error) {
                const std::string message = error.what();
                const std::size_t from = message.find("invalid choice: ");
                const std::size_t list = message.find("(choose from ", from);
                const std::size_t end = message.rfind(')');
                if (from != std::string::npos && list != std::string::npos && end != std::string::npos && end > list) {
                    const std::string words = message.substr(list + 13, end - list - 13);
                    for (std::size_t at = 0;;) {
                        const std::size_t comma = words.find(", ", at);
                        argument.choices.push_back(words.substr(at, comma == std::string::npos ? comma : comma - at));
                        if (comma == std::string::npos) {
                            break;
                        }
                        at = comma + 2;
                    }
                }
            }
        }
        facts.arguments.push_back(std::move(argument));
    }
    facts.exclusive = parser.exclusive;
    facts.one_required = parser.one_required;
    facts.help = parse_arguments({command, "--help"}).print_and_exit.value_or("");
    return facts;
}

}  // namespace vml::cli

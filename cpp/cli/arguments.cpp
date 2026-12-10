#include "arguments.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <regex>
#include <string_view>

#include "argument_parser.h"
#include "argument_texts.h"
#include "exit_codes.h"
#include "file_names.h"
#include "rules.h"
#include "vml/append.h"
#include "vml/crop_detect.h"
#include "vml/device.h"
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
using argparse::Printed;
using argparse::last_value;
using argparse::parse_known;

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
    for (const std::string& part : comma_parts(text)) {
        const std::string key = ascii_lower(part);
        if (std::find(named.begin(), named.end(), key) == named.end()) {
            named.push_back(key);
            if (find_metric(key) == nullptr) {
                unknown += (unknown.empty() ? "" : ", ") + key;
            }
        }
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

// The conditions of a --segments value ("vmaf<90", "ssimulacra2<70"), each
// naming a metric.
std::vector<WeakCondition> weak_conditions(const std::vector<std::string>& parts) {
    std::vector<WeakCondition> conditions;
    for (const std::string& part : parts) {
        std::optional<WeakCondition> condition = parse_weak_condition(ascii_lower(part));
        if (!condition) {
            throw ArgumentError{"invalid condition " + python_string_repr(ascii_lower(part)) +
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
void read_segments(const std::string& value, OutputArguments& parsed) {
    std::optional<std::string> source;
    std::vector<std::string> conditions;
    for (const std::string& part : comma_parts(value)) {
        const std::string lower = ascii_lower(part);
        if (lower == "saved" || lower.starts_with("profile:") || lower.starts_with("preset:")) {
            if (source) {
                throw ArgumentError{"give one of saved, profile:NAME and preset:KEY, not " + *source + " and " + part};
            }
            source = part;
        } else {
            conditions.push_back(part);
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

// A resolution test's width and scaling algorithm (--resolution-test): "1280" or "1280:lanczos";
// none written: empty, for --scaler's (finish_compare).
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
// for one given without its own, and each test once, in the order given. And
// --name's template, whose fields --batch widens.
void finish_compare(CompareArguments& parsed) {
    std::vector<std::pair<int, std::string>> tests;
    for (auto [width, scaler] : parsed.resolution_tests) {
        std::pair test{width, scaler.empty() ? parsed.scaler : scaler};
        if (std::ranges::count(tests, test) == 0) {
            tests.push_back(std::move(test));
        }
    }
    parsed.resolution_tests = std::move(tests);
    if (parsed.name) {
        if (const std::optional<std::string> wrong = name_template_error(*parsed.name, parsed.batch.has_value())) {
            throw ArgumentError{"argument --name: " + *wrong};
        }
    }
}

// --frames: FIRST-LAST, whole frame numbers counted from 0, LAST included;
// no LAST: to the videos' end. As a range: the first frame and the one past
// the last (0: to the end).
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
// (even_crop_edge), with a note in `notes` when one was odd. The option given
// again takes the place of the one before it, and so does its note.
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
    const std::string note = "note: " + option + " ";
    std::erase_if(notes, [&note](const std::string& earlier) { return earlier.starts_with(note); });
    if (rounded) {
        notes.push_back(note + crop_edges_text(*edges) + " is cut as " + crop_edges_text(even) +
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

// What is said of `value`, which is none of `choices`.
std::string wrong_word(const std::string& value, const std::vector<std::string>& choices) {
    return "invalid choice: " + python_string_repr(value) + " (choose from " + join(choices, ", ") + ")";
}

// `words`, then `more`.
std::vector<std::string> and_word(std::vector<std::string> words, std::string_view more) {
    words.emplace_back(more);
    return words;
}

// Words, each with the value it stands for.
template <class Value>
using WordValues = std::vector<std::pair<std::string, Value>>;

// The command line's words of a list of choices, in its order.
template <class Value, std::size_t count>
std::vector<std::string> words_of(const std::array<Choice<Value>, count>& choices) {
    std::vector<std::string> words;
    for (const Choice<Value>& option : choices) {
        words.emplace_back(option.word);
    }
    return words;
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

std::vector<std::string> vship_words() {
    std::vector<std::string> words;
    for (const VshipBuild build : vship_builds) {
        words.emplace_back(vship_build_value(build));
    }
    return words;
}

// --gpu-decode's words: auto, then the makers.
std::vector<std::string> gpu_decode_words() {
    std::vector<std::string> words = gpu_maker_words();
    words.insert(words.begin(), "auto");
    return words;
}

// --------------------------------------------------------------- the options
//
// A new option is a line in its command's parser made by one of these, the
// field it fills (arguments.h), its text in the command's usage and help
// (argument_texts.cpp; describe_test holds the two together) and in
// docs/USER_GUIDE.md, and what else it needs or excludes: the parser's
// `exclusive` or `one_required`, or a rule (rules.cpp). One of compare's whose
// help says "default: the app's" is in options_from_settings too, and one that
// writes a FILE in output_files: describe_test names those left out.

// An option with a value, which `read` converts and keeps; what it refuses is
// said with the option's name, as argparse reports a type's error.
Action option(std::vector<std::string> names, std::function<void(const std::string&)> read) {
    Action action;
    action.names = std::move(names);
    action.take = [name = action.name(), read = std::move(read)](const std::vector<std::string>& values) {
        try {
            read(values.front());
        } catch (const ArgumentError& error) {
            throw ArgumentError{"argument " + name + ": " + error.message};
        }
    };
    return action;
}

// An option whose value is kept as `read` gives it.
template <class Read, class Field>
Action typed(std::vector<std::string> names, Read read, Field& field) {
    return option(std::move(names), [read, &field](const std::string& value) { field = read(value); });
}
// Two such ways: a whole number in `range`, and one from 1 to `most`.
auto within(IntRange range) {
    return [range](const std::string& value) { return int_in(value, range); };
}
auto up_to(int most) {
    return [most](const std::string& value) { return int_up_to(value, most); };
}

// An option that takes any text.
template <class Field>
Action text(std::vector<std::string> names, Field& field) {
    return option(std::move(names), [&field](const std::string& value) { field = value; });
}

// An option that may be given more than once, and keeps each text.
Action texts(std::vector<std::string> names, std::vector<std::string>& field) {
    Action action = option(std::move(names), [&field](const std::string& value) { field.push_back(value); });
    action.repeatable = true;
    return action;
}

// An option that takes one of the words of `taken`, and keeps the value the
// word stands for. `old`: words it took before, still taken and named nowhere.
template <class Value, class Field>
Action words(std::vector<std::string> names, const WordValues<Value>& taken, Field& field,
             const WordValues<Value>& old = {}) {
    std::vector<std::string> choices;
    for (const auto& [word, value] : taken) {
        choices.push_back(word);
    }
    WordValues<Value> all = taken;
    append(all, old);
    Action action = option(std::move(names), [all, choices, &field](const std::string& given) {
        const auto found = std::ranges::find(all, given, &std::pair<std::string, Value>::first);
        if (found == all.end()) {
            throw ArgumentError{wrong_word(given, choices)};
        }
        field = found->second;
    });
    action.choices = std::move(choices);
    return action;
}

// An option that takes one of `choices` and keeps the word itself.
template <class Field>
Action words(std::vector<std::string> names, const std::vector<std::string>& choices, Field& field) {
    WordValues<std::string> taken;
    for (const std::string& word : choices) {
        taken.emplace_back(word, word);
    }
    return words(std::move(names), taken, field);
}

// A setting's on or off.
template <class Field>
Action on_off(std::vector<std::string> names, Field& field, const WordValues<bool>& old = {}) {
    return words(std::move(names), WordValues<bool>{{"on", true}, {"off", false}}, field, old);
}

// Where a metric is calculated, or VVC decoded.
Action gpu_or_cpu(std::vector<std::string> names, std::optional<Device>& field) {
    return words(std::move(names), WordValues<Device>{{"gpu", Device::gpu}, {"cpu", Device::cpu}}, field);
}

// How black bars are handled: every way but manual, which a crop given
// (--source-crop, --test-crop) makes.
Action black_bars_option(CropMode& field) {
    WordValues<CropMode> taken;
    for (const Choice<CropMode>& mode : crop_mode_choices) {
        if (mode.value != CropMode::manual) {
            taken.emplace_back(mode.word, mode.value);
        }
    }
    return words({"--black-bars"}, taken, field);
}

Action flag(std::vector<std::string> names, bool& field) {
    Action action;
    action.names = std::move(names);
    action.nargs = Nargs::none;
    action.take = [&field](const std::vector<std::string>&) { field = true; };
    return action;
}

// An option that prints `printed` in place of running.
Action print_text(std::vector<std::string> names, const std::string& printed) {
    Action action;
    action.names = std::move(names);
    action.nargs = Nargs::none;
    action.take = [printed](const std::vector<std::string>&) { throw Printed{printed}; };
    return action;
}

// A positional of one value.
Action positional(const std::string& name, std::function<void(const std::string&)> read) {
    Action action;
    action.names = {name};
    action.positional = true;
    action.required = true;
    action.take = [read = std::move(read)](const std::vector<std::string>& values) { read(values.front()); };
    return action;
}

template <class Field>
Action positional_text(const std::string& name, Field& field) {
    return positional(name, [&field](const std::string& value) { field = value; });
}

// A positional of one value or more.
Action positional_texts(const std::string& name, std::vector<std::string>& field) {
    Action action = positional(name, nullptr);
    action.nargs = Nargs::one_or_more;
    action.take = [&field](const std::vector<std::string>& values) { field = values; };
    return action;
}

// What a command does (saved's, settings'): one of `choices`, which name it in the help.
Action positional_action(const std::vector<std::string>& choices, std::string& field) {
    Action action = positional("{" + join(choices, ",") + "}", [choices, &field](const std::string& value) {
        if (std::ranges::find(choices, value) == choices.end()) {
            throw ArgumentError{wrong_word(value, choices)};
        }
        field = value;
    });
    action.choices = choices;
    return action;
}

// `action`, not given or given.
Action optional(Action action) {
    action.required = false;
    return action;
}
Action required(Action action) {
    action.required = true;
    return action;
}

// The options that choose the settings (--settings, --no-settings) and, with
// `cache`, the saved scores (--cache-dir, --no-save, --no-cache), added to
// `parser`, keeping what they read in `profile`.
void add_profile_options(Parser& parser, ProfileArguments& profile, bool cache) {
    append(parser.actions, std::vector{text({"--settings"}, profile.settings_file),
                                       flag({"--no-settings"}, profile.no_settings)});
    parser.exclusive.emplace_back("--settings", "--no-settings");
    if (cache) {
        append(parser.actions,
               std::vector{text({"--cache-dir"}, profile.cache_dir), flag({"--no-save"}, profile.no_save),
                           flag({"--no-cache"}, profile.no_cache)});
        parser.exclusive.emplace_back("--no-save", "--no-cache");
        parser.exclusive.emplace_back("--cache-dir", "--no-cache");
    }
}

// --segments and the options that shape the segments, and with `files` those
// that write them, added to `parser`.
void add_segment_options(Parser& parser, OutputArguments& parsed, bool files) {
    append(parser.actions,
           std::vector{
               option({"--segments"}, [&parsed](const std::string& value) { read_segments(value, parsed); }),
               flag({"--segments-all"}, parsed.segments_all),
               flag({"--segments-any"}, parsed.segments_any),
               typed({"--segment-min-frames"}, up_to(std::numeric_limits<int>::max()), parsed.segment_min_frames),
               typed({"--segment-merge-frames"}, int_from_zero, parsed.segment_merge_frames),
           });
    parser.exclusive.emplace_back("--segments-all", "--segments-any");
    if (files) {
        append(parser.actions, std::vector{text({"--segments-dir"}, parsed.segments_dir),
                                           text({"--segments-report"}, parsed.segments_report)});
    }
}

// --stills and the options that pick them, added to `parser`.
void add_stills_options(Parser& parser, OutputArguments& parsed) {
    append(parser.actions, std::vector{text({"--stills"}, parsed.stills),
                                       words({"--stills-from"}, {"worst", "segments"}, parsed.stills_from),
                                       typed({"--stills-count"}, up_to(100), parsed.stills_count)});
}

// --worst: how many of each metric's worst dips the tables list.
Action worst_option(OutputArguments& parsed) {
    return typed({"--worst"}, up_to(1000), parsed.worst);
}

// The rules of a --require value, added to those of the ones before it.
void read_require(const std::string& value, std::vector<GateRule>& rules) {
    try {
        append(rules, read_gate_rules(value));
    } catch (const std::invalid_argument& error) {
        throw ArgumentError{error.what()};
    }
}

// --parallel: no longer used (the CPU's metrics run one video at a time),
// still taken so scripts that give it keep working: compare says it is
// ignored. Not in the usage or the help.
int any_int(const std::string& value) {
    const std::optional<long long> number = python_int(value);
    if (!number) {
        throw ArgumentError{"invalid int value: " + python_string_repr(value)};
    }
    return static_cast<int>(
        std::clamp<long long>(*number, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}

// ------------------------------------------------------- the commands' parsers

// What each command reads is kept in `parsed`, its arguments (arguments.h).

Parser compare_parser(CompareArguments& parsed) {
    Parser parser;
    parser.actions = {
        // Required unless --batch or --list gives them: checked once read (rules.h).
        optional(positional_text("REFERENCE", parsed.reference)),
        optional(positional_texts("TEST", parsed.tests)),
        typed({"-m", "--metrics"}, metric_list, parsed.metrics),
        text({"--model"}, parsed.model),
        words({"--model-v1"}, model_words(v1_model_choices()), parsed.model_v1),
        words({"--model-hdr"}, model_words(hdr_model_choices()), parsed.model_hdr),
        black_bars_option(parsed.black_bars),
        option({"--source-crop"},
               [&parsed](const std::string& value) {
                   parsed.source_crop = crop_edges("--source-crop", value, parsed.notes);
               }),
        // Frames, exactly; or a time, roughly, lined up by content around it (lead_value).
        option({"--source-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.source_lead, parsed.source_lead_near); }),
        option({"--test-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.test_lead, parsed.test_lead_near); }),
        option({"--test-crop"},
               [&parsed](const std::string& value) {
                   parsed.test_crop = crop_edges("--test-crop", value, parsed.notes);
               }),
        words({"--scale-to"}, and_word(words_of(scale_direction_choices), scale_both_word), parsed.scale_to),
        words({"--scaler"}, std::vector<std::string>(scalers.begin(), scalers.end()), parsed.scaler),
        on_off({"--align"}, parsed.align, {{"auto", true}}),
        on_off({"--align-whole-video"}, parsed.align_whole_video),
        typed({"--duration"}, duration_ms, parsed.duration_ms),
        typed({"--range"}, time_range_ms, parsed.range_ms),
        typed({"--frames"}, frame_span, parsed.frames),
        [&parsed] {
            Action test = option({"--resolution-test"}, [&parsed](const std::string& value) {
                parsed.resolution_tests.push_back(resolution_test(value));
            });
            test.repeatable = true;
            return test;
        }(),
        words({"--colour", "--color"}, {"pq-bt2020", "hlg-bt2020", "bt709"}, parsed.colour),
        words({"--film-grain"}, and_word(words_of(film_grain_choices), film_grain_both_word), parsed.film_grain),
        typed({"--fps"}, frame_rate, parsed.fps),
        typed({"--size"}, picture_size, parsed.size),
        typed({"--pix-fmt"}, pixel_format, parsed.pix_fmt),
        texts({"--cvvdp-display"}, parsed.cvvdp_displays),
        flag({"--cvvdp-fill"}, parsed.cvvdp_fill),
        typed({"--subsample"}, within(subsample_range), parsed.subsample),
        typed({"--threads"}, within(threads_range), parsed.threads),
        gpu_or_cpu({"--vmaf-on"}, parsed.vmaf_on),
        gpu_or_cpu({"--cambi-on"}, parsed.cambi_on),
        gpu_or_cpu({"--ciede2000-on"}, parsed.ciede2000_on),
        gpu_or_cpu({"--ms-ssim-on"}, parsed.ms_ssim_on),
        words({"--vship"}, vship_words(), parsed.vship),
        words({"--vship-pass"}, WordValues<bool>{{"one", true}, {"each", false}}, parsed.vship_one_pass),
        on_off({"--more-gpu-at-once"}, parsed.more_gpu_at_once),
        flag({"--cpu"}, parsed.cpu),
        flag({"--no-gpu-decode"}, parsed.no_gpu_decode),
        words({"--gpu-decode"}, gpu_decode_words(), parsed.gpu_decode),
        gpu_or_cpu({"--vvc-decoder"}, parsed.vvc_decoder),
        text({"--gpu"}, parsed.gpu),
        [&parsed] {
            Action parallel = typed({"--parallel"}, any_int, parsed.parallel);
            parallel.hidden = true;
            return parallel;
        }(),
        on_off({"--frame-counts"}, parsed.frame_counts, {{"check", true}, {"skip", false}}),
        flag({"--recalculate"}, parsed.recalculate),
        on_off({"--test-remuxes"}, parsed.test_remuxes),
        on_off({"--bitrate-stats"}, parsed.bitrate_stats),
        flag({"--difference"}, parsed.difference),
        text({"--csv"}, parsed.csv),
        text({"--json"}, parsed.json_path),
        text({"--frames-json"}, parsed.frames_json),
        text({"--score-summary"}, parsed.score_summary),
        text({"--batch"}, parsed.batch),
        text({"--list"}, parsed.list),
        text({"--save-list"}, parsed.save_list),
        text({"--scores-csv"}, parsed.scores_csv),
        worst_option(parsed),
    };
    parser.exclusive = {{"--duration", "--range"},
                        {"--duration", "--frames"},
                        {"--range", "--frames"},
                        {"--no-gpu-decode", "--gpu-decode"}};
    add_segment_options(parser, parsed, true);
    Action require =
        option({"--require"}, [&parsed](const std::string& value) { read_require(value, parsed.require); });
    require.repeatable = true;
    append(parser.actions, std::vector{std::move(require), flag({"--fail-on-segments"}, parsed.fail_on_segments)});
    add_stills_options(parser, parsed);
    append(parser.actions,
           std::vector{
               text({"--run-dir"}, parsed.run_dir),
               text({"--log-file"}, parsed.log_file),
               text({"--name"}, parsed.name),
               flag({"--notify"}, parsed.notify),
               flag({"-q", "--quiet"}, parsed.quiet),
               flag({"-v", "--verbose"}, parsed.verbose),
               words({"--progress"}, {"text", "jsonl"}, parsed.progress),
               typed({"--timeout"}, duration_seconds, parsed.timeout),
               typed({"--video-timeout"}, duration_seconds, parsed.video_timeout),
               flag({"--cancel-on-stdin-eof"}, parsed.cancel_on_stdin_eof),
           });
    parser.exclusive.emplace_back("--batch", "--save-list");
    // The list gives the videos and how they are measured.
    for (const char* name :
         {"-m", "--model", "--model-v1", "--model-hdr", "--black-bars", "--source-crop", "--test-crop", "--scale-to",
          "--scaler", "--resolution-test", "--duration", "--range", "--frames", "--source-lead", "--test-lead",
          "--film-grain", "--cvvdp-display", "--cvvdp-fill", "--subsample", "--batch", "--save-list"}) {
        parser.exclusive.emplace_back("--list", name);
    }
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

Parser bitrate_parser(BitrateArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_texts("VIDEO", parsed.videos),
        typed({"--fps"}, frame_rate, parsed.fps),
        text({"--csv"}, parsed.csv),
        flag({"--no-adjust-start"}, parsed.no_adjust_start),
        flag({"--difference"}, parsed.difference),
        text({"--json"}, parsed.json_path),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

// The output options of saved show and report.
void add_saved_output_options(Parser& parser, OutputArguments& parsed) {
    append(parser.actions,
           std::vector{
               text({"--json"}, parsed.json_path),
               text({"--csv"}, parsed.csv),
               text({"--frames-json"}, parsed.frames_json),
               text({"--score-summary"}, parsed.score_summary),
               text({"--run-dir"}, parsed.run_dir),
               worst_option(parsed),
           });
    add_segment_options(parser, parsed, true);
    add_stills_options(parser, parsed);
    parser.actions.push_back(flag({"-q", "--quiet"}, parsed.quiet));
}

Parser saved_parser(SavedArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_action({"list", "show", "delete", "rebuild", "relocate", "audit"}, parsed.action),
        optional(positional_texts("ITEM", parsed.items)),
        text({"--filter"}, parsed.filter),
        flag({"--dry-run"}, parsed.dry_run),
        words({"--report"}, {"health", "card", "both"}, parsed.report),
        typed({"-m", "--metrics"}, metric_list, parsed.metrics),
    };
    add_saved_output_options(parser, parsed.output);
    add_profile_options(parser, parsed.profile, false);
    parser.actions.push_back(text({"--cache-dir"}, parsed.profile.cache_dir));
    return parser;
}

Parser settings_parser(SettingsArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_action({"export", "profiles", "import"}, parsed.action),
        positional_texts("FILE", parsed.items),
        flag({"--complete"}, parsed.complete),
        flag({"--profiles-only"}, parsed.profiles_only),
        words({"--on-conflict"}, {"replace", "keep-both", "skip"}, parsed.on_conflict),
    };
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

Parser report_parser(SavedArguments& parsed) {
    parsed.action = "report";
    Parser parser;
    parser.actions = {positional_texts("RUNFILE", parsed.items)};
    add_saved_output_options(parser, parsed.output);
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

// One metric's key (--metric).
std::string metric_key(const std::string& text) {
    const std::string key = ascii_lower(python_strip(text));
    if (find_metric(key) == nullptr) {
        throw ArgumentError{"no metric has the key " + python_string_repr(text) +
                            "; choose from: " + metric_keys_text()};
    }
    return key;
}

Parser target_parser(TargetArguments& parsed) {
    Parser parser;
    parser.actions = {
        required(texts({"--scores"}, parsed.scores)),
        required(typed({"--metric"}, metric_key, parsed.metric)),
        required(typed({"--value"}, finite_float, parsed.value)),
        typed({"--by"}, [](const std::string& value) { return ascii_lower(python_strip(value)); }, parsed.by),
        words({"--stat"}, summary_statistics(), parsed.stat),
        text({"--sequence"}, parsed.sequence),
        text({"--json"}, parsed.json_path),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    return parser;
}

// OLD and NEW are `parsed`'s items, in order.
Parser diff_parser(SavedArguments& parsed) {
    parsed.action = "diff";
    const auto add_item = [&parsed](const std::string& value) { parsed.items.push_back(value); };
    Parser parser;
    parser.actions = {positional("OLD", add_item), positional("NEW", add_item)};
    add_segment_options(parser, parsed.output, false);
    append(parser.actions, std::vector{text({"--json"}, parsed.output.json_path),
                                       flag({"-q", "--quiet"}, parsed.output.quiet)});
    // A saved comparison's ID is looked for where saved finds it: the
    // settings' folder, or --cache-dir's.
    add_profile_options(parser, parsed.profile, false);
    parser.actions.push_back(text({"--cache-dir"}, parsed.profile.cache_dir));
    return parser;
}

Parser bdrate_parser(BdrateArguments& parsed) {
    Parser parser;
    parser.actions = {
        required(text({"--anchor"}, parsed.anchor)),
        required(text({"--test"}, parsed.test)),
        typed({"-m", "--metrics"}, metric_list, parsed.metrics),
        text({"--group-by"}, parsed.group_by),
        text({"--json"}, parsed.json_path),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    return parser;
}

Parser align_parser(AlignArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_text("REFERENCE", parsed.reference),
        positional_text("TEST", parsed.test),
        black_bars_option(parsed.black_bars),
        on_off({"--align-whole-video"}, parsed.whole_video),
        option({"--source-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.source_lead, parsed.source_lead_near); }),
        option({"--test-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.test_lead, parsed.test_lead_near); }),
        text({"--json"}, parsed.json_path),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

Parser stills_parser(StillsArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_text("REFERENCE", parsed.reference),
        positional_text("TEST", parsed.test),
        texts({"--at"}, parsed.at),
        text({"--at-file"}, parsed.at_file),
        required(text({"--out"}, parsed.out)),
        on_off({"--align"}, parsed.align, {{"auto", true}}),
        on_off({"--align-whole-video"}, parsed.whole_video),
        typed({"--source-lead"}, lead_frames, parsed.source_lead),
        typed({"--test-lead"}, lead_frames, parsed.test_lead),
        words({"--size"}, {"compared", "native"}, parsed.size),
        black_bars_option(parsed.black_bars),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    parser.one_required.push_back({"--at", "--at-file"});
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

// --out given, but empty: an unset variable in a script.
void finish_stills(const StillsArguments& parsed) {
    if (parsed.out.empty()) {
        throw ArgumentError{"the following arguments are required: --out"};
    }
}

Parser inspect_parser(InspectArguments& parsed) {
    Parser parser;
    parser.actions = {
        positional_texts("VIDEO", parsed.videos),
        typed({"--keyframes"}, within({0, 1000, parsed.keyframes}), parsed.keyframes),
        text({"--json"}, parsed.json_path),
    };
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

Parser describe_parser(DescribeArguments& parsed) {
    Parser parser;
    parser.actions = {text({"--json"}, parsed.json_path)};
    return parser;
}

Parser devices_parser(DevicesArguments& parsed) {
    Parser parser;
    parser.actions = {text({"--json"}, parsed.json_path)};
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

// ------------------------------------------------------------- the commands

// A command of the program. A new one is its row here, its parser above, its
// place in Command and Arguments (arguments.h), its usage, its help and its
// line in the top help (argument_texts.cpp), its exit codes (exit_codes.cpp),
// its rules where it has any (rules.cpp), its place in main.cpp's run_command
// (the macOS build fails without it: -Wswitch) and its part of docs/USER_GUIDE.md.
struct CommandRow {
    std::string name;
    Command command;
    const char* usage;
    const char* sections;  // its help after the usage, less the exit codes
    bool examples;         // whether the help ends with the examples
    Parser (*parser)(Arguments&);  // less its --help, which every command has
    // The options that choose the settings it runs with; none for a command that reads no settings.
    const ProfileArguments* (*profile)(const Arguments&);
    // What is left once everything is read and the rules hold: what options say together, or what is still wrong
    // (ArgumentError). None for most.
    void (*finish)(Arguments&) = nullptr;

    // Its usage, its sections, its exit codes (exit_codes.h), then the examples.
    std::string help_text() const {
        std::string text = std::string(usage) + sections;
        while (text.ends_with('\n')) {
            text.pop_back();
        }
        return text + "\n\n" + exit_codes_help(name) + (examples ? std::string("\n") + argument_texts::examples : "");
    }
};

// The commands, in the order the top help lists them.
const std::vector<CommandRow>& command_rows() {
    using A = Arguments;
    static const std::vector<CommandRow> rows{
        {"compare", Command::compare, compare_usage, compare_sections, true,
         [](A& a) { return compare_parser(a.compare); }, [](const A& a) { return &a.compare.profile; },
         [](A& a) { finish_compare(a.compare); }},
        {"devices", Command::devices, devices_usage, devices_sections, false,
         [](A& a) { return devices_parser(a.devices); }, [](const A& a) { return &a.devices.profile; }},
        {"bitrate", Command::bitrate, bitrate_usage, bitrate_sections, true,
         [](A& a) { return bitrate_parser(a.bitrate); }, [](const A& a) { return &a.bitrate.profile; }},
        {"bdrate", Command::bdrate, bdrate_usage, bdrate_sections, true,
         [](A& a) { return bdrate_parser(a.bdrate); }, nullptr},
        {"saved", Command::saved, saved_usage, saved_sections, true,
         [](A& a) { return saved_parser(a.saved); }, [](const A& a) { return &a.saved.profile; }},
        {"report", Command::report, report_usage, report_sections, true,
         [](A& a) { return report_parser(a.saved); }, [](const A& a) { return &a.saved.profile; }},
        {"target", Command::target, target_usage, target_sections, true,
         [](A& a) { return target_parser(a.target); }, nullptr},
        {"diff", Command::diff, diff_usage, diff_sections, true,
         [](A& a) { return diff_parser(a.saved); }, [](const A& a) { return &a.saved.profile; }},
        {"align", Command::align, align_usage, align_sections, false,
         [](A& a) { return align_parser(a.align); }, [](const A& a) { return &a.align.profile; }},
        {"stills", Command::stills, stills_usage, stills_sections, false,
         [](A& a) { return stills_parser(a.stills); }, [](const A& a) { return &a.stills.profile; },
         [](A& a) { finish_stills(a.stills); }},
        {"inspect", Command::inspect, inspect_usage, inspect_sections, false,
         [](A& a) { return inspect_parser(a.inspect); }, [](const A& a) { return &a.inspect.profile; }},
        {"describe", Command::describe, describe_usage, describe_sections, false,
         [](A& a) { return describe_parser(a.describe); }, nullptr},
        {"settings", Command::settings, settings_usage, settings_sections, true,
         [](A& a) { return settings_parser(a.settings); }, [](const A& a) { return &a.settings.profile; }},
    };
    return rows;
}

// The row of the command called `name`, or none.
const CommandRow* row_named(const std::string& name) {
    const auto found = std::ranges::find(command_rows(), name, &CommandRow::name);
    return found == command_rows().end() ? nullptr : &*found;
}

// `row`'s whole parser, keeping what it reads in `parsed`.
Parser parser_of(const CommandRow& row, Arguments& parsed) {
    Parser parser = row.parser(parsed);
    parser.actions.insert(parser.actions.begin(), print_text({"-h", "--help"}, row.help_text()));
    return parser;
}

// Reads `strings`, those after the command's name, into `parsed` with
// `row`'s parser, then checks the command's rules (rules.h) and finishes it;
// returns the strings that are none of its. Its errors are said with its own
// usage (argparse's error() of the command's parser).
std::vector<std::string> read_command(const CommandRow& row, const std::vector<std::string>& strings,
                                      Arguments& parsed) {
    const Parser parser = parser_of(row, parsed);
    try {
        GivenArguments given;
        std::vector<std::string> extras = parse_known(parser, strings, &given);
        std::string action;  // what the command does (saved's, settings'), which some rules are about
        for (const Action& each : parser.actions) {
            if (each.positional && !each.choices.empty()) {
                action = given.at(each.name()).front();
            }
        }
        if (const std::optional<std::string> broken = broken_rule(row.name, given, action)) {
            throw ArgumentError{*broken};
        }
        if (row.finish != nullptr) {
            row.finish(parsed);
        }
        return extras;
    } catch (const ArgumentError& error) {
        throw UsageError(row.usage, std::string(program) + " " + row.name + ": error: " + error.message);
    }
}

// parse_arguments, its result in `parsed`.
void read_arguments(const std::vector<std::string>& arguments, Arguments& parsed) {
    std::vector<std::string> command_extras;
    Action command = positional("COMMAND", nullptr);
    command.nargs = Nargs::command;
    command.required = false;
    command.take = [&](const std::vector<std::string>& values) {
        const CommandRow* const row = row_named(values.front());
        if (row == nullptr) {
            throw ArgumentError{"argument COMMAND: " + wrong_word(values.front(), command_names())};
        }
        parsed.command = row->command;
        if (row->command == Command::compare) {
            parsed.compare.command_line = arguments;
        }
        command_extras = read_command(*row, {values.begin() + 1, values.end()}, parsed);
    };
    Parser top;
    top.actions = {print_text({"-h", "--help"}, top_help()), print_text({"--version"}, version_text + "\n"),
                   std::move(command)};
    try {
        std::vector<std::string> extras = parse_known(top, arguments);
        append(extras, command_extras);
        if (!extras.empty()) {
            throw ArgumentError{"unrecognized arguments: " + join(extras, " ")};
        }
    } catch (const ArgumentError& error) {
        throw UsageError(top_usage, std::string(program) + ": error: " + error.message);
    } catch (const Printed& printed) {
        parsed.print_and_exit = printed.text;
    }
}

// Whether `arguments` ask compare for --progress jsonl, as its parser reads
// its options, even where they do not parse.
bool progress_jsonl_asked(const std::vector<std::string>& arguments) {
    if (arguments.empty() || arguments.front() != "compare") {
        return false;
    }
    CompareArguments unused;
    return last_value(compare_parser(unused), {arguments.begin() + 1, arguments.end()}, "--progress") == "jsonl";
}

}  // namespace

std::string top_help() {
    return std::string(top_usage) + "\n" + version_text + ": video quality metrics from the command line.\n" +
           top_sections + examples + "\n" + program + " compare --help lists every option.\n";
}

const std::string& version_line() { return version_text; }

Arguments parse_arguments(const std::vector<std::string>& arguments) {
    Arguments parsed;
    try {
        read_arguments(arguments, parsed);
    } catch (UsageError& error) {
        error.progress_jsonl = progress_jsonl_asked(arguments);
        throw;
    }
    return parsed;
}

const std::vector<std::string>& command_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> listed;
        for (const CommandRow& row : command_rows()) {
            listed.push_back(row.name);
        }
        return listed;
    }();
    return names;
}

const ProfileArguments* profile_of(const Arguments& arguments) {
    for (const CommandRow& row : command_rows()) {
        if (row.command == arguments.command) {
            return row.profile != nullptr ? row.profile(arguments) : nullptr;
        }
    }
    return nullptr;  // no command
}

CommandFacts command_facts(const std::string& command) {
    const CommandRow* const row = row_named(command);
    if (row == nullptr) {
        throw std::invalid_argument("no command " + command);
    }
    Arguments parsed;  // what a parser would keep: not used
    const Parser parser = parser_of(*row, parsed);
    CommandFacts facts;
    facts.arguments.assign(parser.actions.begin(), parser.actions.end());
    facts.exclusive = parser.exclusive;
    facts.one_required = parser.one_required;
    facts.help = row->help_text();
    return facts;
}

}  // namespace vml::cli

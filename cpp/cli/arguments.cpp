#include "vml/weak_frames.h"
#include "arguments.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <regex>
#include <string_view>

#include "argument_parser.h"
#include "argument_texts.h"
#include "cli_guide.h"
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
#include "vml/settings.h"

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

// Parses `--metrics` into metric keys in registry order. "all" expands to all
// non-plane metrics except `vmaf_hdr` (which requires PQ HDR10 input and would
// fail on SDR videos).
std::vector<std::string> metric_list(const std::string& text) {
    std::vector<std::string> keys;
    const auto name = ascii_lower(python_strip(text));
    if (auto preset = metric_preset(name)) return *preset;
    if (name == "all") {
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

// Parses a positive integer (> 0) using Python int() rules.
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

// Parses weak-segment threshold conditions (e.g. "vmaf<90", "ssimulacra2<70").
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

// Parses `--segments`: explicit conditions, or "saved" / "profile:NAME" /
// "preset:KEY" with optional override conditions merged by take_saved_segments().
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
    // Require at least one condition when no saved/profile/preset source was named.
    parsed.segments = source && conditions.empty() ? std::vector<WeakCondition>() : weak_conditions(conditions);
}

// Parses a non-negative integer (>= 0) using Python int() rules.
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

// Parses an integer within `range` (matching GUI bounds in option_values.h, e.g. --threads, --subsample).
int int_in(const std::string& text, IntRange range) {
    const long long value = range.min > 0 ? positive_int(text) : int_from_zero(text);
    if (value < range.min || value > range.max) {
        throw ArgumentError{"must be from " + std::to_string(range.min) + " to " + std::to_string(range.max)};
    }
    return static_cast<int>(value);
}

// Parses an integer in [1, `most`].
int int_up_to(const std::string& text, int most) {
    const long long value = positive_int(text);
    if (value > most) {
        throw ArgumentError{"must be from 1 to " + std::to_string(most)};
    }
    return static_cast<int>(value);
}

// Parses seconds or H:MM:SS (e.g. "90", "1:30", "1:01:30") into milliseconds,
// allowing up to 3 fractional decimal digits when `fraction` is true.
std::optional<long long> time_ms(std::string_view text, bool fraction) {
    static const std::regex time(R"re(([0-9]{1,9})(?::([0-9]{2}))?(?::([0-9]{2}))?(?:\.([0-9]{1,3}))?)re");
    const std::string stripped(python_strip(text));
    std::smatch parts;
    if (!std::regex_match(stripped, parts, time) || (parts[4].matched && !fraction)) {
        return std::nullopt;
    }
    long long seconds = 0;  // Safe from overflow: at most 9 digits of hours.
    for (std::size_t part = 1; part <= 3 && parts[part].matched; ++part) {
        const long long value = std::stoll(parts[part].str());
        if (part > 1 && value >= 60) {
            return std::nullopt;
        }
        seconds = seconds * 60 + value;
    }
    std::string decimals = parts[4].str();  // Right-pad to ms ("5" -> "500").
    decimals.resize(3, '0');
    return seconds * 1000 + std::stoll(decimals);
}

// Parses positive whole seconds for `--timeout` and `--video-timeout`.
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

// Parses positive duration in milliseconds for `--duration`.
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

// Parses `--range` ("START-END" in ms; omitted END returns 0 meaning through EOF).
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

// Parses `--resolution-test` ("WIDTH" or "WIDTH:SCALER"); omitted scaler stays
// empty and inherits `--scaler` in finish_compare().
std::pair<int, std::string> resolution_test(const std::string& text) {
    static const std::regex form(R"(\s*(\d{1,5})\s*(?::\s*([a-z]+)\s*)?)");
    std::smatch parts;
    if (!std::regex_match(text, parts, form) || std::stoi(parts[1].str()) == 0 ||
        (parts[2].matched && !is_scaler(parts[2].str()))) {
        // Format valid scaler names as "bicubic, lanczos, bilinear or spline".
        std::string names;
        for (std::size_t index = 0; index < scalers.size(); ++index) {
            names += (index == 0 ? "" : index + 1 == scalers.size() ? " or " : ", ") + std::string(scalers[index]);
        }
        throw ArgumentError{"invalid resolution test: " + python_string_repr(text) +
                            " (WIDTH or WIDTH:SCALER, such as 1280 or 1280:lanczos; SCALER " + names + ")"};
    }
    return {std::stoi(parts[1].str()), parts[2].str()};
}

// Post-parse `compare` finalization: fills omitted resolution-test scalers from
// `--scaler`, deduplicates resolution tests, and validates `--name` template.
void finish_compare(CompareArguments& parsed) {
    if (parsed.plan) {
        if (parsed.csv || parsed.frames_json || parsed.score_summary || parsed.run_dir || parsed.json_path ||
            parsed.segments_dir || parsed.segments_report || parsed.stills || parsed.save_list || parsed.scores_csv ||
            parsed.log_file || parsed.notify || parsed.controls || parsed.rank || parsed.detailed || parsed.benchmark) {
            throw ArgumentError{"--plan cannot write outputs, send notifications or run scoring controls and reports"};
        }
        parsed.profile.no_save = true;
    }
    if ((parsed.controls || parsed.interactive) &&
        (parsed.cancel_on_stdin_eof || parsed.progress == "jsonl" || parsed.json_path == "-" || parsed.quiet)) {
        throw ArgumentError{"keyboard input conflicts with --cancel-on-stdin-eof, --progress jsonl, --json - or --quiet"};
    }
    if ((parsed.rank || parsed.benchmark || parsed.detailed) && parsed.json_path == "-") {
        throw ArgumentError{"text reports cannot share stdout with --json -"};
    }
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

// Parses `--frames` ("FIRST-LAST", 0-based inclusive) into half-open [first, end)
// (0 for `end` when LAST is omitted, meaning through EOF).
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

// Parses a non-negative integer frame lead (`--source-lead`, `--test-lead`).
long long lead_frames(const std::string& text) {
    static const std::regex form(R"(\s*(\d{1,12})\s*)");
    std::smatch parts;
    if (!std::regex_match(text, parts, form)) {
        throw ArgumentError{"invalid start offset: " + python_string_repr(text) +
                            " (the frames passed over at the video's start, from 0)"};
    }
    return std::stoll(parts[1].str());
}

// Parses `--source-lead` / `--test-lead` as either exact frames (integer) or
// an approximate time in seconds (> 0, containing ':', '.', or ',').
void lead_value(const std::string& text, std::optional<long long>& frames, std::optional<double>& near) {
    if (text.find_first_of(":.,") == std::string::npos) {
        frames = lead_frames(text);
        near.reset();
        return;
    }
    const std::optional<long long> ms = time_ms(text, true);
    if (!ms || *ms <= 0) {
        throw ArgumentError{"invalid start offset: " + python_string_repr(text) +
                            " (frames, a whole number; or a time above 0, as 8:00 or 480.0)"};
    }
    near = static_cast<double>(*ms) / 1000.0;
    frames.reset();
}

// Parses manual crop edges (`TOP:BOTTOM:LEFT:RIGHT`), rounding odd edges up to
// even (matching even_crop_edge) and recording a note in `notes` (replacing any
// earlier note for the same option).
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
                        ": 4:2:0 video keeps its color in pairs of lines");
    }
    return even;
}

// Parses `--fps` as a positive finite float or integer ratio ("24000/1001", "23.976").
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

// Parses `--size` ("WxH") into normalized FFmpeg `-video_size` form.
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

// Validates `--pix-fmt` (FFmpeg lowercase alphanumeric + underscore format name).
std::string pixel_format(const std::string& text) {
    static const std::regex name("[0-9a-z_]+");
    if (!std::regex_match(text, name)) {
        throw ArgumentError{"invalid parse value: " + python_string_repr(text)};
    }
    return text;
}

// Formats argparse-style invalid choice error message.
std::string wrong_word(const std::string& value, const std::vector<std::string>& choices) {
    return "invalid choice: " + python_string_repr(value) + " (choose from " + join(choices, ", ") + ")";
}

// Appends `more` to `words` by value.
std::vector<std::string> and_word(std::vector<std::string> words, std::string_view more) {
    words.emplace_back(more);
    return words;
}

// Mapping from CLI keyword strings to typed values.
template <class Value>
using WordValues = std::vector<std::pair<std::string, Value>>;

// Extracts CLI keyword strings from a Choice array in order.
template <class Value, std::size_t count>
std::vector<std::string> words_of(const std::array<Choice<Value>, count>& choices) {
    std::vector<std::string> words;
    for (const Choice<Value>& option : choices) {
        words.emplace_back(option.word);
    }
    return words;
}

// Extracts CLI keywords ("auto" plus bundled model IDs) for `--model-v1` / `--model-hdr`.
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

// Valid `--gpu-decode` values: "auto" followed by GPU vendor names.
std::vector<std::string> gpu_decode_words() {
    std::vector<std::string> words = gpu_maker_words();
    words.insert(words.begin(), "auto");
    return words;
}

// --------------------------------------------------------------- the options
//
// Checklist for adding a new CLI option:
// 1. Add its field in arguments.h and wire it into its parser below.
// 2. Document it in argument_texts.cpp (verified against parser by describe_test)
//    and docs/CLI.md / docs/USER_GUIDE.md.
// 3. Add any conflicts/dependencies to `exclusive`, `one_required`, or rules.cpp.
// 4. For `compare` options defaulting to Settings, add to options_from_settings();
//    for file-writing options, add to output_files() (describe_test checks both).

// Builds a single-value option action that prefixes ArgumentErrors with the flag name.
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

// Builds a single-value option that stores `read(value)` directly into `field`.
template <class Read, class Field>
Action typed(std::vector<std::string> names, Read read, Field& field) {
    return option(std::move(names), [read, &field](const std::string& value) { field = read(value); });
}
// Range validator factories for typed().
auto within(IntRange range) {
    return [range](const std::string& value) { return int_in(value, range); };
}
auto up_to(int most) {
    return [most](const std::string& value) { return int_up_to(value, most); };
}

// Builds a single-value option storing a raw string into `field`.
template <class Field>
Action text(std::vector<std::string> names, Field& field) {
    return option(std::move(names), [&field](const std::string& value) { field = value; });
}

// Builds a repeatable option that appends each occurrence to `field`.
Action texts(std::vector<std::string> names, std::vector<std::string>& field) {
    Action action = option(std::move(names), [&field](const std::string& value) { field.push_back(value); });
    action.repeatable = true;
    return action;
}

// Builds an enum option mapping keywords in `taken` to values (with optional
// undocumented legacy aliases in `old`).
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

// Builds a keyword option storing the matched choice string itself.
template <class Field>
Action words(std::vector<std::string> names, const std::vector<std::string>& choices, Field& field) {
    WordValues<std::string> taken;
    for (const std::string& word : choices) {
        taken.emplace_back(word, word);
    }
    return words(std::move(names), taken, field);
}

// Builds an on/off boolean option (with optional legacy aliases in `old`).
template <class Field>
Action on_off(std::vector<std::string> names, Field& field, const WordValues<bool>& old = {}) {
    return words(std::move(names), WordValues<bool>{{"on", true}, {"off", false}}, field, old);
}

// Builds a `gpu`/`cpu` device selection option.
Action gpu_or_cpu(std::vector<std::string> names, std::optional<Device>& field) {
    return words(std::move(names), WordValues<Device>{{"gpu", Device::gpu}, {"cpu", Device::cpu}}, field);
}

// Builds each metric's device option (`--vmaf-on`, `--cambi-on` ...), which takes the devices that metric can have.
std::vector<Action> device_options(std::map<std::string_view, MetricDevice>& metrics_on) {
    std::vector<Action> options;
    for (const std::string_view key : metrics_with_a_device()) {
        std::vector<std::string> choices;
        for (const MetricDevice device : devices_of_metric(key)) {
            choices.emplace_back(metric_device_word(device));
        }
        Action action = option({device_option(key)}, [key, choices, &metrics_on](const std::string& given) {
            if (std::ranges::find(choices, given) == choices.end()) {
                throw ArgumentError{wrong_word(given, choices)};
            }
            metrics_on[key] = *metric_device_named(given);
        });
        action.choices = std::move(choices);
        options.push_back(std::move(action));
    }
    return options;
}

// Builds `--black-bars` accepting all CropModes except manual (set by --source-crop / --test-crop).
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

// Build the text only when the parser reaches --help or --version.
Action print_text(std::vector<std::string> names, auto text) {
    Action action;
    action.names = std::move(names);
    action.nargs = Nargs::none;
    action.take = [text](const std::vector<std::string>&) { throw Printed{text()}; };
    return action;
}

// Builds a required single-value positional argument.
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

// Builds a required one-or-more positional argument list.
Action positional_texts(const std::string& name, std::vector<std::string>& field) {
    Action action = positional(name, nullptr);
    action.nargs = Nargs::one_or_more;
    action.take = [&field](const std::vector<std::string>& values) { field = values; };
    return action;
}

// Builds a sub-action positional (e.g. `{list,show,...}` for `saved`/`settings`).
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

// Marks an action optional or required.
Action optional(Action action) {
    action.required = false;
    return action;
}
Action required(Action action) {
    action.required = true;
    return action;
}

// Registers `--settings`/`--no-settings` and (when `cache` is true) cache flags on `parser`.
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

// Registers `--segments` options (and file export flags when `files` is true) on `parser`.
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

// Registers `--stills`, `--stills-from`, and `--stills-count` on `parser`.
void add_stills_options(Parser& parser, OutputArguments& parsed) {
    append(parser.actions, std::vector{text({"--stills"}, parsed.stills),
                                       words({"--stills-from"}, {"worst", "segments"}, parsed.stills_from),
                                       typed({"--stills-count"}, up_to(100), parsed.stills_count)});
}

// Builds `--worst` (1..1000 worst dips per metric).
Action worst_option(OutputArguments& parsed) {
    return typed({"--worst"}, up_to(1000), parsed.worst);
}

// Appends parsed `--require` gate rules to `rules`.
void read_require(const std::string& value, std::vector<GateRule>& rules) {
    try {
        append(rules, read_gate_rules(value));
    } catch (const std::invalid_argument& error) {
        throw ArgumentError{error.what()};
    }
}

// Parses any integer for the deprecated hidden `--parallel` flag (accepted and
// ignored with a note so legacy scripts continue to run).
int any_int(const std::string& value) {
    const std::optional<long long> number = python_int(value);
    if (!number) {
        throw ArgumentError{"invalid int value: " + python_string_repr(value)};
    }
    return static_cast<int>(
        std::clamp<long long>(*number, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}

// ------------------------------------------------------- subcommand parsers

Parser compare_parser(CompareArguments& parsed) {
    Parser parser;
    parser.actions = {
        // Required unless `--batch` or `--list` is given (enforced in rules.cpp).
        optional(positional_text("REFERENCE", parsed.reference)),
        optional(positional_texts("TEST", parsed.tests)),
        option({"-m", "--metrics"}, [&parsed](const std::string& value) {
            if (ascii_lower(python_strip(value)) == "select") {
                parsed.interactive = true;
                parsed.metrics.reset();
            } else {
                parsed.metrics = metric_list(value);
            }
        }),
        flag({"--interactive"}, parsed.interactive),
        flag({"--plan"}, parsed.plan),
        flag({"--controls"}, parsed.controls),
        flag({"--benchmark"}, parsed.benchmark),
        flag({"--rank"}, parsed.rank),
        flag({"--detailed"}, parsed.detailed),
        text({"--model"}, parsed.model),
        words({"--model-v1"}, model_words(v1_model_choices()), parsed.model_v1),
        words({"--model-hdr"}, model_words(hdr_model_choices()), parsed.model_hdr),
        black_bars_option(parsed.black_bars),
        option({"--source-crop"},
               [&parsed](const std::string& value) {
                   parsed.source_crop = crop_edges("--source-crop", value, parsed.notes);
               }),
        // Exact frame offset or approximate time for content-alignment search (lead_value).
        // `--source-lead` / `--test-lead` are legacy aliases kept for backwards compatibility.
        option({"--source-offset", "--source-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.source_lead, parsed.source_lead_near); }),
        option({"--test-offset", "--test-lead"},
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
    };
    append(parser.actions, device_options(parsed.metrics_on));
    append(parser.actions, std::vector<Action>{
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
    });
    parser.exclusive = {{"--duration", "--range"},
                        {"--duration", "--frames"},
                        {"--range", "--frames"},
                        {"--no-gpu-decode", "--gpu-decode"}};
    add_segment_options(parser, parsed, true);
    Action require =
        option({"--require"}, [&parsed](const std::string& value) { read_require(value, parsed.require); });
    require.repeatable = true;
    append(parser.actions, std::vector{std::move(require), flag({"--fail-on-segments"}, parsed.fail_on_segments),
                                       flag({"--require-evaluated"}, parsed.require_evaluated)});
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
    parser.exclusive.emplace_back("--list", "--interactive");
    // `--list` supplies all measurement options, so reject conflicting CLI overrides.
    for (const char* name :
         {"-m", "--model", "--model-v1", "--model-hdr", "--black-bars", "--source-crop", "--test-crop", "--scale-to",
          "--scaler", "--resolution-test", "--duration", "--range", "--frames", "--source-offset", "--test-offset",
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

// Shared output flags for `saved show` and `report`.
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

// Parses a finite float using Python float() rules.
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

// Validates a single registered metric key (`--metric`).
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

// Stores OLD and NEW in `parsed.items` in order.
Parser diff_parser(SavedArguments& parsed) {
    parsed.action = "diff";
    const auto add_item = [&parsed](const std::string& value) { parsed.items.push_back(value); };
    Parser parser;
    parser.actions = {positional("OLD", add_item), positional("NEW", add_item)};
    add_segment_options(parser, parsed.output, false);
    append(parser.actions, std::vector{text({"--json"}, parsed.output.json_path),
                                       flag({"-q", "--quiet"}, parsed.output.quiet)});
    // Saved comparison IDs resolve against settings' cache folder or `--cache-dir`.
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
        option({"--source-offset", "--source-lead"},
               [&parsed](const std::string& value) { lead_value(value, parsed.source_lead, parsed.source_lead_near); }),
        option({"--test-offset", "--test-lead"},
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
        typed({"--source-offset", "--source-lead"}, lead_frames, parsed.source_lead),
        typed({"--test-offset", "--test-lead"}, lead_frames, parsed.test_lead),
        words({"--size"}, {"compared", "native"}, parsed.size),
        black_bars_option(parsed.black_bars),
        flag({"-q", "--quiet"}, parsed.quiet),
    };
    parser.one_required.push_back({"--at", "--at-file"});
    add_profile_options(parser, parsed.profile, true);
    return parser;
}

// Reject empty `--out ""` (common when a shell variable is unset).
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
    parser.actions = {text({"--json"}, parsed.json_path), flag({"--diagnose"}, parsed.diagnose)};
    add_profile_options(parser, parsed.profile, false);
    return parser;
}

// ------------------------------------------------------------- the commands

// Subcommand registry row. Adding a new subcommand requires: a row here,
// parser above, Command/Arguments entry in arguments.h, help text in
// argument_texts.cpp, exit codes in exit_codes.cpp, any rules in rules.cpp,
// dispatch in main.cpp (-Wswitch enforces exhaustiveness), and docs/CLI.md.
struct CommandRow {
    std::string name;
    Command command;
    const char* usage;
    const char* sections;          // Help body after usage, excluding exit codes.
    bool examples;                 // Append shared examples block at the end of --help.
    Parser (*parser)(Arguments&);  // Subcommand parser (without -h/--help, added by parser_of()).
    // Accessor for the command's ProfileArguments (nullptr if command ignores settings).
    const ProfileArguments* (*profile)(const Arguments&);
    // Optional post-rule finalizer (cross-option normalization/validation; may throw ArgumentError).
    void (*finish)(Arguments&) = nullptr;

    // Only help, introspection and usage errors need rendered text. Normal
    // invocations avoid materializing all the help or building a second parser.
    std::string render(std::string_view input, const Parser& declared, const Arguments& defaults) const {
        std::string out;
        auto lookup = [&](const std::string& spelling) -> const Action& {
            for (const auto& action : declared.actions) {
                if (!action.positional && !action.hidden &&
                    std::ranges::find(action.names, spelling) != action.names.end()) return action;
            }
            throw std::logic_error("Undeclared option in " + name + " help: " + spelling);
        };
        auto option = [&](const std::string& spelling) {
            const auto& action = lookup(spelling);
            if (action.choices.empty()) throw std::logic_error("Missing choices for " + spelling);
            return spelling + " {" + join(action.choices, ",") + "}";
        };
        // Read the factory values once, and only when rendering a settings default.
        auto factory = []() -> const Settings& {
            static const Settings settings = Settings::defaults();
            return settings;
        };
        auto toggle = [](bool enabled) { return enabled ? "on" : "off"; };
        while (!input.empty()) {
            const auto pos = input.find('@');
            out += input.substr(0, pos);
            if (pos == std::string_view::npos) break;
            input.remove_prefix(pos + 1);
            const auto end = input.find('@');
            if (end == std::string_view::npos) throw std::logic_error("Unclosed help placeholder");
            const std::string field(input.substr(0, end));
            input.remove_prefix(end + 1);
            if (field.starts_with("names:")) {
                // Start with the documented spelling, even for an alias such as --color.
                const auto first = field.substr(6);
                out += first;
                for (const auto& alias : lookup(first).names) if (alias != first) out += ", " + alias;
            } else if (field.starts_with("choices:")) out += "{" + join(lookup(field.substr(8)).choices, ",") + "}";
            else if (field.starts_with("use:")) out += lookup(field.substr(4)).names.front();
            else if (field == "saved-output") out += render(saved_output_help, declared, defaults);
            else if (field == "segment-rules") out += render(segment_rules_help, declared, defaults);
            else if (field == "step") out += std::to_string(defaults.compare.subsample);
            else if (field == "keyframes") out += std::to_string(defaults.inspect.keyframes);
            else if (field == "crop") {
                const auto mode = command == Command::align ? defaults.align.black_bars :
                                  command == Command::stills ? defaults.stills.black_bars : defaults.compare.black_bars;
                out += crop_mode_text(mode);
            } else if (field == "model") out += defaults.compare.model;
            else if (field == "model-v1") out += defaults.compare.model_v1;
            else if (field == "model-hdr") out += defaults.compare.model_hdr;
            else if (field == "scaler") out += defaults.compare.scaler;
            else if (field == "scale-to") out += defaults.compare.scale_to;
            else if (field == "pass") out += defaults.compare.vship_one_pass ? "one" : "each";
            else if (field == "fill") out += toggle(defaults.compare.cvvdp_fill);
            else if (field == "bitrate") out += toggle(defaults.compare.bitrate_stats);
            else if (field == "alignment") out += toggle(factory().align_by_content);
            else if (field == "whole") out += toggle(factory().align_whole_video);
            else if (field == "remux") out += toggle(factory().recognise_test_remuxes);
            else if (field == "align-stills") out += toggle(defaults.stills.align);
            else if (field == "size") out += defaults.stills.size;
            else if (field == "from") out += default_stills_from;
            else if (field == "audit") out += default_audit_report;
            else if (field == "by") out += defaults.target.by;
            else if (field == "stat") out += defaults.target.stat;
            else if (field == "stills") out += std::to_string(default_still_count);
            else if (field == "minimum") out += std::to_string(SegmentRules{}.min_frames);
            else if (field == "merge") out += std::to_string(SegmentRules{}.merge_frames);
            else if (field == "devices") {
                bool first = true;
                for (const auto key : metrics_with_a_device()) {
                    const auto flag_name = device_option(key);
                    if (!first) out += flag_name == "--ssim-on" ? " " : "\n                                   ";
                    out += "[" + option(flag_name) + "]";
                    first = false;
                }
            } else out += option(field.starts_with("--") ? field : device_option(field));
        }
        return out;
    }

    std::string help_text(const Parser& declared, const Arguments& defaults) const {
        std::string text = render(usage, declared, defaults) + render(sections, declared, defaults);
        while (text.ends_with('\n')) text.pop_back();
        return text + "\n\n" + exit_codes_help(name) + (examples ? std::string("\n") + argument_texts::examples : "");
    }
};

// All subcommands in top-level `--help` order.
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
        {"metrics", Command::metrics, "usage: vml metrics [-h] [KEY]\n",
         "\nList metric keys or explain one metric.\n\npositional arguments:\n"
         "  KEY          metric key, for example vmaf\n\noptions:\n  @names:-h@   show this help message and exit\n",
         false, [](A& a) {
             Parser parser;
             parser.actions = {optional(positional_text("KEY", a.metric))};
             return parser;
         }, nullptr, [](A& a) {
             a.metric = ascii_lower(a.metric);
             if (!a.metric.empty() && !find_metric(a.metric)) throw ArgumentError{"unknown metric " + a.metric};
         }},
        {"completion", Command::completion, "usage: vml completion [-h] SHELL\n",
         "\nPrint a completion script for the selected shell.\n\npositional arguments:\n"
         "  {powershell,bash,zsh}  shell to configure\n\noptions:\n  @names:-h@   show this help message and exit\n",
         false, [](A& a) {
             Parser parser;
             parser.actions = {positional_action({"powershell", "bash", "zsh"}, a.shell)};
             return parser;
         }, nullptr},
    };
    return rows;
}

// Looks up a subcommand row by name, or nullptr if unknown.
const CommandRow* row_named(const std::string& name) {
    const auto found = std::ranges::find(command_rows(), name, &CommandRow::name);
    return found == command_rows().end() ? nullptr : &*found;
}

// Builds `row`'s complete parser with `-h`/`--help` prepended.
Parser parser_of(const CommandRow& row, Arguments& parsed) {
    Parser parser = row.parser(parsed);
    Action help = print_text({"-h", "--help"}, [&row] {
        // Earlier options on the same command line must not change the documented defaults.
        Arguments defaults;
        return row.help_text(parser_of(row, defaults), defaults);
    });
    parser.actions.insert(parser.actions.begin(), std::move(help));
    return parser;
}

// Parses subcommand tokens, validates rules.cpp constraints, and runs `row.finish`.
// Wraps ArgumentErrors in UsageError with the subcommand's usage string.
std::vector<std::string> read_command(const CommandRow& row, const std::vector<std::string>& strings,
                                      Arguments& parsed) {
    if (row.command == Command::compare && !strings.empty() &&
        (strings.front() == "--help" || strings.front() == "-h")) {
        if (strings.size() > 2) throw ArgumentError{"expected a single help topic"};
        throw Printed{compare_help(strings.size() == 2 ? strings[1] : "")};
    }
    const Parser parser = parser_of(row, parsed);
    try {
        GivenArguments given;
        std::vector<std::string> extras = parse_known(parser, strings, &given);
        std::string action;  // Sub-action name (for `saved` / `settings`) checked by rules.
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
        throw UsageError(row.render(row.usage, parser, parsed), std::string(program) + " " + row.name + ": error: " + error.message);
    }
}

// Top-level parser entry point populating `parsed`.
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
    top.actions = {print_text({"-h", "--help"}, top_help),
                   print_text({"--version"}, [] { return version_text + "\n"; }),
                   std::move(command)};
    try {
        std::vector<std::string> extras = parse_known(top, arguments);
        append(extras, command_extras);
        if (!extras.empty()) {
            throw ArgumentError{"unrecognized arguments: " + join(extras, " ")};
        }
    } catch (const ArgumentError& error) {
        throw UsageError(top_usage, std::string(program) + ": error: " + error.message);
    } catch (Printed& printed) {
        parsed.print_and_exit = std::move(printed.text);
    }
}

// Returns true if `compare` was invoked with `--progress jsonl`, even if other arguments failed to parse.
bool progress_jsonl_asked(const std::vector<std::string>& arguments) {
    if (arguments.empty() || arguments.front() != "compare") {
        return false;
    }
    CompareArguments unused;
    return last_value(compare_parser(unused), {arguments.begin() + 1, arguments.end()}, "--progress") == "jsonl";
}

}  // namespace

std::string device_option(std::string_view metric_key) {
    std::string option = "--" + std::string(metric_key) + "-on";
    std::ranges::replace(option, '_', '-');
    return option;
}

std::string top_help() {
    return std::string(top_usage) + "\n" + version_text + ": video quality metrics from the command line.\n" +
           "  vml reference.mkv encode.mkv -m vmaf\n"
           "  vml compare reference.mkv a.mkv b.mkv --rank\n"
           "  vml metrics vmaf\n" + top_sections + "Use vml compare --help all for every option.\n";
}

const std::string& version_line() { return version_text; }

Arguments parse_arguments(const std::vector<std::string>& arguments) {
    // Only infer compare for file-like operands. A misspelled command must remain a usage error.
    if (arguments.size() >= 2 && !arguments.front().starts_with('-') &&
        arguments.front().find_first_of("./\\:") != std::string::npos && !row_named(arguments.front())) {
        std::vector<std::string> explicit_args{"compare"};
        append(explicit_args, arguments);
        auto result = parse_arguments(explicit_args);
        result.compare.command_line = arguments;
        return result;
    }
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
    Arguments parsed;  // Dummy target for parser construction.
    const Parser parser = parser_of(*row, parsed);
    CommandFacts facts;
    facts.arguments.assign(parser.actions.begin(), parser.actions.end());
    facts.exclusive = parser.exclusive;
    facts.one_required = parser.one_required;
    facts.help = row->help_text(parser, parsed);
    return facts;
}

}  // namespace vml::cli

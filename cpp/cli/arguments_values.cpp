#include "arguments_values.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <regex>
#include <string_view>

#include "cli_guide.h"
#include "file_names.h"
#include "vml/append.h"
#include "vml/crop_detect.h"
#include "vml/device.h"
#include "vml/ffprobe.h"
#include "vml/gpu_decoders.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/weak_frames.h"

namespace vml::cli::arg_values {

using argparse::Nargs;

// ---------------------------------------------------------------- the values

// Expand groups in place, then keep each selected metric once in registry order.
std::vector<std::string> metric_list(const std::string& text) {
    const auto& groups = metric_groups();
    std::vector<std::string> named;
    std::string unknown;
    for (const std::string& part : comma_parts(text)) {
        const std::string key = ascii_lower(part);
        if (const auto group = groups.find(key); group != groups.end()) {
            append(named, group->second);
        } else if (std::ranges::find(named, key) == named.end()) {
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
    return in_metric_order(named);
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
        parsed.profile.no_save = true;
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

auto up_to(int most) {
    return [most](const std::string& value) { return int_up_to(value, most); };
}

// Builds a repeatable option that appends each occurrence to `field`.
Action texts(std::vector<std::string> names, std::vector<std::string>& field) {
    Action action = option(std::move(names), [&field](const std::string& value) { field.push_back(value); });
    action.repeatable = true;
    return action;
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

// Builds a required single-value positional argument.
Action positional(const std::string& name, std::function<void(const std::string&)> read) {
    Action action;
    action.names = {name};
    action.positional = true;
    action.required = true;
    action.take = [read = std::move(read)](const std::vector<std::string>& values) { read(values.front()); };
    return action;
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

}  // namespace vml::cli::arg_values

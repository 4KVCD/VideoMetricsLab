#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "argument_parser.h"
#include "arguments.h"
#include "vml/append.h"
#include "vml/model_select.h"
#include "vml/option_values.h"
#include "vml/settings.h"

namespace vml::cli::arg_values {

using argparse::Action;
using argparse::ArgumentError;
using argparse::Parser;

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

// Value parsers and post-parse finalizers.
std::vector<std::string> metric_list(const std::string& text);
int int_in(const std::string& text, IntRange range);
long long duration_seconds(const std::string& text);
long long duration_ms(const std::string& text);
std::pair<long long, long long> time_range_ms(const std::string& text);
std::pair<int, std::string> resolution_test(const std::string& text);
void finish_compare(CompareArguments& parsed);
std::pair<long long, long long> frame_span(const std::string& text);
long long lead_frames(const std::string& text);
void lead_value(const std::string& text, std::optional<long long>& frames, std::optional<double>& near);
CropEdges crop_edges(const std::string& option, const std::string& text, std::vector<std::string>& notes);
double frame_rate(const std::string& text);
std::string picture_size(const std::string& text);
std::string pixel_format(const std::string& text);
std::string wrong_word(const std::string& value, const std::vector<std::string>& choices);
std::vector<std::string> and_word(std::vector<std::string> words, std::string_view more);
std::vector<std::string> model_words(const std::vector<ModelChoice>& choices);
std::vector<std::string> vship_words();
std::vector<std::string> gpu_decode_words();
void read_require(const std::string& value, std::vector<GateRule>& rules);
int any_int(const std::string& value);

// Option builders.
Action option(std::vector<std::string> names, std::function<void(const std::string&)> read);
Action texts(std::vector<std::string> names, std::vector<std::string>& field);
Action gpu_or_cpu(std::vector<std::string> names, std::optional<Device>& field);
std::vector<Action> device_options(std::map<std::string_view, MetricDevice>& metrics_on);
Action black_bars_option(CropMode& field);
Action flag(std::vector<std::string> names, bool& field);
Action positional(const std::string& name, std::function<void(const std::string&)> read);
Action positional_texts(const std::string& name, std::vector<std::string>& field);
Action positional_action(const std::vector<std::string>& choices, std::string& field);
Action optional(Action action);
Action required(Action action);
void add_profile_options(Parser& parser, ProfileArguments& profile, bool cache);
void add_segment_options(Parser& parser, OutputArguments& parsed, bool files);
void add_stills_options(Parser& parser, OutputArguments& parsed);
Action worst_option(OutputArguments& parsed);

// Inline template option builders.
template <class Read, class Field>
Action typed(std::vector<std::string> names, Read read, Field& field) {
    return option(std::move(names), [read, &field](const std::string& value) { field = read(value); });
}

inline auto within(IntRange range) {
    return [range](const std::string& value) { return int_in(value, range); };
}

template <class Field>
Action text(std::vector<std::string> names, Field& field) {
    return option(std::move(names), [&field](const std::string& value) { field = value; });
}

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

template <class Field>
Action words(std::vector<std::string> names, const std::vector<std::string>& choices, Field& field) {
    WordValues<std::string> taken;
    for (const std::string& word : choices) {
        taken.emplace_back(word, word);
    }
    return words(std::move(names), taken, field);
}

template <class Field>
Action on_off(std::vector<std::string> names, Field& field, const WordValues<bool>& old = {}) {
    return words(std::move(names), WordValues<bool>{{"on", true}, {"off", false}}, field, old);
}

template <class Field>
Action positional_text(const std::string& name, Field& field) {
    return positional(name, [&field](const std::string& value) { field = value; });
}

}  // namespace vml::cli::arg_values

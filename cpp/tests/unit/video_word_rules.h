// The rules a running video's words hold to (video_words.h), for every test that makes some: of given states
// (video_words_test.cpp), and of runs that make their own (run_sequences_test.cpp).
#pragma once

#include <algorithm>
#include <regex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video_words.h"

namespace vml {

inline bool has_text(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

inline std::vector<std::string> split_at(const std::string& text, const std::string& between) {
    std::vector<std::string> parts;
    std::size_t from = 0;
    for (std::size_t at = text.find(between); at != std::string::npos; at = text.find(between, from)) {
        parts.push_back(text.substr(from, at - from));
        from = at + between.size();
    }
    parts.push_back(text.substr(from));
    return parts;
}

// What may stand beside the percent.
inline bool known_beside(const std::string& text) {
    static const std::regex known(
        "(|[0-9]+:[0-9]{2}:[0-9]{2} remaining|Waiting for (its turn|the GPU|the CPU)|Starting|"
        "Checking for black bars( [0-9]+\\.[0-9]%)?( \\([0-9:]+ remaining\\))?|"
        "Starting over (with another decoder|after a decoding problem|after a problem reading a video|"
        "after a GPU error|on the CPU after a GPU error|after an error)|"
        "Low on memory, starting over in two parts|Starting on the CPU instead of the GPU|"
        "More frames than expected|Finishing|Counting the video's frames \\([0-9:]+ so far\\)|Paused|Canceling\xE2\x80\xA6)");
    return std::regex_match(text, known);
}

// The first rule of a place's line that `text` breaks: parts that name its metrics and say what they do, each metric in
// one of them.
inline std::string broken_place_rule(const std::string& text) {
    static const std::regex known(
        "[CG]PU metrics( [0-9, –]+ of [0-9]+)?: (.*?)"
        "(| starting| failed| queued \\(.+\\)| \\((checking for black bars|low on memory|starting).*\\)|"
        "   [0-9.]+( fps|%( \\([0-9:., ]+( fps|remaining)[^)]*\\))?).*)");
    std::set<std::string> seen;
    for (const std::string& part : split_at(text, "   ·   ")) {
        std::smatch found;
        std::string names;
        if (part.starts_with("failed: ")) {
            names = part.substr(std::string_view("failed: ").size());
        } else if (std::regex_match(part, found, known)) {
            names = found[2];
        } else if (part != "CPU metrics done" && part != "GPU metrics done") {
            return "'" + part + "' is no part of a place's line";
        } else {
            continue;
        }
        for (const std::string& name : split_at(names, ", ")) {
            if (name.empty() || !seen.insert(name).second) {
                return "the metric '" + name + "' is empty, or said twice";
            }
        }
    }
    return {};
}

// The first rule that `words` break; empty: none.
inline std::string broken_rule_of(const VideoProgressText& words) {
    static const std::regex percent("|[0-9]+\\.[0-9]%|[0-9,]+ frames done");
    static const std::regex decoder("|Decoder: Source: .*[CG]PU.*, test video: .*[CG]PU.*");
    if (!std::regex_match(words.percent, percent)) {
        return "the percent";
    }
    if (words.percent.empty() && words.beside.empty()) {
        return "a first line that says nothing";
    }
    if (!known_beside(words.beside)) {
        return "what stands beside the percent is not on the list";
    }
    if (!std::regex_match(words.decoder, decoder)) {
        return "the decoders";
    }
    std::vector<std::string> said = words.places;
    said.push_back(words.beside);
    for (const std::string& text : said) {
        for (const std::string_view never : {"Vship", "pass", "lane", "fallback", "source", "distorted", "device lost",
                                             "()", "{", "}", "TEXT", "NOTE"}) {
            if (has_text(text, never)) {
                return "'" + std::string(never) + "' is said";
            }
        }
    }
    for (const std::string& place : words.places) {
        if (const std::string broken = broken_place_rule(place); !broken.empty()) {
            return broken;
        }
    }
    return {};
}

}  // namespace vml

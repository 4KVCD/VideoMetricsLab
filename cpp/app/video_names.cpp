#include "video_names.h"

#include <algorithm>

#include "vml/settings.h"

namespace vml::app {

namespace {

const QChar ellipsis(0x2026);

// Word-boundary delimiters so elision only drops whole words.
bool separates(QChar c) { return c.isSpace() || QStringLiteral("-_.,+()[]{}").contains(c); }

// Minimum omitted characters to justify inserting "…".
constexpr qsizetype least_left_out = 4;

std::vector<QString> differing(const std::vector<QString>& names) {
    const QString& first = names.empty() ? QString() : names.front();
    if (std::all_of(names.begin(), names.end(), [&first](const QString& name) { return name == first; })) {
        return names;  // single item or all identical
    }
    qsizetype shortest = first.size();
    for (const QString& name : names) {
        shortest = std::min(shortest, name.size());
    }
    qsizetype start = shortest;  // length of common prefix
    qsizetype end = shortest;    // length of common suffix
    for (const QString& name : names) {
        qsizetype same = 0;
        while (same < start && name[same] == first[same]) {
            ++same;
        }
        start = same;
        same = 0;
        while (same < end && name[name.size() - 1 - same] == first[first.size() - 1 - same]) {
            ++same;
        }
        end = same;
    }
    end = std::min(end, shortest - start);
    // Step back to the start of the differing word, plus one preceding word
    // for context (e.g. "…CRF 20" rather than "…20").
    while (start > 0 && !separates(first[start - 1])) {
        --start;
    }
    while (start > 0 && separates(first[start - 1])) {
        --start;
    }
    while (start > 0 && !separates(first[start - 1])) {
        --start;
    }
    // Trim common suffix back to a word boundary.
    while (end > 0 && !separates(first[first.size() - end])) {
        --end;
    }
    if (start < least_left_out) {
        start = 0;
    }
    if (end < least_left_out) {
        end = 0;
    }
    if (start == 0 && end == 0) {
        return names;
    }
    std::vector<QString> shown;
    shown.reserve(names.size());
    for (const QString& name : names) {
        const QString middle = name.mid(start, name.size() - start - end).trimmed();
        if (middle.isEmpty()) {
            return names;  // fallback if a name has only separators left
        }
        shown.push_back((start > 0 ? QString(ellipsis) : QString()) + middle +
                        (end > 0 ? QString(ellipsis) : QString()));
    }
    return shown;
}

QString ends(const QString& name, int start, int end) {
    if (name.size() <= start + end + 1) {
        return name;
    }
    qsizetype head = start;
    if (head > 0 && name[head - 1].isHighSurrogate()) {
        ++head;  // avoid splitting a UTF-16 surrogate pair
    }
    qsizetype tail = name.size() - end;
    if (tail < name.size() && name[tail].isLowSurrogate()) {
        --tail;
    }
    return name.left(head).trimmed() + ellipsis + name.mid(tail).trimmed();
}

}  // namespace

VideoNameRule video_name_rule(const Settings& settings) {
    VideoNameRule rule;
    rule.kind = settings.video_names == "full"   ? VideoNameRule::Kind::full
                : settings.video_names == "ends" ? VideoNameRule::Kind::ends
                                                 : VideoNameRule::Kind::differs;
    rule.start = std::clamp(settings.video_name_start, 0, 200);
    rule.end = std::clamp(settings.video_name_end, 0, 200);
    if (rule.kind == VideoNameRule::Kind::ends && rule.start == 0 && rule.end == 0) {
        rule.kind = VideoNameRule::Kind::full;
    }
    return rule;
}

std::vector<QString> shown_video_names(const std::vector<QString>& names, const VideoNameRule& rule) {
    switch (rule.kind) {
    case VideoNameRule::Kind::differs:
        return differing(names);
    case VideoNameRule::Kind::ends: {
        std::vector<QString> shown;
        shown.reserve(names.size());
        for (const QString& name : names) {
            shown.push_back(ends(name, rule.start, rule.end));
        }
        return shown;
    }
    case VideoNameRule::Kind::full:
        break;
    }
    return names;
}

}  // namespace vml::app

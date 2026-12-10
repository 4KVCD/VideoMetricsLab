#include "path_arguments.h"

#include <algorithm>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

namespace vml::cli {

namespace {

bool has_magic(std::string_view text) { return text.find_first_of("*?[") != std::string_view::npos; }

// The first character of UTF-8 text. A byte that starts no whole sequence is
// a character of its own: a name on Linux need not be UTF-8.
std::string_view first_character(std::string_view text) {
    const auto lead = static_cast<unsigned char>(text.front());
    const std::size_t length = lead < 0xC0 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    if (length > text.size()) {
        return text.substr(0, 1);
    }
    for (std::size_t i = 1; i < length; ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            return text.substr(0, 1);
        }
    }
    return text.substr(0, length);
}

// Whether a character is in the set of a [seq]: its characters, and ranges
// such as a-z. (UTF-8 text sorts in the order of its code points.)
bool in_character_set(std::string_view character, std::string_view set) {
    for (std::size_t i = 0; i < set.size();) {
        const std::string_view low = first_character(set.substr(i));
        i += low.size();
        if (i + 1 < set.size() && set[i] == '-') {
            const std::string_view high = first_character(set.substr(i + 1));
            i += 1 + high.size();
            if (low <= character && character <= high) {
                return true;
            }
        } else if (character == low) {
            return true;
        }
    }
    return false;
}

// Whether `name` matches a shell pattern (* ? [seq] [!seq]), as Python's
// fnmatch matches it, character by character; both as the system compares
// names (platform::name_as_compared).
bool name_matches(std::string_view name, std::string_view pattern) {
    if (pattern.empty()) {
        return name.empty();
    }
    if (pattern.front() == '*') {
        for (std::size_t skipped = 0;; skipped += first_character(name.substr(skipped)).size()) {
            if (name_matches(name.substr(skipped), pattern.substr(1))) {
                return true;
            }
            if (skipped == name.size()) {
                return false;
            }
        }
    }
    if (name.empty()) {
        return false;
    }
    const std::string_view character = first_character(name);
    if (pattern.front() == '?') {
        return name_matches(name.substr(character.size()), pattern.substr(1));
    }
    if (pattern.front() == '[') {
        // A "]" first in the set (after any "!") is one of its characters.
        std::size_t first = 1;
        if (first < pattern.size() && pattern[first] == '!') {
            ++first;
        }
        if (first < pattern.size() && pattern[first] == ']') {
            ++first;
        }
        const std::size_t close = pattern.find(']', first);
        if (close != std::string_view::npos) {
            std::string_view set = pattern.substr(1, close - 1);
            const bool negated = set.front() == '!';
            if (negated) {
                set.remove_prefix(1);
            }
            return in_character_set(character, set) != negated &&
                   name_matches(name.substr(character.size()), pattern.substr(close + 1));
        }
    }
    return name.front() == pattern.front() && name_matches(name.substr(1), pattern.substr(1));
}

// The files and folders a pattern names, as Python's glob.glob finds them:
// a name starting with "." only for a pattern part that does too.
std::vector<std::filesystem::path> glob(const std::string& pattern) {
    const std::filesystem::path whole = python_path(pattern);
    std::vector<std::filesystem::path> found{whole.root_path()};
    for (const std::filesystem::path& part : whole.relative_path()) {
        const std::string text = platform::path_text(part);
        const std::string compared_text = platform::name_as_compared(text);
        std::vector<std::filesystem::path> next;
        for (const std::filesystem::path& folder : found) {
            // A folder really named so ("[Group] Show") is not a pattern. Python's
            // glob would read it as a set of letters, and find nothing.
            std::error_code named;
            if (!has_magic(text) || std::filesystem::exists(folder / part, named)) {
                next.push_back(folder / part);
                continue;
            }
            std::error_code error;
            const std::filesystem::path listed = folder.empty() ? std::filesystem::path(".") : folder;
            for (auto entry = std::filesystem::directory_iterator(listed, error);
                 !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
                const std::string name = platform::path_text(entry->path().filename());
                if (name.starts_with(".") && !text.starts_with(".")) {
                    continue;
                }
                if (name_matches(platform::name_as_compared(name), compared_text)) {
                    next.push_back(folder / entry->path().filename());
                }
            }
        }
        found = std::move(next);
    }
    std::erase_if(found, [](const std::filesystem::path& path) {
        std::error_code error;
        return !std::filesystem::exists(path, error);
    });
    return found;
}

// A path's text as Python compares paths: on Windows ignoring case.
std::string comparable(const std::filesystem::path& path) {
    return platform::name_as_compared(platform::path_text(path));
}

// Whether `a` sorts before `b` as Python sorts paths: part by part, so that
// enc/b.mkv comes before "enc a/a.mkv".
bool sorts_before(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto parts = [](const std::filesystem::path& path) {
        const std::string text = comparable(path);
        const char separator = static_cast<char>(std::filesystem::path::preferred_separator);
        std::vector<std::string> split;
        std::size_t start = 0;
        for (std::size_t end = text.find(separator); end != std::string::npos; end = text.find(separator, start)) {
            split.push_back(text.substr(start, end - start));
            start = end + 1;
        }
        split.push_back(text.substr(start));
        return split;
    };
    return parts(a) < parts(b);
}

}  // namespace

// A path resolved, as Python's path.resolve() resolves it: a path that
// cannot be followed (under a folder that cannot be read, on a drive Windows
// cannot resolve) stays as it is, made absolute. weakly_canonical gives an
// empty path then, which made every such video the same one.
std::filesystem::path resolved_path(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(absolute, error);
    return error ? absolute : resolved;
}

std::string resolved(const std::filesystem::path& path) { return comparable(resolved_path(path)); }

std::filesystem::path python_path(const std::string& text) {
#ifdef _WIN32
    constexpr char separator = '\\';
    std::string normal = text;
    std::replace(normal.begin(), normal.end(), '/', '\\');
#else
    constexpr char separator = '/';
    const std::string& normal = text;
#endif
    // The root (a drive, \\server\share, or a separator) is kept as it is;
    // after it, empty and "." parts are dropped.
    std::string root;
    std::size_t at = 0;
#ifdef _WIN32
    if (normal.size() >= 2 && normal[1] == ':') {
        root = normal.substr(0, 2);
        at = 2;
    } else if (normal.starts_with("\\\\") && normal.size() > 2 && normal[2] != '\\') {
        const std::size_t server_end = normal.find('\\', 2);
        const std::size_t share_end =
            server_end == std::string::npos ? std::string::npos : normal.find('\\', server_end + 1);
        root = normal.substr(0, share_end);
        at = share_end == std::string::npos ? normal.size() : share_end;
    }
#else
    if (normal.starts_with("//") && !normal.starts_with("///")) {
        root = "/";  // Python keeps exactly two leading slashes
    }
#endif
    if (at < normal.size() && normal[at] == separator) {
        root += separator;
        while (at < normal.size() && normal[at] == separator) {
            ++at;
        }
    }
    std::string rest;
    while (at < normal.size()) {
        std::size_t end = normal.find(separator, at);
        if (end == std::string::npos) {
            end = normal.size();
        }
        const std::string part = normal.substr(at, end - at);
        if (!part.empty() && part != ".") {
            rest += (rest.empty() ? "" : std::string(1, separator)) + part;
        }
        at = end + 1;
    }
    const std::string whole = root + rest;
    return platform::path_from_text(whole.empty() ? "." : whole);
}

std::vector<std::filesystem::path> expand_tests(const std::vector<std::string>& patterns,
                                                const std::filesystem::path& reference) {
    return expand_videos(patterns, reference);
}

std::vector<std::filesystem::path> expand_videos(const std::vector<std::string>& patterns,
                                                 const std::optional<std::filesystem::path>& excluded) {
    std::vector<std::filesystem::path> found;
    std::set<std::string> found_files;  // each path found, resolved()
    const auto add = [&found, &found_files](const std::filesystem::path& path, const std::string& file) {
        if (found_files.insert(file).second) {
            found.push_back(path);
        }
    };
    const std::optional<std::string> excluded_file = excluded ? std::optional(resolved(*excluded)) : std::nullopt;
    for (const std::string& text : patterns) {
        const std::filesystem::path path = python_path(text);
        std::error_code error;
        if (std::filesystem::exists(path, error) || !has_magic(text)) {
            add(path, resolved(path));
            continue;
        }
        std::vector<std::filesystem::path> matches;
        for (const std::filesystem::path& match : glob(text)) {
            if (std::filesystem::is_regular_file(match, error)) {
                matches.push_back(python_path(platform::path_text(match)));
            }
        }
        std::sort(matches.begin(), matches.end(), sorts_before);
        if (matches.empty()) {
            found.push_back(path);  // named in the results as not read (found_nothing)
        }
        for (const std::filesystem::path& match : matches) {
            if (const std::string file = resolved(match); file != excluded_file) {
                add(match, file);
            }
        }
    }
    // Made absolute: the paths are recorded (the saved scores' context.json,
    // the saved bitrate, the JSON) and read again from other folders.
    for (std::filesystem::path& path : found) {
        path = absolute_path(path);
    }
    return found;
}

std::optional<std::string> found_nothing(const std::filesystem::path& path) {
    std::error_code error;
    if (has_magic(platform::path_text(path)) && !std::filesystem::exists(path, error)) {
        return "no file matches it";
    }
    return std::nullopt;
}

}  // namespace vml::cli

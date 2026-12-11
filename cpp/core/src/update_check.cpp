#include "vml/update_check.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <regex>
#include <utility>

#include "vml/python_json.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// The address of this system's package among a release's files: the file of
// that name, uploaded whole (an upload still under way is "open"), over https.
std::optional<std::string> package_url(const nlohmann::json& assets) {
    const std::optional<std::string_view> wanted = package_name_here();
    if (!wanted || !assets.is_array()) {
        return std::nullopt;
    }
    for (const nlohmann::json& asset : assets) {
        if (!asset.is_object()) {
            continue;
        }
        const nlohmann::json name = asset.value("name", nlohmann::json());
        const nlohmann::json url = asset.value("browser_download_url", nlohmann::json());
        const nlohmann::json state = asset.value("state", nlohmann::json("uploaded"));
        if (name.is_string() && name.get<std::string>() == *wanted && url.is_string() &&
            url.get<std::string>().starts_with("https://") && state == "uploaded") {
            return url.get<std::string>();
        }
    }
    return std::nullopt;
}

// A release of GitHub's list; nothing for a draft, a pre-release, or an entry
// whose tag is no version.
std::optional<Release> release_of(const nlohmann::json& entry) {
    if (!entry.is_object()) {
        return std::nullopt;
    }
    // Whether `entry` has the field, not empty (nor null, 0 or false).
    const auto has = [&entry](const char* name) { return entry.contains(name) && python_truthy(entry.at(name)); };
    const auto field = [&entry, &has](const char* name, const std::string& otherwise) {
        return has(name) ? python_str(entry.at(name)) : otherwise;
    };
    const std::string tag = field("tag_name", "");
    if (has("draft") || has("prerelease") || !version_tuple(tag)) {
        return std::nullopt;
    }
    std::string_view version = python_strip(tag);
    if (version.starts_with('v')) {
        version.remove_prefix(1);
    }
    return Release{std::string(version), field("html_url", "https://github.com/4KVCD/VideoMetricsLab/releases/latest"),
                   field("body", ""), package_url(entry.value("assets", nlohmann::json()))};
}

// Whether both are releases of one X.Y: 3.1 and 3.1.1, or 3.0 and 3.0.1.
bool same_major_and_minor(std::string_view a, std::string_view b) {
    const auto major_and_minor = [](std::string_view version) {
        std::vector<long long> parts = version_tuple(version).value_or(std::vector<long long>{});
        parts.resize(2);  // 3.0 is {3}: its zero back
        return parts;
    };
    return major_and_minor(a) == major_and_minor(b);
}

}  // namespace

std::optional<std::vector<long long>> version_tuple(std::string_view text) {
    // "v2.1" or "2.1", with nothing else but spaces around it.
    text = python_strip(text);
    if (text.starts_with('v')) {
        text.remove_prefix(1);
    }
    std::vector<long long> parts;
    while (true) {
        long long part = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), part);
        if (error != std::errc() || end == text.data() || *text.data() == '-' || *text.data() == '+') {
            return std::nullopt;  // no digits here (or more than a version holds)
        }
        parts.push_back(part);
        text.remove_prefix(static_cast<std::size_t>(end - text.data()));
        if (text.empty()) {
            break;
        }
        if (text.front() != '.') {
            return std::nullopt;
        }
        text.remove_prefix(1);
    }
    while (parts.size() > 1 && parts.back() == 0) {
        parts.pop_back();
    }
    return parts;
}

bool is_newer(std::string_view candidate, std::string_view current) {
    const std::optional<std::vector<long long>> newer = version_tuple(candidate);
    const std::optional<std::vector<long long>> older = version_tuple(current);
    return newer && older && *newer > *older;  // part by part
}

std::vector<Release> releases_from_answer(std::string_view body) {
    const nlohmann::json data = nlohmann::json::parse(body.begin(), body.end(), nullptr, false);
    if (data.is_discarded()) {
        throw UpdateCheckError("GitHub's answer is not JSON");
    }
    std::vector<Release> releases;
    if (data.is_array()) {
        for (const nlohmann::json& entry : data) {
            if (std::optional<Release> release = release_of(entry)) {
                releases.push_back(std::move(*release));
            }
        }
    }
    if (releases.empty()) {
        throw UpdateCheckError("GitHub named no release version");
    }
    // GitHub lists them by date: a 3.1.2 made after 3.2 comes before it.
    std::stable_sort(releases.begin(), releases.end(),
                     [](const Release& a, const Release& b) { return is_newer(a.version, b.version); });
    return releases;
}

std::vector<Release> ask_for_releases(const std::function<bool()>& stop, const UpdateQuestion& send) {
    platform::HttpRequest request;
    request.url = releases_url;
    request.headers = {{"Accept", "application/vnd.github+json"}};
    request.user_agent = "VideoMetricsLab/" VML_VERSION;  // GitHub refuses requests without one
    request.get = true;
    const platform::HttpResponse response =
        send ? send(request, stop)
             : platform::http_send(request, std::chrono::seconds(update_check_timeout_seconds), stop);
    if (response.status == 0) {
        throw UpdateCheckError(response.error);
    }
    if (response.status != 200) {
        throw UpdateCheckError("HTTP " + std::to_string(response.status));
    }
    return releases_from_answer(response.body);
}

std::optional<UpdateAdvice> update_advice(const std::vector<Release>& releases, const std::string& current) {
    UpdateAdvice advice;
    advice.current = current;
    for (const Release& release : releases) {
        if (offers_package_here(release) && is_newer(release.version, current)) {
            advice.missed.push_back(release);
            if (same_major_and_minor(release.version, current)) {
                advice.fixed_in = release.version;  // the last found is the oldest
            }
        }
    }
    if (advice.missed.empty()) {
        return std::nullopt;
    }
    if (!advice.fixed_in.empty()) {
        advice.kind = UpdateKind::important;
    } else if (advice.missed.size() > update_recommended_after) {
        advice.kind = UpdateKind::recommended;
    }
    return advice;
}

std::string first_paragraph(std::string_view notes) {
    // The start of a line that is no text: a list's item, a rule, code, a
    // quote, a table or HTML.
    static const std::regex no_text(R"((?:[-*+]|\d+[.)])\s|---|===|```|[>|<])");
    std::string paragraph;
    for (const std::string_view line : python_splitlines(notes)) {
        const std::string words(python_strip(line));
        const bool between = words.empty() || words.starts_with('#');
        if (between && paragraph.empty()) {
            continue;
        }
        if (between || std::regex_search(words, no_text, std::regex_constants::match_continuous)) {
            break;
        }
        paragraph += (paragraph.empty() ? "" : " ") + words;
    }
    // Once the lines are joined: a link's words may run over two.
    static const std::regex link(R"(!?\[([^\]]*)\]\([^)]*\))");
    static const std::regex mark(R"(\*\*|`)");
    return std::regex_replace(std::regex_replace(paragraph, link, "$1"), mark, "");
}

std::optional<std::string_view> package_name_here() {
#ifdef _WIN32
    return "VideoMetricsLab-windows.zip";
#elif defined(__APPLE__) && defined(__aarch64__)
    return "VideoMetricsLab-macos-arm64.zip";
#else
    return std::nullopt;
#endif
}

bool offers_package_here(const Release& release) { return !package_name_here() || release.download_url.has_value(); }

}  // namespace vml

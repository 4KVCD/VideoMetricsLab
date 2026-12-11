// Is there a newer release? Asked once, when the app starts.
//
// The releases are published on GitHub, and GitHub's public API lists them
// with their notes, so no server of our own is needed. No key either: GitHub
// allows 60 such requests an hour from one address. Nothing is sent but the
// request itself; GitHub sees the address it comes from, as it would for any
// page. The window asks on a thread of its own (update_offer.h).
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vml/platform/http.h"

namespace vml {

// The newest 100 releases, the most one request gives.
inline constexpr std::string_view releases_url =
    "https://api.github.com/repos/4KVCD/VideoMetricsLab/releases?per_page=100";
// How long the question may take, all of it.
inline constexpr int update_check_timeout_seconds = 8;

// GitHub could not be asked, or its answer could not be read.
class UpdateCheckError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A release on GitHub: its version ("1.3", from the tag "v1.3"), its page,
// its notes, and this system's package to download, if it has one
// (package_name_here).
struct Release {
    std::string version;
    std::string page_url;
    std::string notes;
    std::optional<std::string> download_url = std::nullopt;
};

// The file of a release that is this system's package, as the release
// scripts name it (scripts/build_release.ps1, build_release_macos.sh):
// Windows' zip, or Apple silicon Macs'; nothing where none is published
// (Linux, an Intel Mac's own build).
std::optional<std::string_view> package_name_here();

// Whether `release` is one to offer here: one with this system's package,
// or any where no package is published.
bool offers_package_here(const Release& release);

// "v1.2.1" -> {1, 2, 1}; trailing zeros dropped, so 1.3 and 1.3.0 are the
// same version. Nothing for anything that is not a plain version.
std::optional<std::vector<long long>> version_tuple(std::string_view text);

// Whether `candidate` is a newer version than `current`, compared as
// numbers: 1.10 is newer than 1.9.
bool is_newer(std::string_view candidate, std::string_view current);

// The releases in the body of GitHub's answer, the newest version first;
// drafts, pre-releases and entries that name no version are left out. Throws
// UpdateCheckError when that leaves none.
std::vector<Release> releases_from_answer(std::string_view body);

// Sends the question: platform::http_send, or a stand-in for the tests.
using UpdateQuestion =
    std::function<platform::HttpResponse(const platform::HttpRequest&, const std::function<bool()>& stop)>;

// Asks GitHub for them, through `send` (none: platform::http_send), as
// "VideoMetricsLab/<version>". Waits for the answer up to
// update_check_timeout_seconds, or until `stop` says so. Throws
// UpdateCheckError where there is none.
std::vector<Release> ask_for_releases(const std::function<bool()>& stop = nullptr,
                                      const UpdateQuestion& send = nullptr);

// How strongly an update is offered.
enum class UpdateKind {
    normal,
    recommended,  // more than update_recommended_after releases behind
    // This version, X.Y or X.Y.Z, has a later X.Y.Z: one is released only to
    // fix an important bug. However many releases behind it is.
    important,
};
inline constexpr std::size_t update_recommended_after = 3;

// An update to offer.
struct UpdateAdvice {
    UpdateKind kind = UpdateKind::normal;
    std::string current;  // the version to update from
    // Every release newer than `current` that has this system's package, the
    // newest first; never empty.
    std::vector<Release> missed;
    // UpdateKind::important: the first of them that fixes this version's
    // bug, the oldest later X.Y.Z. Else empty.
    std::string fixed_in;

    const Release& offered() const { return missed.front(); }
};

// What to offer someone on `current`, from releases_from_answer's list;
// nothing where no newer release has this system's package.
std::optional<UpdateAdvice> update_advice(const std::vector<Release>& releases, const std::string& current);

// What a release brings, in short: the first paragraph of its notes, below
// their headings, as one line of plain text (no bold, code or link marks).
// Empty where the notes start with something else, such as a list.
std::string first_paragraph(std::string_view notes);

}  // namespace vml

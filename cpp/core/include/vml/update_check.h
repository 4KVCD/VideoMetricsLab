// Startup update checker querying GitHub's public Releases API (unauthenticated,
// 60 req/hr limit). Invoked on a background thread by update_offer.h.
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

// GitHub Releases API endpoint (up to 100 latest releases per request).
inline constexpr std::string_view releases_url =
    "https://api.github.com/repos/4KVCD/VideoMetricsLab/releases?per_page=100";
// Total HTTP timeout for the update check.
inline constexpr int update_check_timeout_seconds = 8;

// Thrown when GitHub cannot be reached or its response cannot be parsed.
class UpdateCheckError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Metadata for a published GitHub release, including the platform-specific
// package download URL when available (package_name_here()).
struct Release {
    std::string version;
    std::string page_url;
    std::string notes;
    std::optional<std::string> download_url = std::nullopt;
};

// Expected release asset filename for this OS/architecture (Windows zip or
// Apple Silicon macOS), or nullopt where no prebuilt package is published.
std::optional<std::string_view> package_name_here();

// True if `release` should be offered on this platform (has a matching package,
// or no prebuilt package exists for this platform).
bool offers_package_here(const Release& release);

// Parses a version string (e.g. "v1.2.1" -> {1, 2, 1}), stripping trailing
// zeros so 1.3 == 1.3.0; returns nullopt for non-version strings.
std::optional<std::vector<long long>> version_tuple(std::string_view text);

// Numeric version comparison (e.g. 1.10 > 1.9).
bool is_newer(std::string_view candidate, std::string_view current);

// Parses GitHub's releases JSON body into Release structs, newest version first,
// skipping drafts, pre-releases, and unparseable tags. Throws UpdateCheckError if empty.
std::vector<Release> releases_from_answer(std::string_view body);

// HTTP transport callback (defaults to platform::http_send; injectable for tests).
using UpdateQuestion =
    std::function<platform::HttpResponse(const platform::HttpRequest&, const std::function<bool()>& stop)>;

// Fetches published releases from GitHub with User-Agent "VideoMetricsLab/<version>",
// honoring `update_check_timeout_seconds` and `stop`. Throws UpdateCheckError on failure.
std::vector<Release> ask_for_releases(const std::function<bool()>& stop = nullptr,
                                      const UpdateQuestion& send = nullptr);

// Urgency level of an available update.
enum class UpdateKind {
    normal,
    recommended,  // more than `update_recommended_after` releases behind
    // A newer patch release (X.Y.Z) exists for the current X.Y line (bug-fix release).
    important,
};
inline constexpr std::size_t update_recommended_after = 3;

// Recommended update derived from the published release list.
struct UpdateAdvice {
    UpdateKind kind = UpdateKind::normal;
    std::string current;  // currently installed version
    // All newer releases applicable to this platform, newest first (non-empty).
    std::vector<Release> missed;
    // For UpdateKind::important: oldest patch release fixing `current`; empty otherwise.
    std::string fixed_in;

    const Release& offered() const { return missed.front(); }
};

// Evaluates whether an update should be offered for `current` given `releases`,
// returning nullopt if already up to date.
std::optional<UpdateAdvice> update_advice(const std::vector<Release>& releases, const std::string& current);

// Extracts the first body paragraph of release `notes` (below headings) as a
// single plain-text line with Markdown formatting stripped, or empty if none.
std::string first_paragraph(std::string_view notes);

}  // namespace vml

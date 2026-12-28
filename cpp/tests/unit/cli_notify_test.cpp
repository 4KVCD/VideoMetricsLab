// Notification policy and curl request formatting, without sending network requests.
#include <gtest/gtest.h>

#include <chrono>
#include <functional>
#include <string>
#include <vector>

#include "notify.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/platform/http.h"

namespace vml::cli {
namespace {

TEST(CliNotify, ReportsDeliveryAndRedactsWebhookSecrets) {
    NotifiedRun run;
    run.outcome = RunOutcome::finished;
    run.outcome_text = "Finished";
    run.seconds = 600;
    run.reference = "reference.mkv";
    run.app = "VideoMetricsLab 2.7";
    run.videos.push_back({"encode.mkv", "Scored", true, 24, {}});
    Settings settings;
    std::vector<platform::HttpRequest> posted;
    platform::HttpResponse answer{200, "{}", ""};
    const NotificationPost post = [&](const platform::HttpRequest& request, const std::function<bool()>&) {
        posted.push_back(request);
        return answer;
    };
    const auto expect_line = [&](bool problem, const std::string& text) {
        SCOPED_TRACE(text);
        const auto lines = notify_run_end(settings, run, "2026-11-19T20:00:00Z", post);
        ASSERT_EQ(lines.size(), 1U);
        EXPECT_EQ(lines.front().problem, problem);
        EXPECT_EQ(lines.front().text, text);
    };
    expect_line(true, "No notification sent: no service is on in the app's Settings > Notifications");
    settings.pushover_enabled = true;
    expect_line(true, "No notification sent to Pushover: it has no keys yet; enter them in the app's Settings > "
                      "Notifications");
    EXPECT_TRUE(posted.empty());
    settings.pushover_user = "sampleUser548";
    settings.pushover_token = "sampleToken877";
    expect_line(false, "Notification sent to Pushover");
    ASSERT_EQ(posted.size(), 1u);
    EXPECT_NE(posted[0].body.find("title=VideoMetricsLab%202.7%3A%20Finished"), std::string::npos);
    EXPECT_EQ(posted[0].user_agent, "VideoMetricsLab/" VML_VERSION);

    settings.notify_finished = false;
    expect_line(false, "No notification: Settings > Notifications sends none for a run that ends Finished");
    settings.notify_finished = true;
    settings.notify_min_minutes = 15;
    expect_line(false, "No notification: the run was shorter than the 15 minutes Settings > Notifications asks for");
    EXPECT_EQ(posted.size(), 1U);
    settings.notify_min_minutes = 0;

    answer = {400, R"({"errors":["application token is invalid"],"status":0})", ""};
    expect_line(true, "The notification to Pushover could not be sent: HTTP 400: application token is invalid");

    answer = {400, R"({"errors":["bad sampleToken877 for sampleUser548"]})", ""};
    expect_line(true, "The notification to Pushover could not be sent: HTTP 400: bad Pushover for Pushover");

    settings.pushover_enabled = false;
    settings.discord_enabled = true;
    settings.discord_webhook = "https://discord.com/api/webhooks/1/secret?wait=true";
    // A transport error can include the full URL, request target and path without the query.
    answer = {0, "", "Could not connect to " + settings.discord_webhook +
                     "\n> POST /api/webhooks/1/secret?wait=true HTTP/2\n[:path: /api/webhooks/1/secret]"};
    expect_line(true, "The notification to Discord could not be sent: Could not connect to Discord"
                      "\n> POST Discord HTTP/2\n[:path: Discord]");

    settings.discord_webhook = "dpapi:AAAA";  // another user's
    expect_line(true, "No notification sent to Discord: its keys were saved by another Windows user or on another "
                      "PC; enter them again in the app's Settings > Notifications");
}

TEST(CliNotify, SummarizesScoresAndDistinguishesFailureFromCancellation) {
    TestVideo scored;
    scored.path = "encode.mkv";
    scored.metrics = {"vmaf"};
    scored.result.emplace();
    scored.result->compared_frame_count = 3;
    scored.result->metric_results.add(test::scores("vmaf", {90, 80, 70}));
    const NotifiedVideo told = notified_video(scored, false);
    EXPECT_EQ(told.name, "encode.mkv");
    EXPECT_EQ(told.result, "Scored");
    EXPECT_TRUE(told.scored);
    EXPECT_EQ(told.frames, 3);
    ASSERT_EQ(told.metrics.size(), 1u);
    EXPECT_DOUBLE_EQ(told.metrics[0].second.minimum, 70.0);

    TestVideo unfinished;
    unfinished.path = "later.mkv";
    unfinished.metrics = {"vmaf"};
    const auto cancelled = notified_video(unfinished, true);
    EXPECT_EQ(cancelled.result, "Canceled");
    EXPECT_FALSE(cancelled.failed);  // Excluded from {failed_count}.

    unfinished.error = "the file ends early";
    const auto failed = notified_video(unfinished, false);
    EXPECT_EQ(failed.result, "Failed: the file ends early");
    EXPECT_FALSE(failed.scored);
    EXPECT_TRUE(failed.failed);
}

TEST(CliNotify, CurlReadsTheRequestAsSent) {
    // -q must come first to ignore the user's ~/.curlrc.
    EXPECT_EQ(platform::curl_command(7), (std::vector<std::string>{"curl", "-q", "-K", "/dev/fd/7"}));
    const auto timeout = std::chrono::seconds(20);
    const platform::HttpRequest post{"https://api.pushover.net/1/messages.json", "application/x-www-form-urlencoded",
                                     "message=a \"b\" \\ c\nd", {{"Access-Token", "k \"1\""}}, false,
                                     "VideoMetricsLab/2.7"};
    const auto config = platform::curl_config(post, timeout);
    EXPECT_NE(config.find("url = \"https://api.pushover.net/1/messages.json\"\n"), std::string::npos);
    EXPECT_NE(config.find("proto = \"=https\"\n"), std::string::npos);
    EXPECT_NE(config.find("header = \"Content-Type: application/x-www-form-urlencoded\"\n"), std::string::npos);
    EXPECT_NE(config.find("data-binary = \"message=a \\\"b\\\" \\\\ c\\nd\"\n"), std::string::npos);
    EXPECT_NE(config.find("max-time = 20\n"), std::string::npos);
    EXPECT_NE(config.find("write-out = \"\\n%{http_code}\"\n"), std::string::npos);
    EXPECT_NE(config.find("header = \"Access-Token: k \\\"1\\\"\"\n"), std::string::npos);
    // http:// only for a server of the user's own (Gotify, ntfy, a webhook).
    const auto local =
        platform::curl_config({"http://gotify.lan/message", "application/json", "{}", {}, true}, timeout);
    EXPECT_NE(local.find("proto = \"=https,http\"\n"), std::string::npos);
    // A GET (the update check's): no body, packed on its way, followed only to https.
    platform::HttpRequest get;
    get.url = "https://a.example/list";
    get.get = true;
    const std::string asking = platform::curl_config(get, std::chrono::seconds(8));
    EXPECT_NE(asking.find("compressed\nlocation\nproto-redir = \"=https\"\n"), std::string::npos);
    EXPECT_EQ(asking.find("data-binary"), std::string::npos);
    EXPECT_EQ(asking.find("Content-Type"), std::string::npos);
    EXPECT_EQ(config.find("location"), std::string::npos);
    EXPECT_NE(config.find("user-agent = \"VideoMetricsLab/2.7\"\n"), std::string::npos);
    EXPECT_EQ(config.find("proxy"), std::string::npos);
    const auto proxied =
        platform::curl_config(post, timeout, platform::CurlProxy{"http://proxy.lan:3128", "me", "p\"w"});
    EXPECT_NE(proxied.find("proxy = \"http://proxy.lan:3128\"\n"), std::string::npos);
    EXPECT_NE(proxied.find("proxy-user = \"me:p\\\"w\"\n"), std::string::npos);
    const auto direct = platform::curl_config(post, timeout, platform::CurlProxy{});
    EXPECT_NE(direct.find("noproxy = \"*\"\n"), std::string::npos);
}

#ifdef __linux__
// A missing child must release the writer even when the request exceeds pipe capacity.
TEST(CliNotify, FailedLaunchDoesNotTrapALargeRequest) {
    const test::Folder empty;
    const test::ScopedVariable search("PATH", empty.path().string());
    const auto reply = platform::http_send({"https://example.invalid", "application/json", std::string(1024 * 1024, 'a'), {}, false},
                                           std::chrono::seconds(5));
    EXPECT_EQ(reply.status, 0);
    EXPECT_EQ(reply.error, "curl was not found: it sends the app's requests");
}
#endif

}  // namespace
}  // namespace vml::cli

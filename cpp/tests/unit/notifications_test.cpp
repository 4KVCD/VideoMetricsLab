// Notifications when a run ends: the message its templates make, when one
// is wanted, the requests to each service, what an error may show, and the
// secrets' storage.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/notifications.h"
#include "vml/settings.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Headers = std::vector<std::pair<std::string, std::string>>;

ScoreStats stats_of(double mean, double minimum, double worst_1) {
    ScoreStats stats;
    stats.count = 100;
    stats.mean = mean;
    stats.median = mean;
    stats.minimum = minimum;
    stats.maximum = 100.0;
    stats.worst_1_percent = worst_1;
    return stats;
}

NotifiedRun sample_run() {
    NotifiedRun run;
    run.outcome = RunOutcome::finished_with_failures;
    run.outcome_text = "Finished with failures";
    run.seconds = 3725.4;
    run.reference = "reference.mkv";
    run.app = "VideoMetricsLab 2.7";
    NotifiedVideo first{"encode-a.mkv", "Scored", true, 1440, {}};
    first.metrics = {{"vmaf", stats_of(95.214, 80.1, 88.2)}, {"psnr", stats_of(44.1, 38.0, 40.0)}};
    NotifiedVideo second{"encode-b.mkv", "Failed: the file ends early", false, 0, {}, true};
    run.videos = {first, second};
    return run;
}

// An error's text loses a webhook's URL and its path, with or without the
// query: the path holds the token (the window's notifier quoted Qt's text
// with only the whole URL taken out).
TEST(Notifications, AnErrorLosesTheWebhooksURLAndPath) {
    const std::string url = "https://discord.com/api/webhooks/1/secret?wait=true";
    EXPECT_EQ(without_secret_url("Error transferring " + url + " - server replied", url, "Discord"),
              "Error transferring Discord - server replied");
    EXPECT_EQ(without_secret_url("POST /api/webhooks/1/secret?wait=true failed", url, "Discord"),
              "POST Discord failed");
    EXPECT_EQ(without_secret_url("path /api/webhooks/1/secret: refused", url, "Discord"), "path Discord: refused");
    EXPECT_EQ(without_secret_url("Host discord.com not found", url, "Discord"), "Host discord.com not found");
    EXPECT_EQ(without_secret_url("timed out", "https://api.pushover.net", "Pushover"), "timed out");
    // A key in the query alone: the URL's path, "/", is no secret.
    EXPECT_EQ(without_secret_url("HTTP 404: Cannot POST / (a/b)", "https://hook.example/?token=secret1", "Webhook"),
              "HTTP 404: Cannot POST / (a/b)");
    EXPECT_EQ(without_secret_url("POST /?token=secret1 failed", "https://hook.example/?token=secret1", "Webhook"),
              "POST Webhook failed");
}

// The Standard message, and fields of every kind: the run's, each video's,
// a metric's statistics, scores in the app's own format and units; a
// failed video's scores are its status, which {result}, its old name in
// templates saved with it, still fills; unknown fields and stray braces
// stay as typed; a single-line video line joins videos line by line.
TEST(Notifications, TemplatesFillInTheRun) {
    const NotifiedRun run = sample_run();
    EXPECT_EQ(render_notification(standard_notification_title, run, standard_notification_video_line),
              "VideoMetricsLab 2.7: Finished with failures");
    EXPECT_EQ(render_notification(standard_notification_message, run, standard_notification_video_line),
              "reference.mkv\n1:02:05\n\n"
              "encode-a.mkv\nVMAF v0.6.1 95.21 · PSNR 44.10 dB\n\n"
              "encode-b.mkv\nFailed: the file ends early");
    EXPECT_EQ(render_notification("{videos}", run, "{name}: {vmaf.min} / {vmaf.worst_1} / {ssim} ({frames})"),
              "encode-a.mkv: 80.10 / 88.20 / — (1440)\nencode-b.mkv: — / — / — (0)");
    EXPECT_EQ(render_notification("{videos}", run, "{name}: {status} / {result}"),
              "encode-a.mkv: Scored / Scored\nencode-b.mkv: Failed: the file ends early / Failed: the file ends early");
    EXPECT_EQ(render_notification("{scored_count} of {video_count}, {failed_count} failed", run, ""),
              "1 of 2, 1 failed");
    // A video a cancelled run never started is neither scored nor failed.
    NotifiedRun cancelled = run;
    cancelled.videos.push_back({"encode-c.mkv", "Not started", false, 0, {}});
    EXPECT_EQ(render_notification("{scored_count} of {video_count}, {failed_count} failed", cancelled, ""),
              "1 of 3, 1 failed");
    EXPECT_EQ(render_notification("{nope} {vmaf} {a{outcome}} }{", run, ""),
              "{nope} {vmaf} {aFinished with failures} }{");
    // A video line left empty: no videos in the message.
    EXPECT_EQ(render_notification("{outcome}{videos}", run, ""), "Finished with failures");
}

// A message only with a service on, for the outcomes asked for, for runs at
// least as long as asked; a service on without its keys is no reason to
// skip it (plan_notification says it).
TEST(Notifications, SkippedOnlyAsAsked) {
    Settings settings;
    EXPECT_EQ(notification_skipped(settings, RunOutcome::finished, 600), NotificationSkip::no_service);
    settings.pushover_enabled = true;  // without its keys
    EXPECT_EQ(notification_skipped(settings, RunOutcome::finished, 0), std::nullopt);
    settings.notify_cancelled = false;
    EXPECT_EQ(notification_skipped(settings, RunOutcome::cancelled, 600), NotificationSkip::outcome_off);
    EXPECT_EQ(notification_skipped(settings, RunOutcome::finished_with_failures, 600), std::nullopt);
    settings.notify_min_minutes = 10;
    EXPECT_EQ(notification_skipped(settings, RunOutcome::finished, 599), NotificationSkip::too_short);
    EXPECT_EQ(notification_skipped(settings, RunOutcome::finished, 600), std::nullopt);
    EXPECT_EQ(run_outcome(true, true), RunOutcome::cancelled);
    EXPECT_EQ(run_outcome(false, true), RunOutcome::finished_with_failures);
    EXPECT_EQ(run_outcome(false, false), RunOutcome::finished);
}

// A service that asks to wait before sending again (Discord's 429) gets it
// once more, after that wait, only once; a stop during the wait ends it
// without sending again. Its keys never show in what is said.
TEST(Notifications, SentAgainOnceWhenAskedToWait) {
    NotificationRequest request;
    request.service = "Discord";
    request.url = "https://discord.com/api/webhooks/1/secret";
    std::vector<platform::HttpResponse> answers;
    int posts = 0;
    const NotificationPost post = [&](const platform::HttpRequest& asked, const std::function<bool()>&) {
        EXPECT_EQ(asked.user_agent, "VideoMetricsLab/" VML_VERSION);
        return answers.at(static_cast<std::size_t>(posts++));
    };
    const platform::HttpResponse wait{429, R"({"retry_after": 0})", ""};
    answers = {wait, {204, "", ""}};
    EXPECT_TRUE(send_notification(request, nullptr, post).sent);
    EXPECT_EQ(posts, 2);
    posts = 0;
    answers = {wait, wait};
    const NotificationAnswer refused = send_notification(request, nullptr, post);
    EXPECT_EQ(posts, 2);
    EXPECT_EQ(refused.error, "HTTP 429: {\"retry_after\": 0}");
    posts = 0;
    answers = {wait};
    const NotificationAnswer stopped = send_notification(request, [] { return true; }, post);
    EXPECT_EQ(posts, 1);
    EXPECT_TRUE(stopped.stopped);
    EXPECT_FALSE(stopped.sent);
    posts = 0;
    answers = {{0, "", "Could not connect to https://discord.com/api/webhooks/1/secret"}};
    EXPECT_EQ(send_notification(request, nullptr, post).error, "Could not connect to Discord");
}

// Pushover's form: encoded, priority kept in range, a title and message cut
// to its limits by characters, an empty message replaced.
TEST(Notifications, PushoverRequest) {
    const NotificationRequest request = pushover_request("u k", "t&k", 5, "Done", "a+b=c é", "fallback");
    EXPECT_EQ(request.url, "https://api.pushover.net/1/messages.json");
    EXPECT_EQ(request.content_type, "application/x-www-form-urlencoded");
    EXPECT_EQ(request.body, "token=t%26k&user=u%20k&message=a%2Bb%3Dc%20%C3%A9&priority=1&title=Done");
    EXPECT_NE(pushover_request("u", "t", 0, "", " ", "Finished").body.find("message=Finished"), std::string::npos);
    const std::string long_text(2000, 'x');
    const NotificationRequest cut = pushover_request("u", "t", 0, "", long_text, "");
    EXPECT_NE(cut.body.find("message=" + std::string(1023, 'x') + "%E2%80%A6&"), std::string::npos);
    EXPECT_EQ(cut_to_characters("éééé", 3), "éé…");
    EXPECT_EQ(cut_to_characters("ééé", 3), "ééé");
}

// Discord: only to a Discord webhook; an embed coloured by the outcome,
// mentioning no one.
TEST(Notifications, DiscordRequest) {
    EXPECT_TRUE(is_discord_webhook("https://discord.com/api/webhooks/123/abc"));
    EXPECT_TRUE(is_discord_webhook("https://discordapp.com/api/webhooks/123/abc"));
    EXPECT_FALSE(is_discord_webhook("http://discord.com/api/webhooks/123/abc"));
    EXPECT_FALSE(is_discord_webhook("https://discord.com.example.org/api/webhooks/123/abc"));
    EXPECT_FALSE(is_discord_webhook("https://example.org/api/webhooks/123/abc"));
    EXPECT_FALSE(is_discord_webhook("https://discord.com/api/webhooks/"));
    const NotificationRequest request =
        discord_request("https://discord.com/api/webhooks/1/a", "Title", "@everyone done", RunOutcome::cancelled,
                        "VideoMetricsLab 2.7", "2026-11-19T20:00:00Z", "Cancelled");
    EXPECT_EQ(request.content_type, "application/json");
    const Json body = Json::parse(request.body);
    EXPECT_EQ(body.at("embeds"), Json::array({{{"title", "Title"}, {"description", "@everyone done"},
                                                {"color", 0x95A5A6}, {"footer", {{"text", "VideoMetricsLab 2.7"}}},
                                                {"timestamp", "2026-11-19T20:00:00Z"}}}));
    EXPECT_EQ(body.at("allowed_mentions"), (Json{{"parse", Json::array()}}));
    const Json empty = Json::parse(
        discord_request("https://discord.com/api/webhooks/1/a", "", "", RunOutcome::finished, "", "", "Finished")
            .body);
    EXPECT_EQ(empty.at("embeds").at(0).at("title"), "Finished");
}

// A request to each service that is on, or to the one Send test names;
// keys that cannot be read back, a missing key or an address a service
// doesn't take send nothing, and say so.
TEST(Notifications, PlanSendsToTheServicesOn) {
    Settings settings;
    settings.pushover_enabled = true;
    settings.pushover_user = "user";
    settings.pushover_token = "token";
    settings.discord_webhook = "https://discord.com/api/webhooks/1/a";  // off
    const NotifiedRun run = sample_run();
    NotificationPlan plan = plan_notification(settings, run, "");
    ASSERT_EQ(plan.requests.size(), 1u);
    EXPECT_EQ(plan.requests[0].service, "Pushover");
    EXPECT_NE(plan.requests[0].body.find("title=VideoMetricsLab%202.7%3A%20Finished%20with%20failures"),
              std::string::npos);
    plan = plan_notification(settings, run, "", "Discord");
    ASSERT_EQ(plan.requests.size(), 1u);
    EXPECT_EQ(plan.requests[0].service, "Discord");
    settings.discord_enabled = true;
    settings.discord_webhook = "https://example.org/hook";
    settings.pushover_token = "dpapi:AAAA";  // another user's
    plan = plan_notification(settings, run, "");
    EXPECT_TRUE(plan.requests.empty());
    EXPECT_EQ(plan.bad_address, std::vector<std::string>{"Discord"});
    EXPECT_EQ(plan.unreadable, std::vector<std::string>{"Pushover"});
    settings.pushover_token.clear();
    EXPECT_EQ(plan_notification(settings, run, "").incomplete, std::vector<std::string>{"Pushover"});

    // The other services: each on its own, with what it needs, or not.
    Settings others;
    others.gotify_enabled = others.ntfy_enabled = others.pushbullet_enabled = others.slack_enabled =
        others.telegram_enabled = others.webhook_enabled = true;
    others.gotify_url = "http://192.168.1.5:8080";
    others.gotify_token = "gtoken";
    others.ntfy_topic = "vml_runs";
    others.pushbullet_token = "ptoken";
    others.slack_webhook = "https://hooks.slack.com/services/T1/B2/c3";
    others.telegram_token = "123:abc";
    others.telegram_chat = "-100200";
    others.webhook_url = "https://example.org/hook";
    plan = plan_notification(others, run, "");
    std::vector<std::string> sent;
    for (const NotificationRequest& request : plan.requests) {
        sent.push_back(request.service);
    }
    EXPECT_EQ(sent, (std::vector<std::string>{"Gotify", "ntfy", "Pushbullet", "Slack", "Telegram", "Webhook"}));
    others.telegram_chat.clear();
    others.ntfy_topic = "not a topic";
    others.slack_webhook = "https://example.org/services/T1";
    others.webhook_header = "no colon";
    plan = plan_notification(others, run, "");
    EXPECT_EQ(plan.incomplete, std::vector<std::string>{"Telegram"});
    EXPECT_EQ(plan.bad_address, (std::vector<std::string>{"ntfy", "Slack", "Webhook"}));
    others.webhook_header = " : no name";
    EXPECT_EQ(plan_notification(others, run, "", "Webhook").bad_address, std::vector<std::string>{"Webhook"});
    EXPECT_EQ(notification_skipped(others, RunOutcome::finished, 0), std::nullopt);
}

// Each service's request: where, its headers, and a body it takes, cut to
// its limits.
TEST(Notifications, EachServicesRequest) {

    const NotificationRequest gotify = gotify_request("http://gotify.lan/", "tok", 12, "Title", "Body", "Done");
    EXPECT_EQ(gotify.url, "http://gotify.lan/message");
    EXPECT_TRUE(gotify.plain_http);
    EXPECT_EQ(gotify.headers, (Headers{{"X-Gotify-Key", "tok"}}));
    EXPECT_EQ(Json::parse(gotify.body),
              (Json{{"title", "Title"}, {"message", "Body"}, {"priority", 10}}));

    const NotificationRequest ntfy = ntfy_request("https://ntfy.sh", "vml_runs", "tk_1", 9, RunOutcome::cancelled,
                                                  "Title", std::string(5000, 'x'), "Cancelled");
    EXPECT_EQ(ntfy.url, "https://ntfy.sh/");  // JSON is published to the root
    EXPECT_EQ(ntfy.headers, (Headers{{"Authorization", "Bearer tk_1"}}));
    EXPECT_EQ(Json::parse(ntfy.body),
              (Json{{"topic", "vml_runs"}, {"priority", 5}, {"title", "Title"},
                    {"tags", {"no_entry_sign"}}, {"message", std::string(4093, 'x') + "…"}}));
    EXPECT_TRUE(ntfy_request("https://ntfy.sh", "t", "", 3, RunOutcome::finished, "", "m", "").headers.empty());

    const NotificationRequest pushbullet = pushbullet_request("ptok", "dev1", "", "Body", "Finished");
    EXPECT_EQ(pushbullet.url, "https://api.pushbullet.com/v2/pushes");
    EXPECT_EQ(pushbullet.headers, (Headers{{"Access-Token", "ptok"}}));
    EXPECT_EQ(Json::parse(pushbullet.body),
              (Json{{"type", "note"}, {"title", "Finished"}, {"body", "Body"}, {"device_iden", "dev1"}}));

    // Slack: plain text, so "<!channel>" or "*" are not markup; 3000 a section.
    const std::string long_text = "<!channel> " + std::string(6000, 'y');
    const Json slack = Json::parse(slack_request("https://hooks.slack.com/services/a", "Done", long_text, "").body);
    EXPECT_EQ(slack.at("text"), "Done");
    const auto block = [](const char* type, const std::string& text) {
        return Json{{"type", type}, {"text", {{"type", "plain_text"}, {"text", text}}}};
    };
    EXPECT_EQ(slack.at("blocks"), Json::array({block("header", "Done"), block("section", long_text.substr(0, 3000)),
                                              block("section", long_text.substr(3000, 3000)),
                                              block("section", long_text.substr(6000))}));
    EXPECT_TRUE(is_slack_webhook("https://hooks.slack.com/services/T1/B2/c3"));
    EXPECT_FALSE(is_slack_webhook("https://hooks.slack.com.example.org/x"));

    // Telegram: the title bold, the rest as text, <, > and & as entities.
    const NotificationRequest telegram = telegram_request("123:abc", "-100200", true, "A & B", "x < y", "");
    EXPECT_EQ(telegram.url, "https://api.telegram.org/bot123:abc/sendMessage");
    EXPECT_EQ(Json::parse(telegram.body),
              (Json{{"text", "<b>A &amp; B</b>\nx &lt; y"}, {"parse_mode", "HTML"}, {"chat_id", "-100200"},
                    {"disable_notification", true}, {"link_preview_options", {{"is_disabled", true}}}}));

    // The webhook: the run as JSON, and its header, on one line.
    const NotifiedRun run = sample_run();
    const NotificationRequest webhook = webhook_request("http://ha.lan:8123/api/webhook/vml", " X-Key : s3 \r\n",
                                                        run, "Title", "Body", "2026-11-21T12:00:00Z");
    EXPECT_TRUE(webhook.plain_http);
    EXPECT_EQ(webhook.headers, (Headers{{"X-Key", "s3 "}}));
    const Json hook = Json::parse(webhook.body);
    EXPECT_EQ(hook.at("event"), "run_ended");
    EXPECT_EQ(hook.at("outcome"), "finished_with_failures");
    EXPECT_EQ(hook.at("duration_seconds"), 3725);
    EXPECT_EQ(hook.at("finished_at"), "2026-11-21T12:00:00Z");
    const auto& videos = hook.at("videos");
    ASSERT_EQ(videos.size(), 2U);
    EXPECT_EQ(videos.at(0).at("metrics").at("vmaf").at("mean"), 95.214);
    EXPECT_EQ(videos.at(1).at("scored"), false);
    EXPECT_EQ(videos.at(1).at("failed"), true);
    EXPECT_EQ(videos.at(1).at("metrics"), Json::object());
    EXPECT_TRUE(is_server_url("http://192.168.1.5:8080"));
    EXPECT_FALSE(is_server_url("ftp://example.org"));
    EXPECT_FALSE(is_server_url("https://"));
    EXPECT_TRUE(is_ntfy_topic("vml_runs-2"));
    EXPECT_FALSE(is_ntfy_topic(std::string(65, 'a')));
}

// Discord: each test video a field where the message lists them and they
// fit, the mention notifying only whom it names, silence without one, and
// the User-Agent Discord asks for.
TEST(Notifications, ServiceLimitsRespectUtf8AndMentionBoundaries) {
    EXPECT_EQ(cut_to_characters("é漢🎲z", 3), "é漢…");
    EXPECT_EQ(cut_to_characters("é漢🎲", 3), "é漢🎲");
    EXPECT_TRUE(cut_to_characters("x", 0).empty());
    const auto large = std::string(4092, 'x') + "🎲rest";
    const auto request = ntfy_request("https://example.invalid", "work", "", 20, RunOutcome::cancelled, "", large, "");
    const auto body = Json::parse(request.body);
    EXPECT_EQ(body.at("message"), std::string(4092, 'x') + "…");
    EXPECT_EQ(body.at("priority"), 5);
    EXPECT_EQ(body.at("tags")[0], "no_entry_sign");
    const auto slack = Json::parse(slack_request("https://hooks.slack.com/none", "", std::string(30001, 'x'), "F").body);
    EXPECT_EQ(slack.at("blocks").size(), 11u);
    EXPECT_TRUE(slack.at("blocks").back().at("text").at("text").get<std::string>().ends_with("…"));
    const auto discord = [](const std::string& mention) {
        DiscordOptions options;
        options.mention = mention;
        return Json::parse(discord_request("https://discord.com/api/webhooks/a", "", "text",
            RunOutcome::finished, "", "", "", options).body).at("allowed_mentions");
    };
    EXPECT_EQ(discord("<@!912>").at("users")[0], "912");
    EXPECT_TRUE(discord("<@!x>").at("parse").empty());
    EXPECT_EQ(discord("@here").at("parse")[0], "everyone");
}

TEST(Notifications, DiscordFieldsMentionsAndSilence) {
    Settings settings;
    settings.discord_enabled = true;
    settings.discord_webhook = "https://discord.com/api/webhooks/1/a";
    settings.discord_mention = "<@&42>";
    NotifiedRun run = sample_run();  // finished with failures
    const auto discord = [&] {
        const auto plan = plan_notification(settings, run, "");
        EXPECT_EQ(plan.requests.size(), 1U);
        const auto& request = plan.requests.at(0);
        EXPECT_EQ(request.service, "Discord");
        EXPECT_EQ(request.headers, (Headers{{"User-Agent", "DiscordBot (https://github.com/4KVCD/VideoMetricsLab, 2.7)"}}));
        return Json::parse(request.body);
    };
    const auto body = discord();
    const auto& embed = body.at("embeds").at(0);
    EXPECT_EQ(embed.at("description"), "reference.mkv\n1:02:05");
    EXPECT_EQ(embed.at("fields"), Json::array({
        {{"name", "encode-a.mkv"}, {"value", "VMAF v0.6.1 95.21 · PSNR 44.10 dB"}, {"inline", false}},
        {{"name", "encode-b.mkv"}, {"value", "Failed: the file ends early"}, {"inline", false}}}));
    EXPECT_EQ(body.at("content"), "<@&42>");
    EXPECT_EQ(body.at("allowed_mentions"), (Json{{"parse", Json::array()}, {"roles", {"42"}}}));
    EXPECT_FALSE(body.contains("flags"));

    // A run that finished: no mention for "problems", so silent.
    run.outcome = RunOutcome::finished;
    settings.discord_silent = true;
    const auto silent = discord();
    EXPECT_FALSE(silent.contains("content"));
    EXPECT_EQ(silent.at("flags"), 4096);
    // More videos than Discord takes as fields: the message as text.
    run.videos.resize(30, run.videos.front());
    const auto many = discord().at("embeds").at(0);
    EXPECT_FALSE(many.contains("fields"));
    EXPECT_NE(many.at("description").get<std::string>().find("encode-a.mkv"), std::string::npos);
    // A message that lists no videos: no fields either.
    run.videos.resize(1);
    settings.notify_message = "{duration}";
    const auto duration = discord().at("embeds").at(0);
    EXPECT_FALSE(duration.contains("fields"));
    EXPECT_EQ(duration.at("description"), "1:02:05");
}

// What an error or an answer shows loses every key: a header's token, and
// a token in the URL's path; each service's own words are found in its
// answer; a 429 says how long to wait.
TEST(Notifications, ErrorsLoseEveryKey) {
    const NotificationRequest gotify = gotify_request("https://g.lan", "sekrit", 5, "t", "m", "");
    EXPECT_EQ(without_secrets("refused: key sekrit", gotify), "refused: key Gotify");
    const NotificationRequest telegram = telegram_request("123:abc", "1", false, "t", "m", "");
    EXPECT_EQ(without_secrets("POST /bot123:abc/sendMessage failed", telegram), "POST Telegram failed");
    // A header value too short to be a key, and to be told from other words.
    const NotificationRequest webhook = webhook_request("https://h.lan/x", "X-Key: 1", sample_run(), "t", "m", "");
    EXPECT_EQ(without_secrets("HTTP 401", webhook), "HTTP 401");
    const auto keyed = webhook_request("https://h.lan/x", "X-Key: abc123", sample_run(), "t", "m", "");
    EXPECT_EQ(without_secrets("refused abc123", keyed), "refused Webhook");
    EXPECT_EQ(service_answer(R"({"ok":false,"error_code":400,"description":"Bad Request: chat not found"})"),
              "Bad Request: chat not found");
    EXPECT_EQ(service_answer(R"({"error":{"type":"invalid_request","message":"Access token is missing"}})"),
              "Access token is missing");
    EXPECT_EQ(service_answer(R"({"error":"Unauthorized","errorCode":401,"errorDescription":"bad token"})"),
              "bad token");
    EXPECT_EQ(service_answer(R"({"errors":["user key is invalid"],"status":0})"), "user key is invalid");
    EXPECT_EQ(service_answer("invalid_payload"), "invalid_payload");
    EXPECT_EQ(retry_after(429, R"({"message":"You are being rate limited.","retry_after":0.5,"global":false})"),
              0.5);
    EXPECT_EQ(retry_after(400, R"({"retry_after":0.5})"), std::nullopt);
    EXPECT_EQ(retry_after(429, "slow down"), std::nullopt);
}

TEST(Notifications, ErrorsKeepStatusButHideEchoedTopicsAndEncodedKeys) {
    for (const std::string topic : {"privateTopic668", "q7z", "403"}) {
        SCOPED_TRACE(topic);
        const auto request = ntfy_request("https://push.invalid", topic, "bearerKey179", 3,
                                          RunOutcome::finished, "Ready", "Done", "");
        const auto denied = send_notification(request, {}, [&](const auto&, const auto&) {
            return platform::HttpResponse{403, Json{{"error", topic + " denied bearerKey179"}}.dump(), ""};
        });
        EXPECT_EQ(denied.error, "HTTP 403: ntfy denied ntfy");
    }

    const auto form = pushover_request("key+user", "tok&42", 0, "Ready", "Done", "");
    const auto rejected = send_notification(form, {}, [](const auto& sent, const auto&) {
        EXPECT_NE(sent.body.find("key%2Buser"), std::string::npos);
        EXPECT_NE(sent.body.find("tok%2642"), std::string::npos);
        return platform::HttpResponse{400, R"({"errors":["bad tok%2642 for key%2Buser"]})", ""};
    });
    EXPECT_EQ(rejected.error, "HTTP 400: bad Pushover for Pushover");

    // Clipping the reply first would leave a prefix of the encoded token visible.
    EXPECT_EQ(service_answer(std::string(195, 'x') + "tok%2642", form), std::string(195, 'x') + "Pusho");
}

// A secret kept as it is, or encrypted where the system can, and read back
// either way; one that cannot be read back is nothing, not its stored text.
TEST(Notifications, SecretsStoredAsChosen) {
    EXPECT_EQ(stored_secret("abc", false), "abc");
    EXPECT_EQ(secret_of("abc"), "abc");
    EXPECT_EQ(stored_secret("", true), "");
    const std::string sealed = stored_secret("https://discord.com/api/webhooks/1/abc", true);
    if (secrets_can_be_encrypted()) {
        EXPECT_TRUE(secret_is_encrypted(sealed));
        EXPECT_EQ(sealed.find("discord"), std::string::npos);
        EXPECT_EQ(secret_of(sealed), "https://discord.com/api/webhooks/1/abc");
        EXPECT_EQ(secret_of("dpapi:AAAA"), std::nullopt);
    } else {
        EXPECT_EQ(sealed, "https://discord.com/api/webhooks/1/abc");
    }
}

}  // namespace
}  // namespace vml

// Settings controls, immediate saves and interactions with a running comparison.
#include <QAbstractItemView>
#include <QAccessible>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateEdit>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFutureWatcher>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPalette>
#include <QPlainTextEdit>
#include <QPromise>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QSignalSpy>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QStyleFactory>
#include <QTabWidget>
#include <QVBoxLayout>
#include <QTest>
#include <QtTest/qtestwheel.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app_dialog.h"
#include "dialogs.h"
#include "fake_hosts.h"
#include "file_writes.h"
#include "in_place_name.h"
#include "layout_widgets.h"
#include "metric_list.h"
#include "saved_deletion.h"
#include "saved_score_details.h"
#include "saved_scores.h"
#include "segment_rules_editor.h"
#include "settings_panel.h"
#include "test_scopes.h"
#include "test_session.h"
#include "vml/ffmpeg_tools.h"
#include "vml/metrics.h"
#include "vml/notifications.h"
#include "vml/saved_results.h"
#include "vml/segment_profiles.h"
#include "vml/settings.h"
#include "vml/settings_transfer.h"
#include "widgets.h"
#include "window_helpers.h"

namespace vml::app {

class SettingsPanelTest : public ::testing::Test {
protected:
    Settings settings;
    FileWrites writes{test_session().writes()};
    Dialogs dialogs = standard_dialogs(nullptr);
    FakeSettingsHost host;

    SettingsPanel open_panel() { return SettingsPanel(settings, writes, dialogs, host); }

    // Supply completed replies for cancellation and writer-failure cases.
    static void count(SettingsPanel& panel, CacheSummary summary) {
        panel.counted_folder_ = panel.cache_folder();
        panel.deletion_folder_ = panel.counted_folder_;
        QPromise<CacheSummary> result;
        result.start();
        result.addResult(std::move(summary));
        result.finish();
        panel.counting_->setFuture(result.future());
        panel.wait_for_count();
    }

    static void expect_no_delete(SettingsPanel& panel, const std::vector<SavedComparison>& listed) {
        panel.ask_and_delete(listed);
        EXPECT_FALSE(panel.cleared_);
    }

    static void finish(SettingsPanel& panel, std::optional<ClearedResults> outcome) {
        panel.cleared_ = std::make_shared<std::optional<ClearedResults>>(std::move(outcome));
        emit panel.file_writes_.became_idle();
        panel.wait_for_count();
    }
};

namespace {

TEST_F(SettingsPanelTest, RunLocksOnlyItsControlsAcrossSections) {
    auto panel = open_panel();
    auto* tabs = panel.sections;
    ASSERT_TRUE(panel.isAncestorOf(panel.run_lock_note));
    const std::vector<QList<QWidget*>> pages{
        {panel.ffmpeg_edit, panel.decoded_videos}, {panel.keyboard_shortcuts},
        {panel.system_accent, panel.accent_hex}, {panel.default_gpu, panel.more_gpu_at_once},
        {panel.weak_profile}, {panel.cache_edit, panel.use_cache, panel.saved_versions_used},
        {panel.export_edit, panel.log_label}, {panel.notify_services, panel.notify_preview}};
    ASSERT_EQ(tabs->count(), static_cast<int>(pages.size()));
    int tallest = 0;
    int minimum = 0;
    for (int i = 0; i < tabs->count(); ++i) {
        tabs->setCurrentIndex(i);
        auto* page = tabs->currentWidget();
        for (auto* control : pages[static_cast<std::size_t>(i)]) {
            EXPECT_TRUE(page->isAncestorOf(control)) << i;
        }
        EXPECT_FALSE(page->isAncestorOf(panel.run_lock_note));
        tallest = std::max(tallest, panel.heightForWidth(900));
        minimum = std::max(minimum, page->minimumSizeHint().height());
    }
    for (int i : {0, 4}) {  // Short pages can shrink independently.
        tabs->setCurrentIndex(i);
        EXPECT_GE(tabs->minimumSizeHint().height(), tabs->currentWidget()->minimumSizeHint().height());
        EXPECT_LT(tabs->minimumSizeHint().height(), minimum);
        EXPECT_LT(panel.heightForWidth(900), tallest);
    }

    // F5 commits the folder. An automatic run locks it while typing and commits on unlock.
    const test::Folder folder;
    tabs->setCurrentIndex(0);
    panel.show();
    panel.activateWindow();
    QApplication::processEvents();
    panel.show_saved_results_section();
    panel.cache_edit->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), panel.cache_edit);
    panel.cache_edit->setText(text_of(folder / "a"));
    panel.commit_typed_folders();
    EXPECT_EQ(settings.cache_dir, platform::path_text(folder / "a"));
    QTest::keyClicks(panel.cache_edit, "b");
    auto* import_button = panel.findChild<QPushButton*>("importSettingsButton");
    ASSERT_NE(import_button, nullptr);
    const QList<QWidget*> locked{panel.ffmpeg_edit, panel.cache_edit, panel.delete_button, panel.delete_scope,
                                 panel.delete_days, panel.delete_from, panel.delete_to, import_button};
    panel.delete_button->setToolTip("own");
    for (bool running : {true, false}) {
        panel.set_run_active(running);
        for (auto* control : locked) {
            EXPECT_EQ(control->isEnabled(), !running) << control->objectName().toStdString();
        }
        EXPECT_TRUE(panel.export_edit->isEnabled());
        EXPECT_EQ(panel.run_lock_note->isVisibleTo(&panel), running);
        EXPECT_FALSE(panel.delete_button->toolTip().isEmpty());
        EXPECT_EQ(panel.delete_button->toolTip() == "own", !running);
        EXPECT_EQ(settings.cache_dir, platform::path_text(folder / (running ? "a" : "ab")));
    }
    EXPECT_FALSE(panel.run_lock_note->text().isEmpty());
    panel.wait_for_count();
}

using Scope = SettingsPanel::DeleteScope;

void select_scope(SettingsPanel& panel, Scope scope) {
    panel.delete_scope->setCurrentIndex(panel.delete_scope->findData(QVariant::fromValue(scope)));
}

TEST_F(SettingsPanelTest, DeleteClearsCropAnswersOnlyForTheWholeCache) {
    const test::SavedScores saved;
    settings.cache_dir = platform::path_text(saved.cache);
    auto panel = open_panel();
    dialogs.message = [](const Message&) { return MessageAnswer{0, false}; };
    const auto score = saved.save("t.mkv");
    const auto crops = saved.folder.write("cache/black_bars.json", "{}");
    const auto rate = saved.folder.write("cache/bitrate/source.json", "{}");
    panel.refresh_status();
    panel.wait_for_count();
    QSignalSpy cleared(&panel, &SettingsPanel::saved_results_cleared);
    for (const auto scope : {Scope::between, Scope::all}) {
        select_scope(panel, scope);
        panel.delete_button->click();
        panel.wait_for_deletion_count();
        test_session().writes().wait_until_idle();
        QCoreApplication::sendPostedEvents(&writes);
        panel.wait_for_count();
        EXPECT_FALSE(std::filesystem::exists(score));
        EXPECT_EQ(std::filesystem::exists(crops), scope == Scope::between);
        // After the date-filtered delete only cached metadata remains.
        EXPECT_EQ(std::filesystem::exists(rate), scope == Scope::between);
        EXPECT_EQ(cleared.count(), scope == Scope::between ? 1 : 2);
    }
}

TEST_F(SettingsPanelTest, DeletePreviewsTheSelectionAndRechecksTheRunAfterConfirmation) {
    const test::Folder folder;
    settings.cache_dir = platform::path_text(folder / "cache");
    auto panel = open_panel();
    SavedComparison first;
    SavedComparison last;
    first.saved = std::chrono::sys_days(std::chrono::year{2024} / 1 / 10);
    first.bytes = 2048;
    first.reference_found = false;
    last.saved = first.saved + std::chrono::days(3);
    last.bytes = 1024;
    // The extra KB of bitrate readings is removed only when clearing everything.
    count(panel, {4096, {{"b", last.saved, last.bytes}, {"a", first.saved, first.bytes}}});
    EXPECT_TRUE(panel.cache_summary->text().startsWith("2 saved results, 4 KB"));
    for (auto date : {first.saved, last.saved}) {
        EXPECT_TRUE(panel.cache_summary->text().contains(saved_date_text(date)));
    }
    EXPECT_EQ(panel.delete_button->property("vmlRole").toString(), "danger");
    EXPECT_FALSE(panel.delete_days->isHidden());
    EXPECT_TRUE(panel.delete_from->isHidden());

    // Include bitrate data only in the whole-cache warning. Cancel it, then start
    // a run while the one-day warning (one missing reference) is on screen.
    int prompts = 0;
    dialogs.message = [&](const Message& question) {
        const bool all = ++prompts == 1;
        EXPECT_EQ(question.kind, MessageKind::danger);
        EXPECT_EQ(question.default_button, 1);
        EXPECT_EQ(question.escape_button, 1);
        EXPECT_TRUE(question.headline.startsWith(all ? "2 saved results are deleted" : "1 saved result is deleted"));
        EXPECT_TRUE(question.text.startsWith(all ? "4 KB," : "2 KB,"));
        EXPECT_TRUE(question.text.contains("1 of them cannot be recalculated"));
        EXPECT_EQ(question.text.contains("bitrate readings"), all);
        EXPECT_EQ(question.text.contains("black-bar answers"), all);
        EXPECT_TRUE(question.text.contains(text_of(folder / "cache")));
        EXPECT_TRUE(question.text.contains(saved_date_text(first.saved)));
        EXPECT_EQ(question.text.contains(saved_date_text(last.saved)), all);
        if (!all) panel.set_run_active(true);
        return MessageAnswer{all ? 1 : 0, false};
    };
    select_scope(panel, Scope::all);
    EXPECT_EQ(panel.delete_preview->text(), "Would delete 2 saved results, 4 KB.");
    expect_no_delete(panel, {last, first});
    select_scope(panel, Scope::between);
    EXPECT_EQ(panel.delete_preview->text(), "Would delete 2 saved results, 3 KB.");
    panel.delete_to->setDate(panel.delete_from->date());
    EXPECT_EQ(panel.delete_preview->text(), "Would delete 1 saved result, 2 KB.");
    expect_no_delete(panel, {last, first});
    panel.set_run_active(false);
    expect_no_delete(panel, {last});
    EXPECT_EQ(panel.delete_preview->text(), "No saved results in that range: nothing deleted.");
    EXPECT_EQ(prompts, 2);

    QSignalSpy cleared(&panel, &SettingsPanel::saved_results_cleared);
    finish(panel, ClearedResults{1, {"locked"}});
    EXPECT_EQ(panel.delete_preview->text(), "Deleted 1 saved result. 1 saved result could not be deleted: "
                                            "one of its files may be open.");
    finish(panel, std::nullopt);  // Failed writes must not claim a deletion.
    EXPECT_EQ(panel.delete_preview->text(), "No saved results in that range.");
    EXPECT_EQ(cleared.count(), 2);
}

TEST_F(SettingsPanelTest, EachControlSavesExactlyItsOwnKeyAndValueOnce) {
    // A newer settings file can contain choices the panel does not offer.
    using Json = nlohmann::ordered_json;
    Json expected = Json::parse(settings.text());
    for (const auto* key : {"gpu", "language", "video_names", "saved_score_pick", "saved_score_device",
                            "saved_score_engine", "saved_score_versions", "export_graph_theme", "after_run_place",
                            "cvvdp_default_preset", "film_grain_default", "discord_mention_when", "theme",
                            "light_look", "dark_look", "graph_readout", "graph_readout_corner", "readout_text",
                            "graph_palette", "graph_line_width", "accent_colour"}) {
        expected[key] = std::string("future-") + key;
    }
    for (const auto* key : {"video_name_start", "video_name_end", "gotify_priority", "notify_min_minutes",
                            "compare_decoded_videos", "pushover_priority", "ntfy_priority"}) {
        expected[key] = 777;
    }
    expected["export_items"] = {"graphs", "future"};
    expected["export_formats"] = {"json", "future"};
    expected["quick_save_formats"] = {"csv", "future"};
    expected["saved_details_columns"] = {"min", "future"};
    expected["notify_secrets_encrypted"] = false;
    expected["align_by_content"] = false;
    expected["sync_metric_across_tabs"] = false;
    settings = Settings::from_object_text(expected.dump());
    expected = Json::parse(settings.text());
    auto panel = open_panel();
    int edits = 0;
    const auto saved = [&](const std::string& key, Json value) {
        SCOPED_TRACE(key);
        EXPECT_TRUE(expected.at(key) != value);
        expected.at(key) = std::move(value);
        auto actual = Json::parse(settings.text());
        EXPECT_TRUE(actual == expected) << Json::diff(expected, actual).dump();
        expected = std::move(actual);  // keep a failure local to the edit that caused it
        ++edits;
        EXPECT_EQ(host.saves, edits);
    };
    QSignalSpy restart(&panel, &SettingsPanel::restart_needed);
    QSignalSpy sync(&panel, &SettingsPanel::metric_sync_turned_on);
    const auto toggle = [&](QCheckBox* box, const std::string& key) {
        ASSERT_NE(box, nullptr) << key;
        const bool before = expected.at(key).get<bool>();
        EXPECT_EQ(box->isChecked(), before) << key;
        box->toggle();
        saved(key, !before);
    };
    EXPECT_FALSE(panel.align_whole_video->isEnabled());
    EXPECT_FALSE(panel.after_run_place->isEnabled());
    const std::vector<std::pair<QCheckBox*, const char*>> switches{
        {panel.align_by_content, "align_by_content"}, {panel.align_whole_video, "align_whole_video"},
        {panel.after_run_box, "after_run_export"}, {panel.use_cache, "use_cache"},
        {panel.recognise_remuxes, "recognise_test_remuxes"}, {panel.check_frame_counts, "check_frame_counts"},
        {panel.default_gpu, "default_gpu_decode"}, {panel.more_gpu_at_once, "more_gpu_metrics_at_once"},
        {panel.remember_position, "remember_window_position"}, {panel.remember_size, "remember_window_size"},
        {panel.remember_videos, "remember_videos"}, {panel.check_updates, "check_for_updates"},
        {panel.confirm_close, "confirm_close_during_run"}, {panel.keyboard_shortcuts, "keyboard_shortcuts"},
        {panel.readout_flip, "graph_readout_flip"}, {panel.sync_metric, "sync_metric_across_tabs"},
        {panel.notify_finished, "notify_finished"}, {panel.notify_with_failures, "notify_with_failures"},
        {panel.notify_cancelled, "notify_cancelled"}, {panel.discord_silent, "discord_silent"},
        {panel.telegram_silent, "telegram_silent"}};
    for (const auto& [box, key] : switches) {
        toggle(box, key);
    }
    EXPECT_TRUE(panel.align_whole_video->isEnabled());
    EXPECT_TRUE(panel.after_run_place->isEnabled());
    EXPECT_EQ(sync.count(), 1);
    EXPECT_EQ(restart.count(), 0);
    for (const auto& metric : metrics()) {
        if (metric.is_plane()) continue;
        const std::string key(metric.key);
        toggle(panel.default_metrics->box(key), "default_compute_" + key);
    }

    const std::vector<std::pair<QCheckBox*, std::string>> services{
        {panel.pushover_enabled, "pushover"}, {panel.discord_enabled, "discord"}, {panel.gotify_enabled, "gotify"},
        {panel.ntfy_enabled, "ntfy"}, {panel.pushbullet_enabled, "pushbullet"}, {panel.slack_enabled, "slack"},
        {panel.telegram_enabled, "telegram"}, {panel.webhook_enabled, "webhook"}};
    ASSERT_EQ(panel.notify_services->count(), static_cast<int>(services.size()));
    int row = 0;
    for (const auto& [box, name] : services) {
        auto* item = panel.notify_services->item(row++);
        EXPECT_EQ(item->data(Qt::UserRole).toString().toLower().toStdString(), name);
        item->setCheckState(Qt::Checked);
        saved(name + "_enabled", true);
        toggle(box, name + "_enabled");
        EXPECT_EQ(item->checkState(), Qt::Unchecked);
    }

    const auto choose = [&](QComboBox* box, const char* key, auto choice) {
        ASSERT_NE(box, nullptr) << key;
        if (!expected.at(key).is_boolean()) {
            const QString shown = expected.at(key).is_string() ? QString("future-") + key : QString("777");
            EXPECT_TRUE(box->currentText().contains(shown)) << key;
        }
        const int index = box->findData(choice);
        ASSERT_GE(index, 0) << key;
        box->setCurrentIndex(index);
        saved(key, choice);
    };
    choose(panel.gpu_choice, "gpu", "");
    choose(panel.language, "language", "de");
    ASSERT_EQ(restart.count(), 1);
    EXPECT_FALSE(restart.at(0).at(0).toString().isEmpty());
    panel.language->setCurrentIndex(panel.language->findData("future-language"));
    saved("language", "future-language");
    ASSERT_EQ(restart.count(), 2);
    EXPECT_TRUE(restart.at(1).at(0).toString().isEmpty());
    choose(panel.after_run_place, "after_run_place", "folder");
    choose(panel.export_form, "export_zip", false);
    choose(panel.export_graph_theme, "export_graph_theme", "dark");
    choose(panel.film_grain_default, "film_grain_default", "with");
    choose(panel.cvvdp_default, "cvvdp_default_preset", "");
    choose(panel.decoded_videos, "compare_decoded_videos", 3);
    choose(panel.discord_mention_when, "discord_mention_when", "always");
    choose(panel.pushover_priority, "pushover_priority", -1);
    choose(panel.ntfy_priority, "ntfy_priority", 4);
    if (panel.vvc_decoder) {
        choose(panel.vvc_decoder, "vvc_decode_on_gpu", true);
    }
    if (secrets_can_be_encrypted()) {
        choose(panel.secret_storage, "notify_secrets_encrypted", true);
    }
    choose(panel.saved_device, "saved_score_device", "cpu");
    choose(panel.saved_engine, "saved_score_engine", "ffmpeg");
    choose(panel.saved_pick, "saved_score_pick", "videos");
    EXPECT_FALSE(panel.saved_engine->isEnabled());
    EXPECT_FALSE(panel.saved_device->isEnabled());
    choose(panel.video_names, "video_names", "ends");
    EXPECT_FALSE(panel.video_name_ends->isHidden());
    const auto number = [&](QSpinBox* box, const char* key) {
        EXPECT_EQ(box->value(), 777) << key;
        box->setValue(5);
        saved(key, 5);
    };
    number(panel.video_name_start, "video_name_start");
    number(panel.video_name_end, "video_name_end");
    number(panel.gotify_priority, "gotify_priority");
    number(panel.notify_min_minutes, "notify_min_minutes");

    const auto click_first = [&](QButtonGroup* group, const char* key, const char* value) {
        ASSERT_NE(group->checkedButton(), nullptr);
        EXPECT_TRUE(group->checkedButton()->text().contains(QString("future-") + key));
        group->buttons().front()->click();
        saved(key, value);
    };
    click_first(panel.saved_versions_used->group(), "saved_score_versions", "used");
    click_first(panel.theme_buttons, "theme", "");
    click_first(panel.light_look_buttons, "light_look", "light");
    click_first(panel.dark_look_buttons, "dark_look", "dark");
    click_first(panel.readout_mode_buttons, "graph_readout", "full");
    click_first(panel.readout_corner_buttons, "graph_readout_corner", "upper_left");
    click_first(panel.readout_text_buttons, "readout_text", "default");
    click_first(panel.palette_buttons, "graph_palette", "standard");
    click_first(panel.line_width_buttons, "graph_line_width", "thin");
    EXPECT_EQ(panel.accent_buttons->checkedButton(), nullptr);
    panel.system_accent->click();
    saved("accent_colour", "");

    // A checkbox changes one list, in export order, retaining unknown entries.
    const auto check = [&](const auto& boxes, const auto& keys, const char* setting) {
        ASSERT_EQ(boxes.size(), keys.size());
        const std::string initial = expected.at(setting).front().get<std::string>();
        std::vector<std::string> items{initial, "future"};
        for (const auto& key : keys) {
            auto* box = boxes.at(key);
            EXPECT_EQ(box->isChecked(), key == initial);
            box->toggle();
            if (key == initial) {
                std::erase(items, key);
            } else {
                const auto position = std::ranges::find(items, initial);
                items.insert(position == items.end() ? items.end() - 1 : position, key);
            }
            saved(setting, items);
        }
    };
    check(panel.export_item_boxes, export_item_keys(), "export_items");
    check(panel.export_format_boxes, export_format_keys(), "export_formats");
    check(panel.quick_format_boxes, export_format_keys(), "quick_save_formats");
    check(panel.saved_details_boxes, saved_details_column_keys(), "saved_details_columns");
    EXPECT_EQ(host.said.size(), edits);
}

TEST_F(SettingsPanelTest, NotificationCredentialsAndPendingTemplateEdits) {
    const std::string elsewhere = "dpapi:bm90IGhlcmU=";
    settings.slack_webhook = elsewhere;
    settings.gotify_url = "http://gotify.lan";
    auto panel = open_panel();
    EXPECT_TRUE(panel.slack_webhook->text().isEmpty());
    EXPECT_FALSE(panel.slack_webhook->placeholderText().isEmpty());
    panel.notify_services->setCurrentRow(2);
    EXPECT_TRUE(panel.gotify_url->isVisibleTo(panel.service_pages));
    EXPECT_EQ(panel.gotify_url->text(), "http://gotify.lan");
    panel.gotify_url->setText(" https://gotify.example ");
    settings.film_grain_default = "with";
    panel.show_settings({"film_grain_default"});
    EXPECT_EQ(panel.film_grain_default->currentData().toString(), "with");
    emit panel.gotify_url->editingFinished();
    EXPECT_EQ(settings.gotify_url, "https://gotify.example");
    EXPECT_EQ(settings.slack_webhook, elsewhere);
    EXPECT_EQ(settings.film_grain_default, "with");
    EXPECT_EQ(settings.notify_secrets_encrypted, secrets_can_be_encrypted());

    // Distinct values expose swapped fields even if every key was written.
    const std::vector<std::pair<QLineEdit*, std::string*>> fields{
        {panel.pushover_user, &settings.pushover_user}, {panel.pushover_token, &settings.pushover_token},
        {panel.discord_webhook, &settings.discord_webhook}, {panel.gotify_token, &settings.gotify_token},
        {panel.ntfy_topic, &settings.ntfy_topic}, {panel.ntfy_token, &settings.ntfy_token},
        {panel.pushbullet_token, &settings.pushbullet_token}, {panel.slack_webhook, &settings.slack_webhook},
        {panel.telegram_token, &settings.telegram_token}, {panel.webhook_url, &settings.webhook_url},
        {panel.webhook_header, &settings.webhook_header}};
    ASSERT_EQ(fields.size(), secret_settings().size());
    EXPECT_EQ(host.saves, 1);
    panel.show_keys->click();
    std::vector<std::string> inputs;
    for (const auto& [edit, stored] : fields) {
        const auto& input = inputs.emplace_back("secret-" + std::to_string(inputs.size()));
        SCOPED_TRACE(input);
        EXPECT_EQ(edit->echoMode(), QLineEdit::Normal);
        edit->setText(QString::fromStdString(input));
        emit edit->editingFinished();
        EXPECT_EQ(host.saves, 1 + static_cast<int>(inputs.size()));
        EXPECT_EQ(edit->text().toStdString(), input);
        EXPECT_EQ(secret_of(*stored), input);
        EXPECT_EQ(secret_is_encrypted(*stored), secrets_can_be_encrypted());
    }
    panel.show_keys->click();
    panel.secret_storage->setCurrentIndex(panel.secret_storage->findData(false));
    EXPECT_FALSE(settings.notify_secrets_encrypted);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& [edit, stored] = fields[i];
        EXPECT_EQ(edit->echoMode(), QLineEdit::Password);
        EXPECT_EQ(edit->text().toStdString(), inputs[i]);
        EXPECT_EQ(*stored, inputs[i]);
    }

    EXPECT_TRUE(panel.notify_preview->text().contains("encode-crf18.mkv"));
    ASSERT_NE(panel.notify_presets->menu(), nullptr);
    ASSERT_FALSE(panel.notify_presets->menu()->actions().empty());
    panel.notify_presets->menu()->actions().front()->trigger();
    EXPECT_EQ(settings.notify_title, "{app}: {outcome}");
    EXPECT_EQ(settings.notify_message, "{duration}");
    EXPECT_EQ(settings.notify_video_line, "");
    EXPECT_FALSE(panel.notify_preview->text().contains("encode-crf18.mkv"));
    EXPECT_TRUE(panel.notify_preview->text().contains("2:14:09"));
    const int before = host.saves;
    panel.notify_message->setPlainText("<test> {duration}");
    EXPECT_TRUE(panel.notify_preview->text().contains("&lt;test&gt; 2:14:09"));
    EXPECT_EQ(host.saves, before);
    panel.save_pending_edit();
    panel.save_pending_edit();
    EXPECT_EQ(settings.notify_message, "<test> {duration}");
    EXPECT_EQ(host.saves, before + 1);
}

TEST_F(SettingsPanelTest, AccentFollowsTypedValuesLooksAndAccessibleToggles) {
    settings.accent_colour = "#4f8fe8";
    auto panel = open_panel();
    auto* system = panel.system_accent;
    const QString system_name = system->text();
    ASSERT_FALSE(system_name.isEmpty());
    ASSERT_NE(panel.accent_buttons->checkedButton(), nullptr);
    EXPECT_EQ(panel.accent_buttons->checkedButton()->property("hex").toString(), "#4f8fe8");
    EXPECT_EQ(panel.accent_hex->text(), "#4F8FE8");
    for (auto* button : panel.accent_buttons->buttons()) {
        EXPECT_FALSE(button->styleSheet().contains(QRegularExpression(R"(\{[a-z_]+\})")));
    }
    for (const auto* value : {"123ABC", "#12"}) {
        panel.accent_hex->setText(value);
        panel.accent_hex->setModified(true);
        emit panel.accent_hex->editingFinished();
        EXPECT_EQ(settings.accent_colour, "#123abc");  // Invalid edit restores the custom color.
        EXPECT_EQ(panel.accent_buttons->checkedButton(), nullptr);
        EXPECT_EQ(panel.accent_hex->text(), "#123ABC");
    }
    system->click();
    EXPECT_EQ(panel.accent_hex->text(), QApplication::palette().color(QPalette::Accent).name().toUpper());
    emit panel.accent_hex->editingFinished();
    EXPECT_TRUE(settings.accent_colour.empty());

    const auto modes = panel.theme_buttons->buttons();
    const auto dark = panel.dark_look_buttons->buttons();
    const auto light = panel.light_look_buttons->buttons();
    ASSERT_EQ(modes.size(), 3);
    ASSERT_EQ(dark.size(), 5);
    ASSERT_EQ(light.size(), 4);
    modes[2]->click();
    EXPECT_EQ(system->text(), system_name);
    int index = 1;
    for (const auto* look : {"mocha", "joker", "nitrate", "phosphor"}) {
        dark[index++]->click();
        EXPECT_EQ(settings.dark_look, look);
        EXPECT_NE(system->text(), system_name);
        EXPECT_FALSE(system->toolTip().isEmpty());
    }
    const auto themed = system->text();
    modes[1]->click();
    EXPECT_EQ(system->text(), system_name);
    light[3]->click();
    EXPECT_EQ(settings.light_look, "desert");
    EXPECT_EQ(system->text(), themed);
    light[2]->click();
    EXPECT_EQ(system->text(), system_name);
    panel.choose_theme("dark");
    EXPECT_EQ(system->text(), themed);
    panel.choose_look(true, "joker");
    EXPECT_TRUE(dark[2]->isChecked());
    panel.choose_look(false, "dim");
    EXPECT_EQ(settings.light_look, "dim");
    panel.choose_theme("");
    ASSERT_TRUE(modes[0]->isChecked());

    // Screen readers toggle without emitting clicked.
    const auto press = [&](QAbstractButton* button) {
        const int before = host.saves;
        auto* accessible = QAccessible::queryAccessibleInterface(button);
        ASSERT_NE(accessible, nullptr);
        ASSERT_NE(accessible->actionInterface(), nullptr);
        accessible->actionInterface()->doAction(QAccessibleActionInterface::toggleAction());
        EXPECT_EQ(host.saves, before + 1);
    };
    press(modes[2]);
    EXPECT_EQ(settings.theme, "dark");
    auto* swatch = panel.accent_buttons->buttons().at(1);
    press(swatch);
    EXPECT_EQ(settings.accent_colour, swatch->property("hex").toString().toStdString());
    press(panel.palette_buttons->buttons().at(1));
    EXPECT_EQ(settings.graph_palette, "colorblind");
}

TEST_F(SettingsPanelTest, GraphTabOrderAndAccessibleReadoutRefresh) {
    auto panel = open_panel();
    const auto modes = panel.readout_mode_buttons->buttons();
    const auto corners = panel.readout_corner_buttons->buttons();
    ASSERT_EQ(modes.size(), 2);    // Every metric, Chosen metric
    ASSERT_EQ(corners.size(), 4);  // upper left, upper right, lower left, lower right
    for (const char* row : {"readoutModes", "readoutCorners"}) {
        const QWidget* found = panel.findChild<QWidget*>(row);
        ASSERT_NE(found, nullptr) << row;
        EXPECT_FALSE(found->accessibleName().isEmpty()) << row;
    }
    const auto choices = panel.readout_text_buttons->buttons();
    ASSERT_EQ(choices.size(), 3);  // Default, Accent, Custom
    EXPECT_TRUE(choices[0]->isChecked());
    const auto palettes = panel.palette_buttons->buttons();
    const auto widths = panel.line_width_buttons->buttons();
    ASSERT_EQ(palettes.size(), 2);  // Standard, Color-blind safe
    ASSERT_EQ(widths.size(), 3);    // Thin, Medium, Thick
    EXPECT_TRUE(palettes[0]->isChecked());

    // Walk once, stopping on wrap even if no eligible control remains.
    const auto dark = panel.dark_look_buttons->buttons();
    ASSERT_FALSE(dark.empty());
    QWidget* at = dark.back();
    const auto colours = choices + QList<QAbstractButton*>{panel.readout_custom_button};
    const auto order = modes + corners + QList<QAbstractButton*>{panel.readout_flip} + colours + palettes + widths;
    for (auto* button : order) {
        SCOPED_TRACE(button->text().toStdString());
        const auto* previous = at;
        do {
            at = at->nextInFocusChain();
            ASSERT_NE(at, previous) << "no enabled Tab stop";
        } while (!(at->focusPolicy() & Qt::TabFocus) || !at->isEnabled());
        EXPECT_EQ(at, button) << at->metaObject()->className();
        if (button != panel.readout_flip) {
            EXPECT_TRUE(!button->accessibleDescription().isEmpty() ||
                        (colours.contains(button) && !button->accessibleName().isEmpty()));
        }
    }
    modes[1]->click();
    corners[3]->click();
    panel.readout_flip->click();
    choices[1]->click();
    palettes[1]->click();
    widths[2]->click();
    EXPECT_EQ(settings.graph_readout, "compact");
    EXPECT_EQ(settings.graph_readout_corner, "lower_right");
    EXPECT_EQ(settings.readout_text, "accent");
    EXPECT_TRUE(settings.graph_readout_flip);
    EXPECT_EQ(settings.graph_palette, "colorblind");
    EXPECT_EQ(settings.graph_line_width, "thick");
    const int before = host.saves;
    settings.graph_readout = "full";
    settings.graph_readout_corner = "upper_right";
    settings.graph_readout_flip = false;
    settings.graph_palette = "standard";
    settings.readout_text = "custom";
    settings.readout_text_custom = "#12ab34";
    panel.show_settings({"graph_readout", "graph_readout_corner", "graph_readout_flip",
                         "graph_palette", "readout_text", "readout_text_custom"});
    EXPECT_EQ(host.saves, before);
    EXPECT_TRUE(modes[0]->isChecked());
    EXPECT_TRUE(corners[1]->isChecked());
    EXPECT_FALSE(panel.readout_flip->isChecked());
    EXPECT_TRUE(palettes[0]->isChecked());
    EXPECT_TRUE(choices[2]->isChecked());
    EXPECT_EQ(panel.readout_custom_button->accessibleDescription(), "#12AB34");
    EXPECT_EQ(panel.readout_custom_button->text(), "#12AB34");
    choices[0]->click();
    EXPECT_EQ(settings.readout_text, "default");
    EXPECT_EQ(settings.readout_text_custom, "#12ab34");  // kept for Custom
    choices[2]->click();  // a colour picked already: no dialog
    EXPECT_EQ(settings.readout_text, "custom");

    settings.readout_text_custom.clear();
    panel.show_settings({"readout_text_custom"});
    EXPECT_TRUE(choices[0]->isChecked());  // custom, with no colour: the default
}

TEST_F(SettingsPanelTest, ProfilesKeepSeparateRulesAndDisarmDeletionOnSwitch) {
    using Rules = std::vector<std::string>;
    settings.weak_segment_conditions = {"vmaf<90", "butteraugli>2.5"};
    settings.weak_segment_merge_frames = 4;
    auto panel = open_panel();
    auto* editor = panel.weak_segments;
    auto* name = panel.weak_profile_name;
    const auto enter = [&](const QString& value) {
        ASSERT_TRUE(name->asking());
        name->line_edit()->setText(value);
        name->commit();
    };
    EXPECT_FALSE(panel.weak_profile_rename->isEnabled());
    EXPECT_FALSE(panel.weak_profile_delete->isEnabled());
    EXPECT_EQ(editor->rules().merge_frames, 4);
    editor->add_condition({"psnr", '<', 30.0});
    const Rules original{"vmaf<90", "butteraugli>2.5", "psnr<30"};
    EXPECT_EQ(settings.weak_segment_conditions, original);
    EXPECT_EQ(host.saves, 1);
    panel.new_weak_profile();
    enter("Film");
    EXPECT_EQ(host.saves, 2);
    editor->set_rules(SegmentRules{{{"ssimulacra2", '<', 60.0}}});
    editor->add_condition({"vmaf", '<', 85.0});
    EXPECT_EQ(condition_texts(segment_profile_in_use(settings).rules.conditions), (Rules{"ssimulacra2<60", "vmaf<85"}));
    for (const auto* invalid : {"default", "Film, 35mm"}) {
        panel.rename_weak_profile();
        enter(invalid);
        EXPECT_FALSE(name->problem_line()->text().isEmpty());
        EXPECT_TRUE(name->asking());
        name->cancel();
        EXPECT_TRUE(name->problem_line()->text().isEmpty());
        EXPECT_EQ(settings.weak_segment_profile, "Film");
    }
    panel.rename_weak_profile();
    enter("Grain");
    EXPECT_FALSE(segment_profile_named(settings, "Film"));
    EXPECT_EQ(settings.weak_segment_profile, "Grain");
    panel.load_weak_preset("grainy-film");
    EXPECT_EQ(condition_texts(segment_profile_in_use(settings).rules.conditions), (Rules{"vmaf<85", "ssimulacra2<55"}));
    EXPECT_EQ(settings.weak_segment_conditions, original);

    panel.weak_profile_delete->click();
    EXPECT_TRUE(panel.weak_profile_delete_line->text().contains("Grain"));
    const int before = host.saves;
    panel.weak_profile->setCurrentIndex(0);
    EXPECT_EQ(host.saves, before + 1);
    EXPECT_EQ(condition_texts(editor->rules().conditions), original);
    EXPECT_TRUE(panel.weak_profile_delete_line->text().isEmpty());
    panel.weak_profile->setCurrentIndex(1);
    for (int remaining : {2, 1}) {
        panel.weak_profile_delete->click();
        EXPECT_EQ(panel.weak_profile->count(), remaining);
    }
    EXPECT_TRUE(settings.weak_segment_profile.empty());
    const int before_preset = host.saves;
    panel.load_weak_preset("animation");
    panel.load_weak_preset("animation");
    EXPECT_GT(host.saves, before_preset);
    EXPECT_EQ(panel.weak_profile->count(), 1);
    EXPECT_EQ(settings.weak_segment_conditions, (Rules{"vmaf<93", "ssimulacra2<75"}));
    EXPECT_EQ(condition_texts(editor->rules().conditions), settings.weak_segment_conditions);
    EXPECT_EQ(settings.weak_segment_min_frames, 3);
    EXPECT_EQ(settings.weak_segment_merge_frames, 6);
    const int edits = host.saves;
    settings.weak_segment_conditions = {"ssimulacra2<70"};
    panel.show_settings({"weak_segment_conditions"});
    EXPECT_EQ(condition_texts(editor->rules().conditions), Rules{"ssimulacra2<70"});
    EXPECT_EQ(host.saves, edits);
}

TEST_F(SettingsPanelTest, FolderEditsAgreeWithDialogsAndOnlyRecheckChangedPrograms) {
    EXPECT_EQ(typed_folder("  "), "");
    EXPECT_EQ(typed_folder("bin/"), text_of("bin"));  // relative stays relative
#ifdef _WIN32
    EXPECT_EQ(typed_folder("C:/"), "C:\\");
    EXPECT_EQ(typed_folder("C:"), "C:");
    EXPECT_EQ(typed_folder("\\\\server\\share\\"), "\\\\server\\share");
    EXPECT_EQ(typed_folder(" \"C:\\Program Files\\ffmpeg\\bin\\\" "), "C:\\Program Files\\ffmpeg\\bin");
    EXPECT_EQ(typed_folder("C://a//b//"), "C:\\a\\b");
    EXPECT_EQ(typed_folder("\\\\?\\C:\\"), "\\\\?\\C:\\");
    EXPECT_EQ(typed_folder("//./pipe/"), "//./pipe/");
#else
    EXPECT_EQ(typed_folder("/"), "/");
    EXPECT_EQ(typed_folder("/opt/homebrew/bin/"), "/opt/homebrew/bin");
    EXPECT_EQ(typed_folder("/x/my \"bin\""), "/x/my \"bin\"");
    EXPECT_EQ(typed_folder("/x/bin /"), "/x/bin /");  // the folder "bin ", not "bin"
#endif

    const test::Folder folder;
    const std::filesystem::path bin = folder / "bin";
    folder.write("bin/" + platform::executable_name("ffmpeg"), "x");
    const QString qt_form = QDir::fromNativeSeparators(text_of(bin));  // as Qt's dialogs answer
    const std::string kept = platform::path_text(bin);
    settings.ffmpeg_dir = qt_form.toStdString();
    settings.export_dir = "exports";
    auto panel = open_panel();
    QSignalSpy changed(&panel, &SettingsPanel::ffmpeg_folder_changed);
    const auto documents = default_export_folder();
    EXPECT_EQ(panel.export_edit->text(), text_of(documents / "exports"));
    const auto destination = [&](const QString& typed, const std::filesystem::path& path) {
        panel.export_edit->setText(typed);
        const auto picker = standard_dialogs(nullptr, [&] { return typed.toStdString(); });
        EXPECT_EQ(picker.export_folder(), text_of(path.empty() ? documents : path));
        emit panel.export_edit->editingFinished();
        EXPECT_EQ(settings.export_dir, platform::path_text(path));
        EXPECT_EQ(panel.export_edit->text(), text_of(path));
    };
    destination("exports", documents / "exports");
    destination("exports/../vml", documents / "vml");
    destination(qt_form + "\t", bin);
    destination("  ", {});

    QString answer;
    dialogs.choose_program_folder = [&](const QString&, const QString&) { return answer; };
    auto* browse = panel.ffmpeg_edit->parentWidget()->findChild<QPushButton*>();
    ASSERT_NE(browse, nullptr);
    EXPECT_EQ(panel.ffmpeg_edit->text().toStdString(), kept);
    answer = qt_form + "/";
    browse->click();
#ifdef _WIN32
    destination(" \"" + qt_form + "\" ", bin);
    panel.ffmpeg_edit->setText("\"" + text_of(bin) + "\\\"");
    emit panel.ffmpeg_edit->editingFinished();
    EXPECT_EQ(settings.ffmpeg_dir, kept);
    settings.ffmpeg_dir = "\"" + platform::path_text(bin) + "\"";
    EXPECT_EQ(find_tool("ffmpeg", settings), platform::path_text(bin / platform::executable_name("ffmpeg")));
    settings.ffmpeg_dir = kept;
#endif
    EXPECT_EQ(changed.count(), 0);
    answer = QDir::fromNativeSeparators(text_of(folder.path()));
    browse->click();
    EXPECT_EQ(changed.count(), 1);
}

TEST_F(SettingsPanelTest, ImportRefusesUnreadableSettingsRechecksRunAndRollsBackFailedSave) {
    settings.theme = "light";
    settings.unopened = "read-error";
    auto panel = open_panel();
    dialogs.open_file = [](const QString&, const QString&) {
        ADD_FAILURE() << "Unexpected file picker";
        return QString();
    };
    int refused = 0;
    dialogs.message = [&](const Message& message) {
        EXPECT_EQ(message.kind, MessageKind::failure);
        EXPECT_EQ(message.text, "read-error");
        ++refused;
        return MessageAnswer{};
    };
    panel.import_file(false);
    panel.import_file(true);
    EXPECT_EQ(refused, 2);

    settings.unopened.clear();
    Settings incoming;
    incoming.theme = "dark";
    const test::Folder folder;
    const auto file = folder.write("settings.json", export_settings(incoming, SettingsExport::complete).dump());
    dialogs.open_file = [&](const QString&, const QString&) { return text_of(file); };
    QSignalSpy restarted(&panel, &SettingsPanel::import_restart_requested);
    bool start_run = true;
    dialogs.message = [&](const Message&) {
        if (start_run) {
            panel.set_run_active(true);
        }
        return MessageAnswer{0, false};
    };
    panel.import_file(false);
    EXPECT_EQ(settings.theme, "light");
    ASSERT_FALSE(host.said.empty());
    EXPECT_EQ(host.said.back(), not_during_a_run_text());
    EXPECT_EQ(host.saves, 0);
    start_run = false;
    panel.set_run_active(false);

    folder.write("settings.json", export_settings(incoming, SettingsExport::scrubbed).dump());
    host.saved = false;
    panel.import_file(false);
    EXPECT_EQ(settings.theme, "light");
    EXPECT_EQ(host.saves, 2);
    EXPECT_EQ(restarted.count(), 0);
    host.saved = true;
    panel.import_file(false);
    EXPECT_EQ(settings.theme, "dark");
    EXPECT_TRUE(host.taken.contains("theme") && host.taken.contains("language"));
    EXPECT_FALSE(host.taken.contains("gpu"));
    EXPECT_EQ(restarted.count(), 1);
}

TEST_F(SettingsPanelTest, SearchFindsSettingsAcrossTabsAndJumpsToMatch) {
    SettingsPanel panel = open_panel();
    ASSERT_NE(panel.search_edit, nullptr);
    ASSERT_NE(panel.search_results, nullptr);
    panel.show();
    QApplication::processEvents();

    // Search for a setting in Storage while starting on General.
    panel.sections->setCurrentIndex(0);
    panel.search_edit->setText("align");
    QApplication::processEvents();
    EXPECT_FALSE(panel.sections->isVisible());
    EXPECT_TRUE(panel.search_results->isVisible());
    ASSERT_GT(panel.search_results->count(), 0);
    EXPECT_TRUE(panel.search_results->item(0)->text().contains("Storage"));

    // Activating the first match clears search and switches to Storage.
    QTest::keyClick(panel.search_edit, Qt::Key_Return);
    QApplication::processEvents();
    EXPECT_TRUE(panel.search_edit->text().isEmpty());
    EXPECT_TRUE(panel.sections->isVisible());
    EXPECT_EQ(panel.sections->tabText(panel.sections->currentIndex()), "Storage");

    // Searching a Notifications service jumps to Notifications and selects that service.
    panel.search_edit->setText("discord");
    QApplication::processEvents();
    ASSERT_GT(panel.search_results->count(), 0);
    QTest::keyClick(panel.search_edit, Qt::Key_Return);
    QApplication::processEvents();
    EXPECT_EQ(panel.sections->tabText(panel.sections->currentIndex()), "Notifications");
    ASSERT_NE(panel.notify_services, nullptr);
    ASSERT_NE(panel.notify_services->currentItem(), nullptr);
    EXPECT_EQ(panel.notify_services->currentItem()->text(), "Discord");

    // Searching a Notifications service field identifies which service it belongs to.
    panel.search_edit->setText("token");
    QApplication::processEvents();
    ASSERT_GT(panel.search_results->count(), 1);
    QStringList token_results;
    for (int i = 0; i < panel.search_results->count(); ++i) {
        token_results.append(panel.search_results->item(i)->text());
    }
    EXPECT_TRUE(token_results.join("\n").contains("Pushover"));
    EXPECT_TRUE(token_results.join("\n").contains("Gotify"));
    // Last result fits inside the auto-sized list without clipping.
    const QRect last_rect = panel.search_results->visualItemRect(
        panel.search_results->item(panel.search_results->count() - 1));
    EXPECT_LE(last_rect.bottom(), panel.search_results->viewport()->height());

    // External section switchers clear an active search so the target tab is visible.
    panel.search_edit->setText("ffmpeg");
    QApplication::processEvents();
    EXPECT_FALSE(panel.sections->isVisible());
    panel.show_saved_results_section();
    QApplication::processEvents();
    EXPECT_TRUE(panel.search_edit->text().isEmpty());
    EXPECT_TRUE(panel.sections->isVisible());
    EXPECT_EQ(panel.sections->tabText(panel.sections->currentIndex()), "Saved Results");
    panel.hide();
}

TEST(SegmentRulesEditor, ConditionsPreserveDirectionPrecisionAndMinimumCount) {
    // The empty editor's placeholder must never flash as a top-level window.
    struct ShownWindows : QObject {
        std::vector<QString> shown;
        bool eventFilter(QObject* watched, QEvent* event) override {
            if (event->type() == QEvent::Show) {
                if (auto* widget = qobject_cast<QWidget*>(watched); widget != nullptr && widget->isWindow()) {
                    shown.push_back(QString::fromLatin1(widget->metaObject()->className()));
                }
            }
            return false;
        }
    } watch;
    qApp->installEventFilter(&watch);
    SegmentRulesEditor optional({"vmaf"}, false);
    qApp->removeEventFilter(&watch);
    EXPECT_TRUE(watch.shown.empty()) << watch.shown.front().toStdString();
    for (bool required : {false, true}) {
        SegmentRulesEditor editor({"vmaf", "psnr"}, required);
        editor.add_condition({"vmaf", '<', 90.0});
        const auto remove = [](QDoubleSpinBox* threshold) {
            return threshold->parentWidget()->findChild<QPushButton*>();
        };
        auto* threshold = editor.findChild<QDoubleSpinBox*>();
        ASSERT_NE(threshold, nullptr);
        auto* first = remove(threshold);
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(first->isEnabled(), !required);
        EXPECT_EQ(first->toolTip().isEmpty(), !required);
        editor.add_condition({"psnr", '<', 35.0});
        const auto thresholds = editor.findChildren<QDoubleSpinBox*>();
        ASSERT_EQ(thresholds.size(), 2);
        auto* second = remove(thresholds.back());
        ASSERT_NE(second, nullptr);
        EXPECT_TRUE(first->isEnabled() && second->isEnabled());
        EXPECT_TRUE(first->toolTip().isEmpty() && second->toolTip().isEmpty());
        second->click();
        EXPECT_EQ(editor.condition_count(), 1);
        first->click();
        EXPECT_EQ(editor.condition_count(), required ? 1 : 0);
    }

    // Preserve explicit directions and up to six decimals, even for a metric displayed to two.
    EXPECT_EQ(threshold_decimals(98.0, 2), 2);
    EXPECT_EQ(threshold_decimals(80.125, 2), 3);
    EXPECT_EQ(threshold_decimals(0.5, 4), 4);
    EXPECT_EQ(threshold_decimals(0.123456789, 4), 6);
    SegmentRulesEditor editor({"vmaf", "butteraugli", "ssim"}, false);
    editor.set_rules(SegmentRules{{{"vmaf", '>', 98.0}, {"butteraugli", '>', 2.5}, {"vmaf", '<', 80.0}}});
    EXPECT_EQ(condition_texts(editor.rules().conditions),
              (std::vector<std::string>{"vmaf>98", "butteraugli>2.5", "vmaf<80"}));
    editor.set_rules(SegmentRules{{{"vmaf", '<', 80.125}, {"ssim", '<', 0.987654}, {"vmaf", '<', 90.0}}});
    EXPECT_EQ(condition_texts(editor.rules().conditions),
              (std::vector<std::string>{"vmaf<80.125", "ssim<0.987654", "vmaf<90"}));
}

TEST(ValueBoxGuard, NoBoxIsChangedByScrollingOrAfterAClickElsewhere) {
    const ValueBoxGuard guard(nullptr);  // as main makes it: before any widget
    auto* page = new QWidget;
    auto* layout = new QVBoxLayout(page);
    auto* typed = new QLineEdit;
    auto* spin = new QSpinBox;
    spin->setValue(5);
    auto* combo = new QComboBox;
    combo->addItems({"first", "second", "third"});
    // The app's style: the Mac's own closes a list only after a delay.
    const std::unique_ptr<QStyle> fusion(QStyleFactory::create(QStringLiteral("Fusion")));
    combo->setStyle(fusion.get());
    const QList<QWidget*> boxes{spin, combo};
    layout->addWidget(typed);
    for (auto* widget : boxes) {
        layout->addWidget(widget);
    }
    layout->addSpacing(2000);
    ScrollingPage scrolling(page);
    scrolling.resize(300, 200);
    scrolling.show();
    scrolling.activateWindow();
    QApplication::processEvents();
    QScrollBar* bar = scrolling.verticalScrollBar();
    ASSERT_GT(bar->maximum(), 0);
    // As the system sends them, to the window: Qt passes a wheel event the app makes itself to no parent.
    const auto in_window = [&](const QWidget* widget, const QPoint& at) { return widget->mapTo(&scrolling, at); };
    for (QWidget* box : boxes) {
        for (QWidget* focused : {static_cast<QWidget*>(typed), box}) {
            bar->setValue(0);
            focused->setFocus();
            QTest::wheelEvent(scrolling.windowHandle(), in_window(box, box->rect().center()), QPoint(0, -120));
            EXPECT_GT(bar->value(), 0);
            EXPECT_TRUE(focused->hasFocus());
        }
    }
    // Two fingers on a trackpad: Qt gives a whole gesture to what it began over, wherever the pointer goes.
    const auto scroll = [&](const QPoint& at, int delta, Qt::ScrollPhase phase) {
        QTest::wheelEvent(scrolling.windowHandle(), at, QPoint(0, delta), QPoint(0, delta), Qt::NoModifier, phase);
    };
    const auto beside = [&] { return in_window(combo, QPoint(combo->width() / 2, combo->height() + 60)); };
    for (const QWidget* box : boxes) {
        bar->setValue(0);
        scroll(in_window(box, box->rect().center()), 0, Qt::ScrollBegin);
        const auto outside = beside();
        scroll(outside, -120, Qt::ScrollUpdate);
        scroll(outside, 0, Qt::ScrollEnd);
        EXPECT_GT(bar->value(), 0);
    }
    EXPECT_EQ(spin->value(), 5);
    EXPECT_EQ(combo->currentIndex(), 0);

    bar->setValue(0);
    const auto click = [&](QPoint at) {
        QTest::mouseClick(scrolling.windowHandle(), Qt::LeftButton, {}, at);
        QCoreApplication::processEvents();
    };
    for (QWidget* box : boxes) {
        box->setFocus();
        click(in_window(box, QPoint(10, box->height() / 2)));
        combo->hidePopup();
        EXPECT_EQ(scrolling.focusWidget(), box);  // a click on the box itself
        click(beside());
        EXPECT_NE(scrolling.focusWidget(), box);
    }
    // The click that closes an open list: only the list is told of it.
    combo->setFocus();
    combo->showPopup();
    QWidget* list = combo->view()->window();
    ASSERT_TRUE(list->isVisible());
    QTest::mouseClick(list, Qt::LeftButton, {}, QPoint(list->width() / 2, list->height() + 40));
    combo->hidePopup();
    QCoreApplication::processEvents();
    EXPECT_NE(scrolling.focusWidget(), combo);
    EXPECT_EQ(combo->currentIndex(), 0);
    // Closed before it goes: Qt's offscreen window, destroyed right after a
    // wheel event, never returned.
    scrolling.hide();
    QCoreApplication::processEvents();
}

}  // namespace
}  // namespace vml::app

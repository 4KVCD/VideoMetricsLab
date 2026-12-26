// The Settings tab while metrics are calculated: it stays open, with only
// what a running calculation uses locked, and a note saying so.
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QAccessible>
#include <QApplication>
#include <QEvent>
#include <QButtonGroup>
#include <QCheckBox>
#include <QLabel>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateEdit>
#include <QDir>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPalette>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QStyleFactory>
#include <QTabWidget>
#include <QVBoxLayout>
#include <QTest>
#include <QtTest/qtestwheel.h>

#include <QSignalSpy>

#include <gtest/gtest.h>

#ifdef _WIN32
#include <share.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dialogs.h"
#include "file_writes.h"
#include "layout_widgets.h"
#include "segment_rules_editor.h"
#include "metric_list.h"
#include "in_place_name.h"
#include "settings_panel.h"
#include "fake_hosts.h"
#include "app_dialog.h"
#include "saved_scores.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/ffmpeg_tools.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/notifications.h"
#include "vml/settings.h"
#include "vml/settings_transfer.h"
#include "widgets.h"
#include "window_helpers.h"
#include "test_window.h"

namespace vml::app {

// The panel's parts, for its tests.
class SettingsPanelTest : public ::testing::Test {
protected:
    // A Delete asked for, whose write is `write`.
    static void deleting(SettingsPanel& panel, std::function<void()> write) {
        panel.cleared_ = std::make_shared<std::optional<ClearedResults>>();
        panel.delete_preview->setText("Deleting saved results...");
        panel.file_writes_.submit(QStringLiteral("delete saved results"), std::move(write));
    }
};

namespace {

// The panel on a test's `settings`, with what the window gives it; `dialogs`
// are the test's to answer.
struct Bench {
    explicit Bench(Settings& settings) : panel(settings, writes, dialogs, host) {}

    FileWrites writes{test_session().writes()};
    Dialogs dialogs = standard_dialogs(nullptr);
    FakeSettingsHost host;
    SettingsPanel panel;
};

// A name typed in the profile field and Enter pressed (in_place_name.h).
void type_name(InPlaceName* field, const QString& name) {
    ASSERT_TRUE(field->asking());
    field->line_edit()->setText(name);
    field->commit();
}

// Why the name typed was refused, said beside the field; empty: it was not.
QString refused(const InPlaceName* field) { return field->problem_line()->text(); }

// While a run is active the ffmpeg folder, the saved results' folder and
// deleting saved results are locked, each telling why; the export folder (and
// the rest) can still be changed; the note shows. When the run ends all of
// it is as before, the tooltips too. A folder typed as the run starts is
// not the run's.
TEST(SettingsPanel, ARunLocksOnlyWhatItUsesAndSaysSo) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    auto* ffmpeg = panel.findChild<QLineEdit*>("ffmpegFolder");
    auto* saved_results = panel.findChild<QLineEdit*>("savedResultsFolder");
    auto* clear = panel.findChild<QPushButton*>("deleteSavedResults");
    auto* delete_old = panel.findChild<QComboBox*>("deleteSavedScope");
    auto* note = panel.findChild<QLabel*>("runLockNote");
    ASSERT_TRUE(ffmpeg && saved_results && clear && delete_old && note);
    QLineEdit* export_folder = nullptr;
    for (QLineEdit* edit : panel.findChildren<QLineEdit*>()) {
        if (edit != ffmpeg && edit != saved_results && edit != panel.accent_hex &&
            qobject_cast<QAbstractSpinBox*>(edit->parentWidget()) == nullptr) {  // not a spin box's own
            export_folder = edit;
        }
    }
    ASSERT_NE(export_folder, nullptr);
    clear->setToolTip("its own tip");

    panel.set_run_active(true);
    EXPECT_FALSE(ffmpeg->isEnabled());
    EXPECT_FALSE(saved_results->isEnabled());
    EXPECT_FALSE(clear->isEnabled());
    EXPECT_TRUE(clear->toolTip().contains("Locked while metrics are calculated"));
    EXPECT_FALSE(delete_old->isEnabled());
    EXPECT_TRUE(export_folder->isEnabled());
    EXPECT_TRUE(note->isVisibleTo(&panel));
    EXPECT_TRUE(note->text().startsWith(QStringLiteral("Metrics are being calculated")));
    EXPECT_EQ(note->property("vmlRole").toString(), "notice");

    panel.set_run_active(false);
    EXPECT_TRUE(ffmpeg->isEnabled());
    EXPECT_TRUE(saved_results->isEnabled());
    EXPECT_TRUE(clear->isEnabled());
    EXPECT_EQ(clear->toolTip(), "its own tip");
    EXPECT_TRUE(delete_old->isEnabled());
    EXPECT_FALSE(note->isVisibleTo(&panel));

    // A saved results' folder still being typed as a run is asked for (F5
    // leaves the focus in the box): applied before the run is planned. One
    // typed as a run starts by itself (locking the box takes its focus:
    // editingFinished) leaves the run's folder alone, and is applied once
    // the run ends.
    panel.show();
    panel.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&panel));
    for (QWidget* page = saved_results; page != nullptr && page != &panel; page = page->parentWidget()) {
        if (auto* stack = qobject_cast<QStackedWidget*>(page->parentWidget())) {
            stack->setCurrentWidget(page);  // the sub-tab showing the box
        }
    }
    saved_results->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), saved_results);

    QTest::keyClicks(saved_results, "Y:/saved-a");
    panel.commit_typed_folders();  // F5
    const auto kept = [](const char* folder) { return platform::path_text(path_of(folder)); };  // typed_folder's form
    EXPECT_EQ(settings.cache_dir, kept("Y:/saved-a"));

    QTest::keyClicks(saved_results, "b");
    panel.set_run_active(true);  // the box locked while typed in
    EXPECT_EQ(settings.cache_dir, kept("Y:/saved-a"));
    panel.set_run_active(false);
    EXPECT_EQ(settings.cache_dir, kept("Y:/saved-ab"));
}

// Settings > Saved Results' Delete...: the count says how many there are and
// when they were saved; the row says what its scope would delete before it
// is clicked; the question says it too, and how many can't be scored again;
// and it deletes them all, those whose reference is gone too.
TEST(SettingsPanel, DeleteSaysWhatItDeletesAndDeletesIt) {
    const test::Folder folder;
    Settings settings;
    settings.cache_dir = (folder / "cache").string();
    std::map<std::string, std::filesystem::path> saved;
    for (const char* name : {"old", "new"}) {
        saved[name] = test::save(folder / "cache",
                                 test::comparison(folder / (std::string(name) + ".mkv"), folder / "t.mkv",
                                                  {test::scores("vmaf", {90.0F, 80.0F})}),
                                 name);
    }
    std::filesystem::remove(folder / "old.mkv");  // its reference gone: not to be scored again
    for (const auto& entry : std::filesystem::directory_iterator(saved["old"])) {
        std::filesystem::last_write_time(entry.path(),
                                         std::filesystem::last_write_time(entry.path()) - std::chrono::days(40));
    }
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    Message asked;
    bench.dialogs.message = [&asked](const Message& message) {
        asked = message;
        return MessageAnswer{0, false};  // Delete saved results
    };
    panel.refresh_status();
    panel.wait_for_count();
    auto* summary = panel.findChild<QLabel*>("savedResultsSummary");
    ASSERT_NE(summary, nullptr);
    EXPECT_TRUE(summary->text().startsWith("2 saved results, ")) << summary->text().toStdString();
    EXPECT_TRUE(summary->text().contains(" to ")) << summary->text().toStdString();  // two dates

    panel.delete_scope->setCurrentIndex(panel.delete_scope->findData(QVariant::fromValue(SettingsPanel::DeleteScope::all)));
    EXPECT_TRUE(panel.delete_preview->text().startsWith("Would delete 2 saved results,"))
        << panel.delete_preview->text().toStdString();
    panel.delete_scope->setCurrentIndex(panel.delete_scope->findData(QVariant::fromValue(SettingsPanel::DeleteScope::older)));
    panel.delete_days->setValue(30);
    EXPECT_TRUE(panel.delete_preview->text().startsWith("Would delete 1 saved result,"))
        << panel.delete_preview->text().toStdString();
    EXPECT_FALSE(panel.delete_days->isHidden());  // the scope's own control, the dates' hidden
    EXPECT_TRUE(panel.delete_from->isHidden());
    EXPECT_EQ(panel.delete_button->property("vmlRole").toString(), "danger");

    QSignalSpy idle(&bench.writes, &FileWrites::became_idle);
    panel.delete_button->click();
    panel.wait_for_deletion_count();
    EXPECT_EQ(asked.kind, MessageKind::danger);
    EXPECT_TRUE(asked.headline.contains("1 saved result is deleted")) << asked.headline.toStdString();
    EXPECT_TRUE(asked.text.contains("1 of them cannot be recalculated")) << asked.text.toStdString();
    EXPECT_EQ(asked.default_button, 1);  // Cancel
    EXPECT_TRUE(idle.count() > 0 || idle.wait(30000));
    QCoreApplication::processEvents();
    EXPECT_FALSE(std::filesystem::exists(saved["old"]));
    EXPECT_TRUE(std::filesystem::exists(saved["new"] / "context.json"));
    // Said under Delete..., where it was asked for, past the count after it.
    panel.wait_for_count();
    EXPECT_EQ(panel.delete_preview->text(), "Deleted 1 saved result.");
    EXPECT_TRUE(panel.delete_preview->styleSheet().contains("font-weight: 700"));  // at first; then it fades to muted
#ifdef _WIN32
    // One of the other's files held open, all of them to be deleted: it stays, and the line says so.
    const std::filesystem::path context = saved["new"] / "context.json";
    std::FILE* held = _wfsopen(context.c_str(), L"rb", _SH_DENYNO);
    ASSERT_NE(held, nullptr);
    panel.delete_scope->setCurrentIndex(panel.delete_scope->findData(QVariant::fromValue(SettingsPanel::DeleteScope::all)));
    idle.clear();
    panel.delete_button->click();
    panel.wait_for_deletion_count();
    EXPECT_TRUE(idle.count() > 0 || idle.wait(30000));
    QCoreApplication::processEvents();
    std::fclose(held);
    panel.wait_for_count();
    EXPECT_EQ(panel.delete_preview->text(), "1 saved result could not be deleted: one of its files may be open.");
    EXPECT_TRUE(std::filesystem::exists(context));
#endif
}

// A Delete whose write throws says no count, which could be false with some
// deleted: the window tells the failure, and the row what is there now.
TEST_F(SettingsPanelTest, ADeleteThatFailsSaysNoCount) {
    const test::Folder folder;
    Settings settings;
    settings.cache_dir = (folder / "cache").string();
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    QSignalSpy cleared(&panel, &SettingsPanel::saved_results_cleared);
    deleting(panel, [] { throw std::runtime_error("no memory"); });
    ASSERT_TRUE(bench.writes.wait_until_idle(std::chrono::seconds(30)));
    QCoreApplication::sendPostedEvents();
    EXPECT_EQ(cleared.count(), 1);
    panel.wait_for_count();
    EXPECT_EQ(panel.delete_preview->text(), "No saved results in that range.");
}

// Settings is in sub-tabs: General, Shortcuts, Appearance, Metrics, Weak
// segments, Saved Results, Storage and Notifications, each
// with its own settings. The note on what a run locks is above them, not on
// one of them, so it shows whichever is open.
TEST(SettingsPanel, SubTabsHoldTheSettings) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    ASSERT_NE(panel.sections, nullptr);
    std::vector<QString> names;
    for (int index = 0; index < panel.sections->count(); ++index) {
        names.push_back(panel.sections->tabText(index));
    }
    EXPECT_EQ(names,
              (std::vector<QString>{"General", "Shortcuts", "Appearance", "Metrics", "Weak segments", "Saved Results",
                                    "Storage", "Notifications"}));
    const auto section_of = [&panel](const QWidget* control) {
        for (int index = 0; index < panel.sections->count(); ++index) {
            if (panel.sections->widget(index)->isAncestorOf(control)) {
                return panel.sections->tabText(index);
            }
        }
        return QString();
    };
    EXPECT_EQ(section_of(panel.ffmpeg_edit), "General");
    EXPECT_EQ(section_of(panel.theme_buttons->buttons().front()), "Appearance");
    EXPECT_EQ(section_of(panel.accent_hex), "Appearance");
    EXPECT_EQ(section_of(panel.decoded_videos), "General");
    EXPECT_EQ(section_of(panel.keyboard_shortcuts), "Shortcuts");
    EXPECT_EQ(section_of(panel.default_gpu), "Metrics");
    EXPECT_EQ(section_of(panel.more_gpu_at_once), "Metrics");
    EXPECT_EQ(section_of(panel.weak_profile), "Weak segments");
    EXPECT_EQ(section_of(panel.cache_edit), "Saved Results");
    EXPECT_EQ(section_of(panel.use_cache), "Saved Results");
    EXPECT_EQ(section_of(panel.saved_versions_used), "Saved Results");
    EXPECT_EQ(section_of(panel.export_edit), "Storage");
    EXPECT_EQ(section_of(panel.log_label), "Storage");
    EXPECT_EQ(section_of(panel.run_lock_note), QString());
    EXPECT_TRUE(panel.isAncestorOf(panel.run_lock_note));
}

// The sub-tabs are as tall as the one open, not the tallest: General and
// Weak segments fit without the tab's scrollbar at the minimum size. Both of what
// a scrolling page reads: the minimum, and the height for its width.
TEST(SettingsPanel, ASubTabIsAsTallAsItsOwnPage) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const int width = 900;
    const auto open = [&panel](const QString& name) {
        for (int index = 0; index < panel.sections->count(); ++index) {
            if (panel.sections->tabText(index) == name) {
                panel.sections->setCurrentIndex(index);
            }
        }
    };
    int tallest_minimum = 0;
    int tallest_height = 0;
    for (int index = 0; index < panel.sections->count(); ++index) {
        panel.sections->setCurrentIndex(index);
        tallest_minimum = std::max(tallest_minimum, panel.sections->currentWidget()->minimumSizeHint().height());
        tallest_height = std::max(tallest_height, panel.heightForWidth(width));
    }
    for (const QString& name : {QString("General"), QString("Weak segments")}) {
        open(name);
        const QWidget* page = panel.sections->currentWidget();
        ASSERT_LT(page->minimumSizeHint().height(), tallest_minimum) << name.toStdString();
        EXPECT_GE(panel.sections->minimumSizeHint().height(), page->minimumSizeHint().height()) << name.toStdString();
        EXPECT_LT(panel.sections->minimumSizeHint().height(), tallest_minimum) << name.toStdString();
        EXPECT_LT(panel.heightForWidth(width), tallest_height) << name.toStdString();
    }
}

// Settings > Notifications: a key typed is saved as the storage chosen says,
// encrypted where the system can, and stored again when the choice changes;
// a preset sets the three templates, and the preview follows them.
TEST(SettingsPanel, NotificationsStoreKeysAsChosenAndPreviewTheMessage) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    // Every key field stores its setting of secret_settings, the one list
    // of them (#221's review: the panel kept a list of its own).
    const QList<QLineEdit*> keys = panel.findChildren<QLineEdit*>();
    int key_fields = 0;
    for (QLineEdit* edit : keys) {
        if (edit->echoMode() == QLineEdit::Password) {
            edit->setText(QStringLiteral("key-%1").arg(++key_fields));
            emit edit->editingFinished();
        }
    }
    EXPECT_EQ(static_cast<std::size_t>(key_fields), secret_settings().size());
    for (const auto& [name, member] : secret_settings()) {
        EXPECT_TRUE(secret_of(settings.*member).value_or("").starts_with("key-")) << name;
    }
    panel.pushover_user->setText("user-key");
    emit panel.pushover_user->editingFinished();
    EXPECT_EQ(secret_of(settings.pushover_user), "user-key");
    EXPECT_EQ(secret_is_encrypted(settings.pushover_user), secrets_can_be_encrypted());
    panel.secret_storage->setCurrentIndex(1);  // as plain text
    EXPECT_FALSE(settings.notify_secrets_encrypted);
    EXPECT_EQ(settings.pushover_user, "user-key");
    EXPECT_TRUE(panel.notify_preview->text().contains("encode-crf18.mkv"));  // Standard names the videos

    QMenu* presets = panel.notify_presets->menu();
    ASSERT_NE(presets, nullptr);
    presets->actions().front()->trigger();  // Status only
    EXPECT_EQ(settings.notify_title, "{app}: {outcome}");
    EXPECT_EQ(settings.notify_message, "{duration}");
    EXPECT_EQ(settings.notify_video_line, "");
    EXPECT_FALSE(panel.notify_preview->text().contains("encode-crf18.mkv"));
    EXPECT_TRUE(panel.notify_preview->text().contains("2:14:09"));
}

// A settings.json from another PC, its keys encrypted there: a key that can't be read back is asked for again and
// kept through an edit of anything else. One typed here is stored as the setting says, which, on a system that
// cannot encrypt (Linux, macOS), no longer says encrypted.
TEST(SettingsPanel, AnotherPcsKeysAreKeptAndNoneIsCalledEncryptedThatIsNot) {
    Settings settings;
    settings.notify_secrets_encrypted = true;
    const std::string elsewhere = "dpapi:bm90IGhlcmU=";
    ASSERT_FALSE(secret_of(elsewhere).has_value());
    settings.slack_webhook = elsewhere;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    EXPECT_TRUE(panel.slack_webhook->text().isEmpty());
    EXPECT_TRUE(panel.slack_webhook->placeholderText().contains("enter it again"));
    panel.discord_silent->toggle();
    EXPECT_EQ(settings.slack_webhook, elsewhere);
    EXPECT_EQ(settings.notify_secrets_encrypted, secrets_can_be_encrypted());
    panel.pushover_user->setText("user-key");
    emit panel.pushover_user->editingFinished();
    EXPECT_EQ(secret_of(settings.pushover_user), "user-key");
    EXPECT_EQ(secret_is_encrypted(settings.pushover_user), settings.notify_secrets_encrypted);
    EXPECT_EQ(settings.slack_webhook, elsewhere);
}

// The services: a list of all of them, its tick and the page's "Send to"
// box one setting either way; a page's keys stored as the others; a page
// for each, shown as its row is chosen.
TEST(SettingsPanel, NotificationServicesAreListedAndTickedEitherWay) {
    Settings settings;
    settings.gotify_url = "http://gotify.lan";
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    ASSERT_EQ(panel.notify_services->count(), static_cast<int>(notification_services().size()));
    QListWidgetItem* gotify = panel.notify_services->item(2);
    EXPECT_EQ(gotify->text(), "Gotify");
    gotify->setCheckState(Qt::Checked);
    EXPECT_TRUE(panel.gotify_enabled->isChecked());
    EXPECT_TRUE(settings.gotify_enabled);
    panel.gotify_enabled->setChecked(false);
    EXPECT_EQ(gotify->checkState(), Qt::Unchecked);
    EXPECT_FALSE(settings.gotify_enabled);

    panel.notify_services->setCurrentRow(2);
    EXPECT_TRUE(panel.gotify_url->isVisibleTo(panel.service_pages));
    EXPECT_EQ(panel.gotify_url->text(), "http://gotify.lan");
    panel.gotify_token->setText("app-token");
    emit panel.gotify_token->editingFinished();
    EXPECT_EQ(secret_of(settings.gotify_token), "app-token");
    EXPECT_EQ(secret_is_encrypted(settings.gotify_token), secrets_can_be_encrypted());
    panel.discord_mention_when->setCurrentIndex(1);
    EXPECT_EQ(settings.discord_mention_when, "always");
}

// Settings > Storage > Exports include: a box for each kind of export, in
// export_item_keys' order, showing the saved choice; a box for each format
// (JSON, CSV); and a .zip or loose files; After each run: on or off, and
// where (only to choose while on).
// Each edit is saved.
// Settings > Appearance shows the accent and light or dark chosen, and saves
// each as it is picked: the accent by a disc, a code typed, or the system's
// (its code then shown), light or dark by its segment. (The appearance is
// not applied here: it would be every later test's style.)
// What an edit did goes to the window's indicator (notify), not a line at
// the tab's foot; a setting that shows only after a restart asks for one.
TEST(SettingsPanel, SaysWhatAnEditDidAndWhenARestartIsNeeded) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const QStringList& said = bench.host.said;
    QSignalSpy restart(&panel, &SettingsPanel::restart_needed);
    panel.use_cache->toggle();
    EXPECT_EQ(said, QStringList{"Settings saved."});
    EXPECT_EQ(restart.count(), 0);
    const int started = panel.language->currentIndex();
    panel.language->setCurrentIndex(started == 1 ? 2 : 1);
    ASSERT_EQ(restart.count(), 1);
    EXPECT_TRUE(restart.at(0).at(0).toString().contains("next started"));
    // Back to the language the app started in: no restart needed, said with
    // nothing, which takes the window's note away.
    panel.language->setCurrentIndex(started);
    ASSERT_EQ(restart.count(), 2);
    EXPECT_TRUE(restart.at(1).at(0).toString().isEmpty());
}

// Each control shows what is saved, also a value it has no choice for (a newer version's, or one typed into
// settings.json), and, changed, saves its own setting alone, once: nothing else is saved as another control shows it.
TEST(SettingsPanel, EachControlShowsItsSettingAndSavesItAlone) {
    nlohmann::ordered_json file = nlohmann::ordered_json::parse(Settings::defaults().text());
    std::set<std::string> apart{"ffmpeg_dir", "cache_dir", "export_dir", "remembered_reference", "remembered_tests"};
    for (const auto& [key, member] : secret_settings()) {
        apart.emplace(key);  // stored again as how keys are stored changes
    }
    for (auto& [key, value] : file.items()) {
        if (apart.contains(key) || key.starts_with("weak_segment")) {
            continue;
        }
        if (value.is_boolean()) {
            value = !value.get<bool>();
        } else if (value.is_number_integer()) {
            value = 777;
        } else if (value.is_string()) {
            value = "x-" + key;
        } else if (value.is_array() && key != "cvvdp_presets") {
            value.push_back("x-" + key);
        }
    }
    Settings settings = Settings::from_object_text(file.dump());
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;

    std::set<std::string> saved;
    const auto changes_one = [&](const QString& control, const std::function<void()>& change) {
        const Settings before = settings;
        const int saves = bench.host.saves;
        change();
        const std::set<std::string> changed = changed_settings(before, settings);
        EXPECT_EQ(changed.size(), 1U) << control.toStdString() << ": " << testing::PrintToString(changed);
        EXPECT_EQ(bench.host.saves, saves + 1) << control.toStdString();
        saved.insert(changed.begin(), changed.end());
    };
    // Not the delete row's, nor those that edit more than a setting: a condition, a key, a profile.
    const auto binds_one = [&panel](const QObject* control) {
        if (control == panel.delete_scope || control == panel.delete_days || control == panel.weak_profile ||
            control == panel.show_keys || (control == panel.secret_storage && !secrets_can_be_encrypted())) {
            return false;
        }
        for (const QObject* around = control; around != nullptr; around = around->parent()) {
            if (around->inherits("vml::app::SegmentRulesEditor") || around->inherits("QDateEdit") ||
                (around->inherits("vml::app::ShortcutsPage") && control != panel.keyboard_shortcuts)) {
                return false;
            }
        }
        return true;
    };
    for (QCheckBox* box : panel.findChildren<QCheckBox*>()) {
        if (binds_one(box)) {
            changes_one(box->text(), [box] { box->toggle(); });
        }
    }
    for (QComboBox* box : panel.findChildren<QComboBox*>()) {
        if (binds_one(box)) {
            const QString shown = box->currentText();
            EXPECT_TRUE(box->currentData().typeId() == QMetaType::Bool || shown.contains("x-") || shown == "777")
                << shown.toStdString();
            changes_one(shown, [box] { box->setCurrentIndex(box->currentIndex() == 0 ? 1 : 0); });
        }
    }
    for (QSpinBox* box : panel.findChildren<QSpinBox*>()) {
        if (binds_one(box)) {
            EXPECT_EQ(box->value(), 777);
            changes_one(box->text(), [box] { box->setValue(5); });
        }
    }
    for (QButtonGroup* group : panel.findChildren<QButtonGroup*>()) {
        if (binds_one(group)) {
            const QAbstractButton* shown = group->checkedButton();
            EXPECT_TRUE(shown != nullptr ? shown->text().contains("x-") : group == panel.accent_buttons);
            changes_one(group->buttons().front()->text(), [group] { group->buttons().front()->click(); });
        }
    }
    EXPECT_GT(saved.size(), 60U);  // each its own
    EXPECT_EQ(settings.export_items.back(), "x-export_items");  // what has no box here stays
}

// Text typed and not yet entered is saved as it is entered, whatever was changed elsewhere and shown meanwhile.
TEST(SettingsPanel, TypedTextOutlastsASettingShownMeanwhile) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    panel.gotify_url->setText("https://gotify.example");
    settings.film_grain_default = "with";
    panel.show_settings({"film_grain_default"});
    EXPECT_EQ(panel.film_grain_default->currentData().toString(), "with");
    emit panel.gotify_url->editingFinished();
    EXPECT_EQ(settings.gotify_url, "https://gotify.example");
    EXPECT_EQ(settings.film_grain_default, "with");
}

TEST(SettingsPanel, AppearanceSavesEachChoice) {
    Settings settings;
    settings.accent_colour = "#4f8fe8";
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    ASSERT_NE(panel.accent_buttons->checkedButton(), nullptr);
    EXPECT_EQ(panel.accent_buttons->checkedButton()->property("hex").toString(), "#4f8fe8");
    EXPECT_EQ(panel.accent_hex->text(), "#4F8FE8");
    EXPECT_TRUE(panel.accent_controls->isEnabled());
    for (QAbstractButton* choice : panel.accent_buttons->buttons()) {
        // Every colour in a disc's sheet filled in: one left as {name} drops its rule (the ring).
        EXPECT_FALSE(choice->styleSheet().contains(QRegularExpression(R"(\{[a-z_]+\})")))
            << choice->styleSheet().toStdString();
    }


    const auto type_accent = [&panel](const QString& text) {  // as typed: the box marked modified
        panel.accent_hex->setText(text);
        panel.accent_hex->setModified(true);
        emit panel.accent_hex->editingFinished();
    };
    type_accent("123ABC");
    EXPECT_EQ(settings.accent_colour, "#123abc");
    EXPECT_EQ(panel.accent_buttons->checkedButton(), nullptr);  // one of one's own: no disc
    EXPECT_EQ(panel.accent_hex->text(), "#123ABC");
    type_accent("#12");
    EXPECT_EQ(settings.accent_colour, "#123abc");  // not a colour: kept
    EXPECT_EQ(panel.accent_hex->text(), "#123ABC");

    QAbstractButton* system = panel.findChild<QAbstractButton*>("systemAccent");
    ASSERT_NE(system, nullptr);
    system->click();
    EXPECT_EQ(settings.accent_colour, "");
    EXPECT_EQ(panel.accent_hex->text(), QApplication::palette().color(QPalette::Accent).name().toUpper());
    // Tabbed through, the system's accent it shows is not taken as one of one's own.
    emit panel.accent_hex->editingFinished();
    EXPECT_EQ(settings.accent_colour, "");

    const QList<QAbstractButton*> modes = panel.theme_buttons->buttons();
    ASSERT_EQ(modes.size(), 3);  // the system's, Light, Dark
    EXPECT_TRUE(modes[0]->isChecked());
    const QList<QAbstractButton*> light_looks = panel.light_look_buttons->buttons();
    const QList<QAbstractButton*> dark_looks = panel.dark_look_buttons->buttons();
    ASSERT_EQ(light_looks.size(), 4);  // Light, Dim, Paper, Desert
    ASSERT_EQ(dark_looks.size(), 5);   // Dark, Mocha, Joker, Nitrate, Phosphor
    EXPECT_TRUE(light_looks[0]->isChecked());
    EXPECT_TRUE(dark_looks[0]->isChecked());
    modes[1]->click();
    EXPECT_EQ(settings.theme, "light");
    modes[2]->click();
    EXPECT_EQ(settings.theme, "dark");
#ifdef __APPLE__
    const QString system_name = "Same as macOS";
#else
    const QString system_name = "Same as Windows";
#endif
    EXPECT_EQ(system->text(), system_name);
    // The accent's first choice is the look's own while the theme shows a
    // look with one: Mocha in Dark, Desert in Light.
    dark_looks[1]->click();
    EXPECT_EQ(settings.dark_look, "mocha");
    EXPECT_EQ(system->text(), "Theme default");  // Mocha's amber, not the system's
    dark_looks[2]->click();
    EXPECT_EQ(settings.dark_look, "joker");
    EXPECT_EQ(system->text(), "Theme default");  // Joker's green
    dark_looks[3]->click();
    EXPECT_EQ(settings.dark_look, "nitrate");
    EXPECT_EQ(system->text(), "Theme default");  // Nitrate's gold
    dark_looks[4]->click();
    EXPECT_EQ(settings.dark_look, "phosphor");
    EXPECT_EQ(system->text(), "Theme default");  // Phosphor's gold
    EXPECT_FALSE(system->toolTip().isEmpty());
    modes[1]->click();
    EXPECT_EQ(settings.theme, "light");
    EXPECT_EQ(system->text(), system_name);  // Light's own look: the system's
    light_looks[3]->click();
    EXPECT_EQ(settings.light_look, "desert");
    EXPECT_EQ(system->text(), "Theme default");  // Desert's burnt orange
    light_looks[2]->click();
    EXPECT_EQ(settings.light_look, "paper");
    EXPECT_EQ(system->text(), system_name);
    modes[0]->click();
    EXPECT_EQ(settings.theme, "");
    // The title bar's menu: a theme chosen there as by its button here, the
    // accent's first choice named for the look it shows (Mocha's amber).
    panel.choose_look(true, "mocha");
    modes[1]->click();
    EXPECT_EQ(system->text(), system_name);
    panel.choose_theme("dark");
    EXPECT_EQ(settings.theme, "dark");
    EXPECT_EQ(system->text(), "Theme default");
    // A look chosen there as by its button here.
    panel.choose_look(true, "joker");
    EXPECT_EQ(settings.dark_look, "joker");
    EXPECT_TRUE(dark_looks[2]->isChecked());
    panel.choose_look(false, "dim");
    EXPECT_EQ(settings.light_look, "dim");
}

// Settings > Appearance's choices pressed as a screen reader presses them,
// through a button's accessible toggle action (VoiceOver's AXPress on a check
// box or radio button, Narrator's UI Automation Toggle), which emits no
// clicked: each is saved, once; and ticks the panel makes itself (the
// settings read in again) save nothing.
TEST(SettingsPanel, AppearanceChoicesPressedByAScreenReaderAreSavedOnce) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const auto press = [](QAbstractButton* button) {
        QAccessibleInterface* accessible = QAccessible::queryAccessibleInterface(button);
        ASSERT_NE(accessible, nullptr);
        ASSERT_NE(accessible->actionInterface(), nullptr);
        accessible->actionInterface()->doAction(QAccessibleActionInterface::toggleAction());
    };
    const int saves = bench.host.saves;
    press(panel.theme_buttons->buttons()[2]);
    EXPECT_EQ(settings.theme, "dark");
    EXPECT_EQ(bench.host.saves, saves + 1);
    QAbstractButton* swatch = panel.accent_buttons->buttons()[1];  // a preset's disc
    press(swatch);
    EXPECT_EQ(settings.accent_colour, swatch->property("hex").toString().toStdString());
    EXPECT_EQ(bench.host.saves, saves + 2);  // not again as the disc is ticked (set_accent)
    press(panel.palette_buttons->buttons()[1]);
    EXPECT_EQ(settings.graph_palette, "colorblind");
    EXPECT_EQ(bench.host.saves, saves + 3);
    settings.graph_palette = "standard";  // as a settings file read in
    panel.show_readout_settings();
    EXPECT_TRUE(panel.palette_buttons->buttons()[0]->isChecked());
    EXPECT_EQ(bench.host.saves, saves + 3);
}

// Settings > Appearance > Readout: Metric Graphs' readout, each choice saved
// as clicked, its rows named for a screen reader and reached with Tab, and
// shown again when the settings change elsewhere (a settings file read in).
TEST(SettingsPanel, AppearanceGraphsSavesTheReadoutsChoices) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const QList<QAbstractButton*> modes = panel.readout_mode_buttons->buttons();
    const QList<QAbstractButton*> corners = panel.readout_corner_buttons->buttons();
    ASSERT_EQ(modes.size(), 2);    // Every metric, Chosen metric
    ASSERT_EQ(corners.size(), 4);  // upper left, upper right, lower left, lower right
    EXPECT_TRUE(modes[0]->isChecked());
    EXPECT_TRUE(corners[0]->isChecked());  // #387's place
    EXPECT_FALSE(panel.readout_flip->isChecked());
    for (const char* row : {"readoutModes", "readoutCorners"}) {
        const QWidget* found = panel.findChild<QWidget*>(row);
        ASSERT_NE(found, nullptr) << row;
        EXPECT_FALSE(found->accessibleName().isEmpty()) << row;
    }
    // Tab goes from Dark look's last button through the readout's, in order,
    // then the check box; each button says what its choice is of.
    const QList<QAbstractButton*> dark_looks = panel.dark_look_buttons->buttons();
    QWidget* at = dark_looks.back();
    for (QAbstractButton* button : modes + corners + QList<QAbstractButton*>{panel.readout_flip}) {
        do {
            at = at->nextInFocusChain();
        } while (!(at->focusPolicy() & Qt::TabFocus) || !at->isEnabled());
        EXPECT_EQ(at, button) << button->text().toStdString() << " after "
                              << (qobject_cast<QAbstractButton*>(at) != nullptr
                                      ? qobject_cast<QAbstractButton*>(at)->text().toStdString()
                                      : at->metaObject()->className());
        if (button != panel.readout_flip) {
            EXPECT_FALSE(button->accessibleDescription().isEmpty()) << button->text().toStdString();
        }
    }

    modes[1]->click();
    EXPECT_EQ(settings.graph_readout, "compact");
    corners[3]->click();
    EXPECT_EQ(settings.graph_readout_corner, "lower_right");
    panel.readout_flip->click();
    EXPECT_TRUE(settings.graph_readout_flip);

    settings.graph_readout = "full";
    settings.graph_readout_corner = "upper_right";
    settings.graph_readout_flip = false;
    panel.show_settings({"graph_readout", "graph_readout_corner", "graph_readout_flip"});
    EXPECT_TRUE(modes[0]->isChecked());
    EXPECT_TRUE(corners[1]->isChecked());
    EXPECT_FALSE(panel.readout_flip->isChecked());
    EXPECT_EQ(settings.graph_readout_corner, "upper_right");  // shown, not saved over
}

// Settings > Appearance > Readout's text colour: Default, Accent or Custom,
// reached with Tab after the readout's check box, then the button the custom
// colour is picked on; each saved as clicked, the custom colour kept while
// another is chosen, and a "custom" without a colour shown as the default.
TEST(SettingsPanel, AppearanceReadoutTextColor) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const QList<QAbstractButton*> choices = panel.readout_text_buttons->buttons();
    ASSERT_EQ(choices.size(), 3);  // Default, Accent, Custom
    EXPECT_TRUE(choices[0]->isChecked());
    QWidget* at = panel.readout_flip;
    for (QAbstractButton* button : choices + QList<QAbstractButton*>{panel.readout_custom_button}) {
        do {
            at = at->nextInFocusChain();
        } while (!(at->focusPolicy() & Qt::TabFocus) || !at->isEnabled());
        EXPECT_EQ(at, button) << button->text().toStdString();
        EXPECT_FALSE(button->accessibleDescription().isEmpty() && button->accessibleName().isEmpty())
            << button->text().toStdString();
    }
    choices[1]->click();
    EXPECT_EQ(settings.readout_text, "accent");

    settings.readout_text = "custom";
    settings.readout_text_custom = "#12ab34";
    panel.show_settings({"readout_text", "readout_text_custom"});
    EXPECT_TRUE(choices[2]->isChecked());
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

// Settings > Appearance > Graphs' lines: the palette and the width, each
// saved as clicked and reached with Tab after the readout's text colour.
TEST(SettingsPanel, AppearanceGraphsSavesThePaletteAndTheLineWidth) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const QList<QAbstractButton*> palettes = panel.palette_buttons->buttons();
    const QList<QAbstractButton*> widths = panel.line_width_buttons->buttons();
    ASSERT_EQ(palettes.size(), 2);  // Standard, Color-blind safe
    ASSERT_EQ(widths.size(), 3);    // Thin, Medium, Thick
    EXPECT_TRUE(palettes[0]->isChecked());
    EXPECT_TRUE(widths[0]->isChecked());  // as before
    QWidget* at = panel.readout_custom_button;
    for (QAbstractButton* button : palettes + widths) {
        do {
            at = at->nextInFocusChain();
        } while (!(at->focusPolicy() & Qt::TabFocus) || !at->isEnabled());
        EXPECT_EQ(at, button) << button->text().toStdString();
        EXPECT_FALSE(button->accessibleDescription().isEmpty()) << button->text().toStdString();
    }
    palettes[1]->click();
    EXPECT_EQ(settings.graph_palette, "colorblind");
    widths[2]->click();
    EXPECT_EQ(settings.graph_line_width, "thick");
    settings.graph_palette = "standard";
    panel.show_settings({"graph_palette"});
    EXPECT_TRUE(palettes[0]->isChecked());
}

TEST(SettingsPanel, ExportsAreChosenOneByOne) {
    Settings settings;
    settings.export_items = {"graphs"};
    settings.export_formats = {"json"};
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    ASSERT_EQ(panel.export_item_boxes.size(), export_item_keys().size());
    EXPECT_TRUE(panel.export_item_boxes.at("graphs")->isChecked());
    EXPECT_FALSE(panel.export_item_boxes.at("results")->isChecked());
    panel.export_item_boxes.at("results")->setChecked(true);
    panel.export_item_boxes.at("weak_segments")->setChecked(true);
    EXPECT_EQ(settings.export_items, (std::vector<std::string>{"results", "graphs", "weak_segments"}));
    ASSERT_EQ(panel.export_format_boxes.size(), export_format_keys().size());
    EXPECT_TRUE(panel.export_format_boxes.at("json")->isChecked());
    EXPECT_FALSE(panel.export_format_boxes.at("csv")->isChecked());
    panel.export_format_boxes.at("csv")->setChecked(true);
    panel.export_format_boxes.at("json")->setChecked(false);
    EXPECT_EQ(settings.export_formats, std::vector<std::string>{"csv"});
    panel.export_form->setCurrentIndex(panel.export_form->findData(false));
    EXPECT_FALSE(settings.export_zip);
    EXPECT_FALSE(panel.after_run_place->isEnabled());
    panel.after_run_box->setChecked(true);
    EXPECT_TRUE(settings.after_run_export);
    EXPECT_TRUE(panel.after_run_place->isEnabled());
    panel.after_run_place->setCurrentIndex(panel.after_run_place->findData(QStringLiteral("folder")));
    EXPECT_EQ(settings.after_run_place, "folder");
    panel.export_item_boxes.at("graphs")->setChecked(false);
    EXPECT_EQ(settings.export_items, (std::vector<std::string>{"results", "weak_segments"}));
}

// Settings > Weak segments shows the profile in use and edits it; an edit is
// saved and told to the window (for the Worst Frames tab). New...
// starts a profile from the one shown and puts it in use; From preset loads
// a preset into the one in use; Rename... and
// Delete work on the one in use (Default has neither); a name taken is
// refused. Profiles the window saved are shown without counting as an edit.
TEST(SettingsPanel, WeakSegmentsEditsTheProfiles) {
    Settings settings;
    settings.weak_segment_conditions = {"vmaf<90", "butteraugli>2.5"};
    settings.weak_segment_merge_frames = 4;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    QStringList answers{"Film", "default", "Film, 35mm", "Grain", "Film"};
    const int& saves = bench.host.saves;  // edits handed to the window to save
    EXPECT_EQ(panel.weak_profile->currentText(), "Default");
    EXPECT_FALSE(panel.weak_profile_rename->isEnabled());
    EXPECT_FALSE(panel.weak_profile_delete->isEnabled());
    const SegmentRules shown = panel.weak_segments->rules();
    EXPECT_EQ(condition_texts(shown.conditions), (std::vector<std::string>{"vmaf<90", "butteraugli>2.5"}));
    EXPECT_EQ(shown.merge_frames, 4);

    panel.weak_segments->add_condition({"psnr", '<', 30.0});
    EXPECT_EQ(settings.weak_segment_conditions, (std::vector<std::string>{"vmaf<90", "butteraugli>2.5", "psnr<30"}));
    EXPECT_EQ(saves, 1);

    panel.new_weak_profile();  // "Film": Default's rules, in use, told to the window
    type_name(panel.weak_profile_name, answers.takeFirst());
    EXPECT_EQ(settings.weak_segment_profile, "Film");
    EXPECT_EQ(saves, 2);
    EXPECT_EQ(panel.weak_profile->currentText(), "Film");
    EXPECT_TRUE(panel.weak_profile_delete->isEnabled());
    panel.weak_segments->set_rules(SegmentRules{{{"ssimulacra2", '<', 60.0}}});
    panel.weak_segments->add_condition({"vmaf", '<', 85.0});  // an edit of Film's
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "Film")->rules.conditions),
              (std::vector<std::string>{"ssimulacra2<60", "vmaf<85"}));
    EXPECT_EQ(settings.weak_segment_conditions.size(), 3U);  // Default's as they were

    panel.rename_weak_profile();  // "default": refused, beside the field, the name still being typed
    type_name(panel.weak_profile_name, answers.takeFirst());
    EXPECT_FALSE(refused(panel.weak_profile_name).isEmpty());
    EXPECT_TRUE(panel.weak_profile_name->asking());
    panel.weak_profile_name->cancel();  // Esc: the list back, nothing kept
    EXPECT_FALSE(panel.weak_profile_name->asking());
    EXPECT_TRUE(refused(panel.weak_profile_name).isEmpty());
    panel.rename_weak_profile();  // "Film, 35mm": a comma, refused
    type_name(panel.weak_profile_name, answers.takeFirst());
    EXPECT_FALSE(refused(panel.weak_profile_name).isEmpty());
    EXPECT_EQ(settings.weak_segment_profile, "Film");
    panel.rename_weak_profile();  // "Grain", typed over the refused name
    type_name(panel.weak_profile_name, answers.takeFirst());
    EXPECT_FALSE(panel.weak_profile_name->asking());
    EXPECT_EQ(settings.weak_segment_profile, "Grain");
    EXPECT_FALSE(segment_profile_named(settings, "Film"));

    int told = saves;
    panel.weak_profile->setCurrentIndex(0);  // Default picked: in use, shown, told
    EXPECT_EQ(settings.weak_segment_profile, "");
    EXPECT_EQ(saves, told + 1);
    EXPECT_EQ(panel.weak_segments->rules().conditions.size(), 3U);
    panel.weak_profile->setCurrentIndex(1);
    // Delete is clicked twice: the first arms it, its line naming the
    // profile; another profile picked lets go; the second click deletes.
    panel.weak_profile_delete->click();
    EXPECT_EQ(segment_profiles(settings).size(), 2U);
    EXPECT_TRUE(panel.weak_profile_delete_line->text().contains("Grain"));
    panel.weak_profile->setCurrentIndex(0);
    EXPECT_TRUE(panel.weak_profile_delete_line->text().isEmpty());
    panel.weak_profile->setCurrentIndex(1);
    panel.weak_profile_delete->click();
    EXPECT_EQ(segment_profiles(settings).size(), 2U);
    panel.weak_profile_delete->click();
    EXPECT_TRUE(panel.weak_profile_delete_line->text().isEmpty());
    EXPECT_EQ(segment_profiles(settings).size(), 1U);
    EXPECT_EQ(panel.weak_profile->currentText(), "Default");

    // From preset...: the preset's rules into the profile in use, Default
    // here, saved and told as an edit. No profile is added, however often.
    const int before_preset = saves;
    panel.load_weak_preset("animation");
    panel.load_weak_preset("animation");
    EXPECT_EQ(segment_profiles(settings).size(), 1U);
    EXPECT_EQ(panel.weak_profile->count(), 1);
    EXPECT_EQ(settings.weak_segment_profile, "");
    EXPECT_EQ(panel.weak_profile->currentText(), "Default");
    const SegmentRules& animation = segment_preset("animation")->rules;
    EXPECT_EQ(condition_texts(panel.weak_segments->rules().conditions), condition_texts(animation.conditions));
    EXPECT_EQ(condition_texts(segment_profile_in_use(settings).rules.conditions),
              condition_texts(animation.conditions));
    EXPECT_EQ(settings.weak_segment_min_frames, animation.min_frames);
    EXPECT_EQ(settings.weak_segment_merge_frames, animation.merge_frames);
    EXPECT_GT(saves, before_preset);
    // Into a named profile: its rules only, Default's left as they are.
    panel.new_weak_profile();  // "Film", from the rules shown
    type_name(panel.weak_profile_name, answers.takeFirst());
    panel.load_weak_preset("grainy-film");
    EXPECT_EQ(settings.weak_segment_profile, "Film");
    EXPECT_EQ(segment_profiles(settings).size(), 2U);
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "Film")->rules.conditions),
              condition_texts(segment_preset("grainy-film")->rules.conditions));
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "")->rules.conditions),
              condition_texts(animation.conditions));
    panel.delete_weak_profile();
    EXPECT_EQ(panel.weak_profile->currentText(), "Default");

    // Saved by the window (Default, put back in use): shown, not an edit.
    const int edits = saves;
    settings.weak_segment_profile.clear();
    settings.weak_segment_conditions = {"ssimulacra2<70"};
    panel.show_settings({"weak_segment_profile", "weak_segment_conditions"});
    EXPECT_EQ(condition_texts(panel.weak_segments->rules().conditions), std::vector<std::string>{"ssimulacra2<70"});
    EXPECT_EQ(saves, edits);
}

// A folder that is absolute on this system ("Y:/..." is relative on macOS and Linux).
#ifdef _WIN32
constexpr const char* absolute_folder = "Y:/vml exports";
#else
constexpr const char* absolute_folder = "/Volumes/vml exports";
#endif

// The Export folder as typed: trimmed, the quotes of Explorer's "Copy as
// path" taken off, and a relative one taken in the default export folder
// (Documents), as it is used and shown; a relative one went under whatever
// folder the app was started in (C:\Windows\system32 for one started
// from a shortcut), and a trailing space or the quotes failed every save.
TEST(SettingsPanel, TheExportFolderIsTakenAsAFolder) {
    Settings settings;
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    const auto typed = [&panel, &settings](const QString& text) {
        panel.export_edit->setText(text);
        emit panel.export_edit->editingFinished();
        EXPECT_EQ(panel.export_edit->text().toStdString(), settings.export_dir);  // shown as used
        return settings.export_dir;
    };
    const std::string folder = platform::path_text(path_of(absolute_folder));
#ifdef _WIN32  // quotes are a name's own elsewhere (folder_setting_text)
    EXPECT_EQ(typed(" \"" + QString::fromUtf8(absolute_folder) + "\" "), folder);
#endif
    EXPECT_EQ(typed(QString::fromUtf8(absolute_folder) + "\t"), folder);
    EXPECT_EQ(typed("exports"), platform::path_text(default_export_folder() / "exports"));
    EXPECT_EQ(typed("exports/../vml"), platform::path_text(default_export_folder() / "vml"));
    EXPECT_EQ(typed("  "), "");  // blank: Documents
}

// One already in settings.json, relative or quoted (by hand, an older
// version, an import): the exports go where the box would take it, and the
// box shows it so. Used as it was, it went to the folder the app was
// started in, or failed.
TEST(SettingsPanel, TheExportFolderSavedIsUsedAsTheBoxTakesIt) {
    const QString documents_exports = text_of(default_export_folder() / "exports");
    EXPECT_EQ(standard_dialogs(nullptr, [] { return std::string("exports"); }).export_folder(), documents_exports);
#ifdef _WIN32  // quotes are a name's own elsewhere (folder_setting_text)
    EXPECT_EQ(standard_dialogs(nullptr, [] { return "\"" + std::string(absolute_folder) + "\" "; }).export_folder(),
              text_of(path_of(absolute_folder)));
#endif
    EXPECT_EQ(standard_dialogs(nullptr, [] { return std::string(); }).export_folder(),
              text_of(default_export_folder()));

    Settings settings;
    settings.export_dir = "exports";
    const Bench bench(settings);
    EXPECT_EQ(bench.panel.export_edit->text(), documents_exports);
}

// settings.json there but not read as the app started (Settings::load):
// Import settings is refused up front with the save's reason, as the import
// would save the defaults merged with the file's over it. Import profiles
// too: it said "Profiles imported." while their save was refused.
TEST(SettingsPanel, ImportsAreRefusedWhenSettingsWereNotOpened) {
    Settings settings;
    settings.unopened = "settings.json could not be read as VideoMetricsLab started: the defaults are used, "
                        "and it is not saved over until VideoMetricsLab is started again";
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    int files_asked = 0;
    bench.dialogs.open_file = [&files_asked](const QString&, const QString&) {
        ++files_asked;
        return QString();  // cancelled
    };
    std::vector<Message> said;
    bench.dialogs.message = [&said](const Message& message) {
        said.push_back(message);
        return MessageAnswer{};
    };

    panel.import_file(false);
    EXPECT_EQ(files_asked, 0);
    ASSERT_EQ(said.size(), 1u);
    EXPECT_EQ(said[0].kind, MessageKind::failure);
    EXPECT_EQ(said[0].text, QString::fromStdString(settings.unopened));

    panel.import_file(true);
    EXPECT_EQ(files_asked, 0);
    ASSERT_EQ(said.size(), 2u);
    EXPECT_EQ(said[1].kind, MessageKind::failure);
    EXPECT_EQ(said[1].title, "Import profiles");
    EXPECT_EQ(said[1].headline, "Profiles can't be imported now.");
    EXPECT_EQ(said[1].text, QString::fromStdString(settings.unopened));
}

// Import settings, locked during a run, whose question was answered once one
// had started: nothing replaced, and said. Profiles alone are still taken.
TEST(SettingsPanel, SettingsAreNotImportedUnderARunThatStartedMeanwhile) {
    const test::Folder folder;
    Settings incoming;
    incoming.theme = "dark";
    std::ofstream(folder / "settings.json", std::ios::binary) << export_settings(incoming, SettingsExport::complete);
    Settings settings;
    settings.theme = "light";
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    bench.dialogs.open_file = [&folder](const QString&, const QString&) {
        return QString::fromStdString((folder / "settings.json").string());
    };
    int asked = 0;
    bench.dialogs.message = [&](const Message&) {
        ++asked;
        panel.set_run_active(true);
        return MessageAnswer{0, false};  // Import and restart
    };
    QSignalSpy restarted(&panel, &SettingsPanel::import_restart_requested);
    panel.import_file(false);
    EXPECT_EQ(asked, 1);
    EXPECT_EQ(settings.theme, "light");
    EXPECT_EQ(restarted.count(), 0);
    EXPECT_EQ(bench.host.said.back(), not_during_a_run_text());
}

// Import settings has every setting of the file written, those the same here
// too: another window may have changed them. One that could not be saved is
// put back, and the app does not restart.
TEST(SettingsPanel, AnImportIsWrittenWholeOrPutBack) {
    const test::Folder folder;
    Settings incoming;
    incoming.theme = "dark";
    std::ofstream(folder / "settings.json", std::ios::binary) << export_settings(incoming, SettingsExport::scrubbed);
    Settings settings;
    settings.theme = "light";
    Bench bench(settings);
    bench.dialogs.open_file = [&folder](const QString&, const QString&) {
        return QString::fromStdString((folder / "settings.json").string());
    };
    bench.dialogs.message = [](const Message&) { return MessageAnswer{0, false}; };  // Import and restart
    QSignalSpy restarted(&bench.panel, &SettingsPanel::import_restart_requested);
    bench.host.saved = false;
    bench.panel.import_file(false);
    EXPECT_EQ(settings.theme, "light");
    EXPECT_EQ(bench.host.saves, 2);
    EXPECT_EQ(restarted.count(), 0);

    bench.host.saved = true;
    bench.panel.import_file(false);
    EXPECT_EQ(settings.theme, "dark");
    EXPECT_TRUE(bench.host.taken.contains("theme") && bench.host.taken.contains("language"));
    EXPECT_FALSE(bench.host.taken.contains("gpu"));
    EXPECT_EQ(restarted.count(), 1);
}

// Building the editor shows no window: its "No condition yet" label was
// shown before it had a parent, so it opened as a window of its own for a
// moment as Settings first opened.
TEST(SegmentRulesEditor, ShowsNoWindowOfItsOwn) {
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
    {
        SegmentRulesEditor editor({"vmaf"}, false);  // no condition: the label is shown
    }
    qApp->removeEventFilter(&watch);
    EXPECT_TRUE(watch.shown.empty()) << watch.shown.front().toStdString();
}

// With one condition at least (the Worst Frames tab), the only one's Remove
// is greyed, saying why, rather than doing nothing on a click; with two,
// both can go. Settings' editor, which may be empty, greys none.
TEST(SegmentRulesEditor, TheOnlyConditionsRemoveIsGreyedWhereOneMustStay) {
    const auto removes = [](const SegmentRulesEditor& editor) {
        std::vector<QPushButton*> found;
        for (QPushButton* button : editor.findChildren<QPushButton*>()) {
            if (button->text() == "Remove") {
                found.push_back(button);
            }
        }
        return found;
    };
    SegmentRulesEditor editor({"vmaf", "psnr"}, true);
    editor.set_rules(SegmentRules{{{"vmaf", '<', 90.0}}});
    ASSERT_EQ(removes(editor).size(), 1U);
    EXPECT_FALSE(removes(editor)[0]->isEnabled());
    EXPECT_FALSE(removes(editor)[0]->toolTip().isEmpty());
    editor.add_condition({"psnr", '<', 35.0});
    for (QPushButton* remove : removes(editor)) {
        EXPECT_TRUE(remove->isEnabled());
        EXPECT_TRUE(remove->toolTip().isEmpty());
    }
    QTest::mouseClick(removes(editor)[1], Qt::LeftButton);
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);  // the row deleted later
    EXPECT_EQ(editor.condition_count(), 1);
    const std::vector<QPushButton*> left = removes(editor);
    ASSERT_EQ(left.size(), 1U);
    EXPECT_FALSE(left[0]->isEnabled());
    SegmentRulesEditor settings_editor({"vmaf"}, false);
    settings_editor.set_rules(SegmentRules{{{"vmaf", '<', 90.0}}});
    ASSERT_EQ(removes(settings_editor).size(), 1U);
    EXPECT_TRUE(removes(settings_editor)[0]->isEnabled());
}

// A condition is edited as it was written: vmaf>98 (what is better than it
// need be) stays above, not turned to the metric's usual "below".
TEST(SegmentRulesEditor, KeepsEachConditionsDirection) {
    SegmentRulesEditor editor({"vmaf", "butteraugli"}, false);
    editor.set_rules(SegmentRules{{{"vmaf", '>', 98.0}, {"butteraugli", '>', 2.5}, {"vmaf", '<', 80.0}}});
    EXPECT_EQ(condition_texts(editor.rules().conditions),
              (std::vector<std::string>{"vmaf>98", "butteraugli>2.5", "vmaf<80"}));
}

// A value written with more decimals than the metric shows keeps them: the
// box shows as many as it has (up to 6), and the editor gives it back
// whole, rather than rounded to VMAF's 2 and saved so at the next edit.
TEST(SegmentRulesEditor, KeepsAValuesOwnDecimals) {
    EXPECT_EQ(threshold_decimals(98.0, 2), 2);
    EXPECT_EQ(threshold_decimals(80.125, 2), 3);
    EXPECT_EQ(threshold_decimals(0.5, 4), 4);
    EXPECT_EQ(threshold_decimals(0.123456789, 4), 6);
    SegmentRulesEditor editor({"vmaf", "ssim"}, false);
    editor.set_rules(SegmentRules{{{"vmaf", '<', 80.125}, {"ssim", '<', 0.987654}, {"vmaf", '<', 90.0}}});
    EXPECT_EQ(condition_texts(editor.rules().conditions),
              (std::vector<std::string>{"vmaf<80.125", "ssim<0.987654", "vmaf<90"}));
}

// The wheel over a spin box or a combo box scrolls the page: its value stays
// as it was, even with the focus on it, and it does not take the focus. A click
// beside a box takes the focus off it, so that the keys no longer change it.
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
    for (QWidget* widget : {static_cast<QWidget*>(typed), static_cast<QWidget*>(spin), static_cast<QWidget*>(combo)}) {
        layout->addWidget(widget);
    }
    layout->addSpacing(2000);
    ScrollingPage scrolling(page);
    scrolling.resize(300, 200);
    scrolling.show();
    scrolling.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&scrolling));
    QScrollBar* bar = scrolling.verticalScrollBar();
    ASSERT_GT(bar->maximum(), 0);
    // As the system sends them, to the window: Qt passes a wheel event the app makes itself to no parent.
    const auto in_window = [&](const QWidget* widget, const QPoint& at) { return widget->mapTo(&scrolling, at); };
    for (QWidget* box : {static_cast<QWidget*>(spin), static_cast<QWidget*>(combo)}) {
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
    for (const QWidget* box : {static_cast<QWidget*>(spin), static_cast<QWidget*>(combo)}) {
        bar->setValue(0);
        const QPoint beside = in_window(combo, QPoint(combo->width() / 2, combo->height() + 60));
        scroll(in_window(box, box->rect().center()), 0, Qt::ScrollBegin);
        scroll(beside, -120, Qt::ScrollUpdate);
        scroll(beside, 0, Qt::ScrollEnd);
        EXPECT_GT(bar->value(), 0);
    }
    EXPECT_EQ(spin->value(), 5);
    EXPECT_EQ(combo->currentIndex(), 0);

    bar->setValue(0);
    const auto click_below = [&](const QWidget* box) {
        QTest::mouseClick(scrolling.windowHandle(), Qt::LeftButton, {},
                          in_window(box, QPoint(box->width() / 2, box->height() + 60)));
        QCoreApplication::processEvents();
    };
    for (QWidget* box : {static_cast<QWidget*>(spin), static_cast<QWidget*>(combo)}) {
        box->setFocus();
        QTest::mouseClick(scrolling.windowHandle(), Qt::LeftButton, {}, in_window(box, QPoint(10, box->height() / 2)));
        QCoreApplication::processEvents();
        combo->hidePopup();
        EXPECT_EQ(scrolling.focusWidget(), box);  // a click on the box itself
        click_below(combo);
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

// Settings' FFmpeg folder is kept in one form however it comes (Browse's
// answer, typed, pasted from "Copy as path", Locate's): the same folder in
// another form is no change, so FFmpeg is not checked again, not even for one
// saved before in another form when something else is edited.
TEST(SettingsPanel, FoldersAreKeptInOneForm) {
    const test::Folder folder;
    const std::filesystem::path bin = folder / "bin";
    std::filesystem::create_directories(bin);
    std::ofstream(bin / platform::executable_name("ffmpeg")) << "x";
    const QString qt_form = QDir::fromNativeSeparators(text_of(bin));  // as Qt's dialogs answer
    const std::string kept = platform::path_text(normal_folder(path_of(qt_form)));  // as Locate keeps it
    Settings settings;
    settings.ffmpeg_dir = qt_form.toStdString();  // saved before by Browse
    Bench bench(settings);
    SettingsPanel& panel = bench.panel;
    QString answer;
    bench.dialogs.choose_program_folder = [&answer](const QString&, const QString&) { return answer; };
    QSignalSpy changed(&panel, &SettingsPanel::ffmpeg_folder_changed);
    QPushButton* browse = button_saying(panel.ffmpeg_edit->parentWidget(), "Browse");
    ASSERT_NE(browse, nullptr);

    emit panel.cache_edit->editingFinished();  // another setting edited
    EXPECT_EQ(settings.ffmpeg_dir, kept);
    EXPECT_EQ(panel.ffmpeg_edit->text().toStdString(), kept);
    EXPECT_EQ(changed.count(), 0);

    answer = qt_form + "/";  // the Mac's folder panel ends it with a separator
    browse->click();
    EXPECT_EQ(settings.ffmpeg_dir, kept);
    EXPECT_EQ(changed.count(), 0);

#ifdef _WIN32
    panel.ffmpeg_edit->setText("\"" + text_of(bin) + "\\\"");  // pasted from "Copy as path"
    emit panel.ffmpeg_edit->editingFinished();
    EXPECT_EQ(settings.ffmpeg_dir, kept);
    EXPECT_EQ(changed.count(), 0);
    settings.ffmpeg_dir = "\"" + platform::path_text(bin) + "\"";  // saved so before: found all the same
    EXPECT_EQ(find_tool("ffmpeg", settings), platform::path_text(bin / platform::executable_name("ffmpeg")));
    settings.ffmpeg_dir = kept;
#endif

    answer = QDir::fromNativeSeparators(text_of(folder.path()));  // another folder
    browse->click();
    EXPECT_EQ(changed.count(), 1);
}

// typed_folder's one form: separators the system's and none at the end, but
// a root keeps its own; a Windows device path stays as typed; the quotes of
// "Copy as path" go on Windows only, where no name holds one; spaces go only
// around what was typed.
TEST(SettingsPanel, TypedFolderKeepsRootsAndNames) {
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
}

}  // namespace
}  // namespace vml::app
